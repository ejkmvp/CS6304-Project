from __future__ import annotations

import json
import logging
import sqlite3
import time
from collections import defaultdict
from contextlib import AbstractContextManager

from thriftpy2.transport import TTransportException

from .config import canonical_json, resolve_path

LOG = logging.getLogger(__name__)
TRANSPORT_ERRORS = (OSError, EOFError, TTransportException)

TABLES = {
    "tweets": {"text": {}, "meta": {}},
    "tweet_index": {"ref": {}, "meta": {}},
    "embeddings": {"vector": {}, "meta": {}},
    "bars": {"market": {}, "meta": {}},
    "social_bins": {"vector": {}, "meta": {}},
    "manifests": {"meta": {}},
    "runs": {"meta": {}, "metrics": {}},
}


def key(*parts) -> bytes:
    return "|".join(str(part) for part in parts).encode("utf-8")


def time_key(value: int) -> str:
    return f"{int(value):020d}"


def encode_json(value) -> bytes:
    return canonical_json(value).encode("utf-8")


class Store(AbstractContextManager):
    def put_json(self, table, row, value, column=b"meta:json"):
        self.put(table, row, {column: encode_json(value)})

    def get_json(self, table, row, column=b"meta:json"):
        value = self.get(table, row).get(column)
        return json.loads(value) if value else None

    def scan_prefix(self, table, prefix, columns=None):
        return self.scan(table, prefix, prefix + b"\xff", columns)

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()


class HBaseStore(Store):
    """HappyBase uses HBase's Thrift 1 service, not Thrift 2."""

    def __init__(self, cfg):
        self.cfg = cfg["storage"]
        self.connection = None
        self.last_rpc = None
        self.pending = defaultdict(list)
        self.closed = False

    def _new_connection(self):
        import happybase

        return happybase.Connection(
            host=self.cfg["host"], port=self.cfg["port"], timeout=self.cfg["timeout_ms"],
            table_prefix=self.cfg["table_prefix"], compat=self.cfg["compat"],
            transport=self.cfg["transport"], protocol=self.cfg["protocol"],
        )

    @staticmethod
    def _close_connection(connection):
        if connection is not None:
            try:
                connection.close()
            except TRANSPORT_ERRORS:
                LOG.debug("Error closing an HBase transport", exc_info=True)

    def _discard_connection(self):
        connection, self.connection = self.connection, None
        self.last_rpc = None
        self._close_connection(connection)

    def _retry(self, operation, error, attempt):
        maximum = self.cfg.get("max_retries", 3)
        if attempt >= maximum:
            endpoint = f"{self.cfg['host']}:{self.cfg['port']}"
            raise ConnectionError(
                f"HBase {operation} failed at {endpoint} after {attempt + 1} attempts "
                f"({self.cfg['transport']}/{self.cfg['protocol']}, Thrift 1): "
                f"{type(error).__name__}: {error}. Check Thrift server logs, matching transport/protocol, "
                "and network connectivity. Queued writes remain unconfirmed; rerun the same import "
                "with unchanged files and data settings."
            ) from error
        delay = min(30.0, self.cfg.get("retry_backoff_seconds", 1.0) * 2 ** attempt)
        LOG.warning("HBase %s lost its connection (%s: %s); retry %d/%d on a new connection in %.1fs",
                    operation, type(error).__name__, error, attempt + 1, maximum, delay)
        time.sleep(delay)

    def _rpc(self, operation, function):
        if self.closed:
            raise RuntimeError("HBase store is closed")
        attempt = 0
        while True:
            try:
                idle_limit = self.cfg.get("reconnect_idle_seconds", 30.0)
                if (self.connection is not None and idle_limit > 0 and self.last_rpc is not None
                        and time.monotonic() - self.last_rpc >= idle_limit):
                    LOG.info("Reconnecting HBase after %.1fs without an RPC", time.monotonic() - self.last_rpc)
                    self._discard_connection()
                if self.connection is None:
                    self.connection = self._new_connection()
                result = function(self.connection)
                self.last_rpc = time.monotonic()
                return result
            except TRANSPORT_ERRORS as error:
                # Construct a new client, protocol and transport; an old buffered transport may
                # contain a partially serialized request and must never be reused.
                self._discard_connection()
                self._retry(operation, error, attempt)
                attempt += 1

    def create_tables(self):
        def initialize(connection):
            existing = set(connection.tables())
            for name, families in TABLES.items():
                if name.encode() not in existing:
                    connection.create_table(name, {family: {"max_versions": 1} for family in families})
                elif not {family.encode() for family in families} <= set(connection.table(name).families()):
                    raise ValueError(f"Existing {name} table has incompatible families; choose a new table_prefix")
        self._rpc("initialize tables", initialize)

    def put(self, table, row, columns):
        if self.closed:
            raise RuntimeError("HBase store is closed")
        self.pending[table].append((row, columns))
        if len(self.pending[table]) >= self.cfg["batch_size"]:
            self.flush()

    def flush(self):
        for name, records in self.pending.items():
            while records:
                chunk = records[:self.cfg["batch_size"]]

                def send(connection):
                    # No implicit send inside put()/__exit__: one explicit RPC per row chunk.
                    batch = connection.table(name).batch()
                    for row, columns in chunk:
                        batch.put(row, columns)
                    batch.send()

                # Replaying identical puts is safe even if the server committed the request
                # before the response was lost. Never remove unacknowledged rows from pending.
                self._rpc(f"write {len(chunk)} rows to {name}", send)
                del records[:len(chunk)]

    def get(self, table, row):
        self.flush()
        return self._rpc(f"read {table}", lambda connection: connection.table(table).row(row))

    def rows(self, table, keys, columns=None):
        self.flush()
        if not keys:
            return {}
        return self._rpc(f"read rows from {table}",
                         lambda connection: dict(connection.table(table).rows(keys, columns=columns)))

    def scan(self, table, start, stop, columns=None):
        self.flush()
        if self.closed:
            raise RuntimeError("HBase store is closed")
        attempt = 0
        while True:
            connection, scanner, failure = None, None, None
            try:
                # A scanner owns its own transport: embedding/pooling can issue reads/writes
                # between yielded rows, including reconnects after slow local computation.
                connection = self._new_connection()
                scanner = connection.table(table).scan(row_start=start, row_stop=stop, columns=columns)
                for row, values in scanner:
                    start = row + b"\x00"  # Smallest key strictly greater than the last yielded key.
                    yield row, values
                return
            except TRANSPORT_ERRORS as error:
                failure = error
            finally:
                if scanner is not None:
                    try:
                        scanner.close()
                    except TRANSPORT_ERRORS:
                        LOG.debug("Error closing an HBase scanner", exc_info=True)
                self._close_connection(connection)
            self._retry(f"scan {table}", failure, attempt)
            attempt += 1

    def close(self):
        if not self.closed:
            try:
                self.flush()
            finally:
                self._discard_connection()
                self.closed = True

    def __exit__(self, exc_type, exc_value, traceback):
        if exc_type is None:
            self.close()
        else:
            # Do not send again on a broken connection or hide the original exception.
            # An incomplete stage manifest permits a full, idempotent rerun.
            self._discard_connection()
            self.closed = True


class SQLiteStore(Store):
    """Offline key/value implementation with the same row-prefix semantics."""

    def __init__(self, cfg):
        self.path = resolve_path(cfg, cfg["storage"]["sqlite_path"])
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.path)
        self.db.execute("PRAGMA journal_mode=WAL")
        self.pending = []
        self.batch_size = cfg["storage"]["batch_size"]

    def warm_file_cache(self):
        """Read database pages in file order ahead of hash-keyed embedding lookups."""
        started = time.monotonic()
        try:
            remaining = self.path.stat().st_size
            LOG.info("Reading %.1f GiB to warm the SQLite file cache", remaining / 2**30)
            buffer = bytearray(8 * 1024 * 1024)
            with self.path.open("rb", buffering=0) as stream:
                while remaining > 0:
                    block_size = stream.readinto(buffer)
                    if not block_size:
                        break
                    remaining -= block_size
        except OSError as error:
            LOG.warning("Continuing with the existing SQLite file cache after a read error: %s", error)
            return
        LOG.info("Finished warming the SQLite file cache in %.1fs", time.monotonic() - started)

    def create_tables(self):
        self.db.execute("CREATE TABLE IF NOT EXISTS cells ("
                        "table_name TEXT, row_key BLOB, column_name BLOB, value BLOB, "
                        "PRIMARY KEY(table_name,row_key,column_name)) WITHOUT ROWID")
        self.db.commit()

    def put(self, table, row, columns):
        self.pending.extend((table, row, column, value) for column, value in columns.items())
        if len(self.pending) >= self.batch_size:
            self.flush()

    def flush(self):
        if self.pending:
            with self.db:
                self.db.executemany("INSERT OR REPLACE INTO cells VALUES (?,?,?,?)", self.pending)
            self.pending.clear()

    def get(self, table, row):
        self.flush()
        return dict(self.db.execute("SELECT column_name,value FROM cells WHERE table_name=? AND row_key=?",
                                    (table, row)))

    def rows(self, table, keys, columns=None):
        # Small bounded batches are used by the embedding writer.
        return {row: {c: v for c, v in self.get(table, row).items()
                      if columns is None or c in columns} for row in keys}

    def scan(self, table, start, stop, columns=None):
        self.flush()
        cursor = self.db.execute("SELECT row_key,column_name,value FROM cells "
                                 "WHERE table_name=? AND row_key>=? AND row_key<? ORDER BY row_key,column_name",
                                 (table, start, stop))
        current, values = None, {}
        for row, column, value in cursor:
            if row != current:
                if current is not None:
                    yield current, values
                current, values = row, {}
            if columns is None or column in columns:
                values[column] = value
        if current is not None:
            yield current, values

    def close(self):
        self.flush()
        self.db.close()


def open_store(cfg) -> Store:
    return HBaseStore(cfg) if cfg["storage"]["backend"] == "hbase" else SQLiteStore(cfg)


def claim_import(store, dataset_id, stage, signature):
    row = key(dataset_id, stage)
    old = store.get_json("manifests", row)
    if old and old["signature"] != signature:
        raise ValueError(f"{stage} already uses different inputs/settings. Choose a new data.dataset_id.")
    if old is None:
        store.put_json("manifests", row, {"signature": signature, "complete": False})
        store.flush()
    return old


def require_manifest(store, dataset_id, stage):
    value = store.get_json("manifests", key(dataset_id, stage))
    if not value or not value.get("complete"):
        raise ValueError(f"Missing completed {stage} manifest; run that stage first")
    return value
