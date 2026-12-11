"""Exercise real HappyBase batch construction with simulated transport failures."""
from collections import deque

import happybase
import pytest
from happybase.batch import Batch
from thriftpy2.transport import TTransportException

from kronos_poc.storage import HBaseStore


class Cluster:
    def __init__(self):
        self.cells = {}
        self.connections = []
        self.write_actions = deque()
        self.read_actions = deque()
        self.scan_actions = deque()
        self.writes = []
        self.scans = []

    def connect(self, **kwargs):
        connection = Connection(self, kwargs)
        self.connections.append(connection)
        return connection


class Connection:
    def __init__(self, cluster, settings):
        self.cluster, self.settings = cluster, settings
        self.closed = False
        self.client = self

    def close(self):
        self.closed = True

    def table(self, name):
        assert not self.closed
        return Table(self, name)

    def mutateRows(self, name, mutations, attributes):  # noqa: N802
        assert not self.closed
        self.cluster.writes.append([(mutation.row, [(cell.column, cell.value) for cell in mutation.mutations])
                                    for mutation in mutations])
        action = self.cluster.write_actions.popleft() if self.cluster.write_actions else None
        if isinstance(action, Exception):
            raise action
        # A disconnect can happen after some/all rows reached the server, before the reply.
        for mutation in mutations[:1] if action == "partial" else mutations:
            target = self.cluster.cells.setdefault((name, mutation.row), {})
            target.update({cell.column: cell.value for cell in mutation.mutations})
        if action in {"partial", "after"}:
            raise ConnectionAbortedError(10053, "simulated lost response")


class Table:
    def __init__(self, connection, name):
        self.connection = connection
        self.name = name.encode()

    def batch(self, **kwargs):
        # Use HappyBase itself, including its default nontransactional batch behavior.
        return Batch(self, **kwargs)

    def row(self, row):
        assert not self.connection.closed
        cluster = self.connection.cluster
        if cluster.read_actions:
            raise cluster.read_actions.popleft()
        return dict(cluster.cells.get((self.name, row), {}))

    def rows(self, keys, columns=None):
        return [(row, {c: v for c, v in self.row(row).items() if columns is None or c in columns})
                for row in keys]

    def scan(self, row_start, row_stop, columns=None):
        cluster = self.connection.cluster
        cluster.scans.append((row_start, row_stop))
        fail_after = cluster.scan_actions.popleft() if cluster.scan_actions else None
        rows = sorted((row, value) for (table, row), value in cluster.cells.items()
                      if table == self.name and row_start <= row < row_stop)
        for index, (row, values) in enumerate(rows):
            assert not self.connection.closed
            if index == fail_after:
                raise TTransportException(type=TTransportException.END_OF_FILE, message="idle scanner socket")
            yield row, {c: v for c, v in values.items() if columns is None or c in columns}


@pytest.fixture
def cluster(cfg, monkeypatch):
    cfg["storage"].update({"backend": "hbase", "batch_size": 2, "max_retries": 2,
                           "retry_backoff_seconds": 0, "reconnect_idle_seconds": 30})
    cluster = Cluster()
    monkeypatch.setattr(happybase, "Connection", cluster.connect)
    return cluster


@pytest.mark.parametrize("failure", ["partial", "after"])
def test_replay_unacknowledged_puts_without_losing_or_duplicating_rows(cfg, cluster, failure):
    cluster.write_actions.append(failure)
    with HBaseStore(cfg) as store:
        store.put("tweets", b"a", {b"text:raw": b"first"})
        store.put("tweets", b"b", {b"text:raw": b"second"})
        assert not store.pending["tweets"]
        assert store.rows("tweets", [b"a", b"b"]) == {
            b"a": {b"text:raw": b"first"}, b"b": {b"text:raw": b"second"}}
    assert len(cluster.cells) == 2
    assert len(cluster.connections) == 2
    assert all(connection.closed for connection in cluster.connections)
    assert cluster.writes[0] == cluster.writes[1]


def test_idle_connection_is_replaced_before_first_tweet_write(cfg, cluster, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("kronos_poc.storage.time.monotonic", lambda: clock[0])
    with HBaseStore(cfg) as store:
        assert not cluster.connections  # Hashing files need not hold an unused socket.
        assert store.get("manifests", b"import") == {}
        old = cluster.connections[0]
        clock[0] += 200  # Local join and skipped early tweets, as in the user's log.
        store.put("tweets", b"a", {b"text:raw": b"first"})
        store.flush()
        assert old.closed
        assert len(cluster.connections) == 2
    assert cluster.cells[(b"tweets", b"a")] == {b"text:raw": b"first"}


@pytest.mark.parametrize("error", [ConnectionAbortedError(10053, "aborted"),
                                 TTransportException(type=TTransportException.END_OF_FILE, message="EOF")])
def test_retry_bounded_and_context_exit_does_not_send_again(cfg, cluster, error):
    cluster.write_actions.extend([error] * 3)
    store = HBaseStore(cfg)
    with pytest.raises(ConnectionError, match="after 3 attempts"):
        with store:
            store.put("tweets", b"a", {b"text:raw": b"first"})
            store.flush()
    assert len(cluster.connections) == 3
    assert len(cluster.writes) == 3
    assert len(store.pending["tweets"]) == 1
    assert all(connection.closed for connection in cluster.connections)


def test_read_retries_on_fresh_transport(cfg, cluster):
    cluster.cells[(b"tweets", b"a")] = {b"text:raw": b"first"}
    cluster.read_actions.append(TTransportException(type=TTransportException.END_OF_FILE, message="EOF"))
    with HBaseStore(cfg) as store:
        assert store.get("tweets", b"a") == {b"text:raw": b"first"}
    assert len(cluster.connections) == 2


def test_server_application_error_is_not_retried(cfg, cluster):
    cluster.write_actions.append(ValueError("invalid cell"))
    with pytest.raises(ValueError, match="invalid cell"):
        with HBaseStore(cfg) as store:
            store.put("tweets", b"a", {b"text:raw": b"first"})
            store.flush()
    assert len(cluster.writes) == 1
    assert len(cluster.connections) == 1


def test_body_error_does_not_flush_pending_rows_or_mask_original_error(cfg, cluster):
    with pytest.raises(ValueError, match="invalid input"):
        with HBaseStore(cfg) as store:
            store.put("tweets", b"a", {b"text:raw": b"pending"})
            raise ValueError("invalid input")
    assert not cluster.writes
    assert not cluster.connections


def test_write_chunks_bound_rows_and_do_not_auto_send_by_column_count(cfg, cluster):
    columns = {f"meta:c{i}".encode(): b"value" for i in range(5)}
    with HBaseStore(cfg) as store:
        for number in range(5):
            store.put("tweets", str(number).encode(), columns)
    assert [len(batch) for batch in cluster.writes] == [2, 2, 1]
    assert len(cluster.cells) == 5


def test_scan_resumes_after_last_row_and_owns_transport(cfg, cluster, monkeypatch):
    clock = [100.0]
    monkeypatch.setattr("kronos_poc.storage.time.monotonic", lambda: clock[0])
    for row in (b"a", b"b", b"c"):
        cluster.cells[(b"tweets", row)] = {b"text:raw": row}
    cluster.scan_actions.append(1)
    with HBaseStore(cfg) as store:
        store.get("manifests", b"import")
        rows = []
        for row, _ in store.scan("tweets", b"", b"z"):
            rows.append(row)
            clock[0] += 200
            # FinBERT preprocessing does other reads/writes while the tweet scan is active.
            store.get("embeddings", b"cached")
    assert rows == [b"a", b"b", b"c"]
    assert cluster.scans == [(b"", b"z"), (b"a\x00", b"z")]
    assert all(connection.closed for connection in cluster.connections)
