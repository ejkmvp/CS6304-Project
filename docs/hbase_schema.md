# HBase schema for the tweet-only POC

All physical table names start with `storage.table_prefix` (default `kronos_poc_`).
The CSV loader and HBase initializer implement this schema in `src/kronos_poc/storage.py`.
Tables use one cell version and no automatic TTL. Dataset IDs and model-version keys provide
logical versioning; HBase cell timestamps are ingestion times and are never forecast timestamps.

| Logical table | Row key | Column families and qualifiers | Purpose |
|---|---|---|---|
| `tweets` | `dataset_id\|tweet_id` | `text:raw`, `text:clean`; `meta:json`, `meta:engagement_ignored` | One raw/clean tweet per ID, independent of the number of stocks it mentions. |
| `tweet_index` | `dataset_id\|ticker\|available_us_020\|tweet_id` | `ref:tweet`, `ref:content_hash`; `meta:available_us` | Per-stock chronological scans without scanning the entire tweet table. |
| `embeddings` | `embedding_version\|content_sha256` | `vector:cls`; `meta:json` | Deduplicated frozen FinBERT vectors, reusable across tweets and stocks. |
| `bars` | `dataset_id\|ticker\|bar_end_us_020` | `market:open`, `market:high`, `market:low`, `market:close`, `market:volume`, `market:amount`; `meta:json` | Raw market candles and provenance, including interval boundaries and amount policy. |
| `social_bins` | `dataset_id\|embedding_version\|ticker\|bin_end_us_020\|kind` | `vector:mean`; `meta:json` | Uniformly pooled vectors and post counts for regular/off-hours intervals. |
| `manifests` | `dataset_id\|stage` or `dataset_id\|dataset\|artifact_signature` | `meta:json` | Input checksums, import completion, embedding specifications, frozen dataset manifests. |
| `runs` | `run_id` | `meta:json`; `metrics:<split-and-settings-hash>` | Optional experiment metadata and evaluation summaries. Local run files are always written. |

`_020` means a zero-padded 20-digit integer. Time values are **UTC Unix microseconds**.
The canonical stock universe is `AAPL, AMZN, GOOG, MSFT, TSLA`. `GOOGL` tweet associations
are folded into `GOOG`, but GOOG market candles remain that one share class.

Example row and scan:

```text
top5_v1|AAPL|00001515132400000000|950000000000000001

row_start = dataset_id|AAPL|<start-us-padded>|
row_stop  = dataset_id|AAPL|<end-us-padded>|
```

Rows are ordered by availability time, then ID; scans use half-open `[start, stop)` ranges.
There is no salting in this five-stock POC because contiguous stock/time reads are the main
access pattern. Larger distributed ingestion would need measured region-splitting/sharding.

## Encodings

- Keys and scalar qualifiers use UTF-8. Tweet IDs are strings throughout; they are never
  converted through floating point.
- Metadata is UTF-8 JSON with explicit units, source signatures, and interval boundaries.
- `market:*` cells are numeric ASCII. `meta:json` also stores the six-value candle and
  `amount_method`, `feed`, and `adjustment`.
- `vector:cls` is a little-endian float16 array by default (768 values for ProsusAI FinBERT).
  Its metadata records model commit, width, dtype, cleaning version, truncation, and CLS pooling.
- `vector:mean` is little-endian float32. Accumulation uses float64 before taking the mean.
  Metadata includes `post_count`, `kind` (`0=regular`, `1=off_hours`), coverage assumption,
  `start_us`, and `end_us`.

## Record and time rules

`tweets.meta:json` stores both `published_us` and `available_us`. The latter is publication
plus the configurable nonnegative ingestion-lag sensitivity offset. Historical engagement is
retained only under `meta:engagement_ignored`; the embedding, pooling, dataset, and model
paths never read it. Each tweet has weight one in every explicitly associated stock's bin.

Stock associations come from `Company_Tweet.csv`; the loader does not invent associations
from ambiguous words. Repeated IDs are deduplicated, conflicting versions fail the import,
and GOOG/GOOGL associations cannot double-count a tweet for the canonical Google entity.
Distinct tweet IDs with identical cleaned text remain distinct observations, sharing one
cached embedding but each contributing one count to pooling.

Completed import signatures cannot be repurposed for different input files, filtering, dates,
or stock lists. Use a new `data.dataset_id` when changing those inputs. Writes are idempotent
for an identical import. HBase does not provide a transaction across these tables: a completed
stage manifest is written only after all queued mutations are flushed. Interrupted imports
can be rerun with the same files and settings.

Archive parsing does not establish that the source captured every tweet. The POC explicitly
assumes coverage inside the declared import bounds and records this assumption. It cannot
infer unreported upstream collection outages. A zero-post bin is meaningful only under that
assumption. Market missing bars are detected against the exchange calendar; affected windows
are rejected rather than filled.

## HBase connection

Run HBase on your future cluster, Linux host, or VM, and expose the **Thrift 1** service:

```bash
hbase thrift start -p 9090
```

Default client settings are `localhost:9090`, buffered transport, binary protocol, and HappyBase
compatibility `0.98`. They are configurable. This implementation does not implement Kerberos,
SASL, TLS, or a Thrift 2 client; an authenticated cluster will require an appropriate adapter.
The initializer only creates missing tables. It does not delete or truncate existing tables.

### Connection recovery and ingestion errors

`WinError 10053` during `mutateRows` means the socket failed while sending a write; that
traceback alone does not identify which machine or network component ended the connection.
One likely cause after a long local join/filtering phase is an idle Thrift socket. HBase's
thread-pool Thrift server has a [60-second default socket read timeout](https://github.com/apache/hbase/blob/rel/2.6.3/hbase-thrift/src/main/java/org/apache/hadoop/hbase/thrift/Constants.java).
This is a server-side wait for client data; increasing HappyBase's client `timeout_ms` does
not change that server setting.

The client now opens connections lazily, replaces its RPC connection before reuse after
`storage.reconnect_idle_seconds` (default 30), and retries transport/socket failures up to
`storage.max_retries` additional times (default 3). `storage.retry_backoff_seconds` defaults
to 1, doubles between attempts, and is capped at 30. Set `reconnect_idle_seconds=0` to
disable proactive idle replacement. Older config files can omit these keys and use the defaults.

Every retry constructs a fresh client/transport and replays only unacknowledged chunks of
at most `storage.batch_size` rows. Identical puts can be replayed even if the server committed
some/all rows before losing the response. Confirmed chunks are removed from the queue.
Scans use a separate connection and resume strictly after their last yielded row on transport
failure, so read/write reconnects during embedding do not interrupt the scan or repeat posts.
If the import fails, context cleanup closes the connection without another write attempt;
it preserves the original failure and leaves the stage incomplete.

After updating the code, rerun the same ingestion command with the **same CSVs, dataset ID,
dates, and filtering**. Previously written rows are overwritten with the same values, and
the stage becomes complete only after all queued writes are acknowledged. No table deletion
or new dataset ID is needed solely for a transport failure.

If retries still fail, check the Thrift server logs at the failure time and confirm that
the client matches the server's transport/protocol. Per the [HappyBase connection documentation](https://happybase.readthedocs.io/en/latest/api.html#happybase.Connection),
the default thread-pool server uses buffered transport; nonblocking/hsha/threadedselector
servers use framed transport. The endpoint must be Thrift 1. Run `python scripts/create_tables.py`
with the same `--config`/connection overrides as ingestion for a short connectivity/schema check.
If that succeeds but bulk writes fail consistently even on fresh connections, investigate
server write errors, configured frame/message limits, and the intervening network.

An initial `retained 0` is expected when a chronologically ordered 2015-2020 archive is scanned
with the default December 2017 import start. Progress logs now include counts outside the date
range and universe, plus messages separating local mapping work from tweet processing.

For local testing before HBase exists, use `storage.backend=sqlite`. This uses the same byte
keys, columns, and range-scan semantics in a local key/value store. It is an offline test backend,
not a substitute for validating a real HBase connection when the cluster is ready.

## Export for training

HBase owns the imported records, cached embeddings, pooled bins, and manifests. Dataset
preparation exports NumPy arrays with SHA-256 checksums. Training reads memory-mapped local
arrays rather than doing an RPC for each example. Each pooled vector is stored once, with
per-window slot indices, avoiding repeated copies of the same 768-dimensional vectors.
