# Kronos POC debugging handoff

Last updated December 3, 2026, America/Chicago. This is a portable summary of the previous
debugging conversation. Read it together with [the run guide](../README.md) and
[the active configuration](../configs/poc.yaml), then inspect the actual environment and
newest logs before making further changes.

## Current task and unresolved issue

The user is moving this project to another computer and wants to continue getting the POC
running. The immediate debugging task is to verify tweet ingestion into real HBase after a
socket-recovery patch. **The user has not yet reported whether that patch fixed ingestion.**
Do not treat the HBase issue as resolved, or assume real-data preprocessing/training has
completed. Continue implementing necessary fixes when a new failure is available.

The original editing workspace was:

```text
C:\Users\ethan\Desktop\College\Ninth Semester\CS6304\Project
```

The user's failing run came from a different path:

```text
X:\Users\ethan\Desktop\School\College\Ninth Semester\CS6304\Project\poc
```

Make sure the code being executed includes the latest fixes; these paths might represent
different project copies. Use the destination computer's actual project path. The normal
configuration resolves project-relative paths against `poc/`; all commands below run there.

## Experiment decisions

The project implements a student, low-budget POC forecasting the next same-session
15-minute stock candle. The first experiment uses tweets only as the social source.
Reddit/Arctic Shift was discussed as a later source, but it is outside this implementation.
The proposal is also available in `Kronos Research Proposal Rewrite.md` at the project root.

| Item | Agreed implementation or default |
|---|---|
| Tweet source | Kaggle: Tweets about the Top Companies from 2015 to 2020; `Tweet.csv` plus `Company_Tweet.csv` |
| Stock universe | AAPL, AMZN, GOOG, MSFT, TSLA; GOOGL tweet links fold into GOOG without counting twice |
| Tweet weights | Every retained tweet has weight one; historical likes, comments, and retweet counts are provenance only |
| Text encoder | Frozen `ProsusAI/finbert`, final-layer CLS embeddings; no LoRA or fine-tuning of FinBERT |
| Market model | Frozen pretrained `NeoQuasar/Kronos-small`, with frozen `Kronos-Tokenizer-base` |
| Baseline arm | Market-only Kronos with LoRA on main self-attention query/value projections |
| Full arm | Same Kronos LoRA setup plus trainable late tweet cross-attention and a zero-initialized scalar gate |
| LoRA configuration | `training.lora_rank=8`, `lora_alpha=16`, `lora_dropout=0.05`; all configurable and shared by both arms |
| Imported dates | December 1, 2017 inclusive to January 1, 2020 exclusive; December supplies warm-up |
| Target splits | Train: 2018; validation: January-June 2019; test: July-December 2019 |
| Context and horizon | 24 regular-session bars; forecast the next 15-minute bar in the same session |
| Selection and evaluation | Validation token CE selects checkpoints; decoded returns, persistence, direction, and cross-stock RankIC are also evaluated |

Dates, tickers, model references, training settings, and connection details are configurable
in YAML, with `--set dotted.key=value` overrides. Model/source revisions are pinned in the
config and `vendor/kronos_source_lock.json`. Both experiment arms start independently from
the same pretrained initialization. Pretraining overlap with these historical dates cannot
be ruled out; this is an adaptation experiment, not evidence of an uncontaminated trading backtest.

Temporal rules: use only tweets available before each cutoff, including a configurable
publication lag; pool by exchange-calendar intervals with separate off-hours slots; fit
normalization per example from historical market bars only; reject windows with missing
market bars; never use the target candle in forecast generation. Splits are chronological
and half-open. Exact tweet IDs remain strings throughout ingestion.

## Files and pipeline

| File or directory under `poc/` | Purpose |
|---|---|
| `README.md` | Windows setup, commands, experiment behavior, and limitations |
| `configs/poc.yaml` | Parameter defaults; inspect the user's actual config and command overrides |
| `docs/hbase_schema.md` | Row keys, column families, Thrift setup, and connection-recovery troubleshooting |
| `src/kronos_poc/storage.py` | HBase/HappyBase connection, buffered puts, retries/scans, SQLite development backend |
| `src/kronos_poc/ingest.py` | Streamed CSV ingestion, company/tweet join via local SQLite, filtering and provenance |
| `src/kronos_poc/embeddings.py` | FinBERT encoding and content-addressed embedding cache |
| `src/kronos_poc/prepare.py` | Calendar alignment, equal tweet pooling, causal normalization/tokenization, NumPy export |
| `src/kronos_poc/kronos_backend.py` | Pinned upstream loader, LoRA, tweet fusion, loss and target-free generation |
| `src/kronos_poc/engine.py` | Training, early stopping, adapter checkpoints, evaluation |
| `scripts/` | Named command wrappers, source setup, offline smoke test, pretrained interface check |
| `tests/test_hbase_recovery.py` | Real HappyBase batch construction with simulated socket failures |

The normal pipeline is:

```text
create_tables -> ingest_tweets -> audit_tweets
download_bars (optional provider) -> ingest_bars
embed_tweets -> build_dataset -> train -> evaluate -> compare
```

HBase owns raw records, indexes, cached embeddings, pooled bins, and manifests. Training
reads exported local NumPy arrays with checksums rather than one HBase RPC per example.
Training/evaluation need no HBase connection after export unless `--record-run` is requested.
The SQLite backend exercises the same byte-key/cell interface for offline testing.

Default raw inputs live in `data/raw/`. Generated files, downloaded weights, dataset arrays,
and run checkpoints live under `artifacts/`. Keep these when moving machines if they exist
in the user's working copy. They are Git-ignored. HBase's actual database is separate from
the project folder and must remain accessible or be migrated/rebuilt separately.

## Last reported HBase failure and the applied patch

On December 2, 2026, the user's log started hashing CSVs at 15:56:10. The first progress
message was at 15:59:30. It then reported `retained 0` through roughly 2.1 million source
rows before failing when sending tweet data:

```text
storage.py: flush -> batch.put
happybase/batch.py: send -> client.mutateRows
thriftpy2: buffered transport -> socket.sendall
ConnectionAbortedError: [WinError 10053]
An established connection was aborted by the software in your host machine
```

The leading hypothesis is a stale Thrift connection after local file hashing, mapping work,
and filtering before the first tweet write. The default thread-pool Thrift server can close
idle sockets after 60 seconds. This is **not a confirmed diagnosis without the server logs**;
server restarts, network interruptions, or mismatched transport settings remain possible.
An initial `retained 0` is consistent with a chronologically ordered archive beginning in
2015 while the configured import starts in December 2017.

Changes already applied to `storage.py`:

- Open the RPC connection lazily and replace it before reuse after 30 seconds idle.
- Retry socket/transport failures on newly constructed clients/transports. Default: three
  additional attempts, with exponential backoff beginning at one second and capped at 30.
- Send explicit batches of at most 500 rows. Keep unacknowledged rows until a successful
  response, and safely replay identical puts after an ambiguous partial/complete commit.
- Give scans their own connection and resume strictly after the last yielded row after
  a transport failure, preventing duplicate observations and interference from other RPCs.
- On a context-body exception, close the connection without another flush that could hide
  the original failure. Do not automatically retry application/data errors.
- Improve errors with endpoint/transport information. Improve ingestion progress logs with
  local mapping phases and counts excluded by dates or stock universe.

The corresponding default settings are:

```yaml
storage:
  backend: hbase
  host: localhost
  port: 9090
  timeout_ms: 60000
  transport: buffered
  protocol: binary
  compat: '0.98'
  batch_size: 500
  reconnect_idle_seconds: 30
  max_retries: 3
  retry_backoff_seconds: 1.0
```

The client requires **Thrift 1**. It does not implement Kerberos, SASL, TLS, or Thrift 2.
The user's actual HBase hosting arrangement, startup command, and authentication settings
are not known. Do not blindly switch buffered/framed transport; match the server configuration.
Increasing the client socket timeout does not change the server's idle read timeout.

A failed import may be rerun with the same CSVs, dataset ID, dates, and filtering. Do not
delete/truncate tables or choose a new dataset ID solely to recover from this socket failure.
Changing the semantic inputs/settings does require a new dataset ID. Completed-stage
manifests and input signatures guard against mixing datasets.

## Verification and machine setup

Last reported validation after the recovery patch: **29 tests passed**, including ten HBase
recovery cases with simulated disconnects. Ruff also passed. Synthetic end-to-end tests cover
ingestion, tiny random BERT/upstream Kronos models, both training arms, checkpoint reload,
evaluation, and comparison. A separate integration check loaded the real pretrained FinBERT,
Kronos-small, and tokenizer and passed synthetic forward/backward/decoding checks on CPU.

These checks are not financial results. Real HBase connectivity, the user's real CSV run,
and CUDA memory/performance have not been validated by the assistant.

The expected hardware was Windows with a likely RTX 2080 Ti; the destination machine's
actual GPU is not confirmed. Defaults use FP16 CUDA autocast, training batch 4 with gradient
accumulation 8, FinBERT batch 16, and Windows DataLoader workers 0. CPU falls back to FP32.
FinBERT preprocessing and Kronos training run as separate stages. FinBERT's actual compute
precision and device type are recorded in embedding cache identity.

Recreate the environment on the destination machine; do not reuse copied virtual environments.
Use Python 3.12 and a suitable CUDA-enabled PyTorch build if training on an NVIDIA GPU,
following the README. The old assistant-created `.venv-poc` used CPU-only PyTorch for tests.
It is not the user's GPU environment. Automatic training resume is not implemented; saved
adapters can be evaluated, but this handoff does not imply resuming an interrupted optimizer loop.

## Next debugging steps

1. Open the transferred project, read this file, and verify that the active `storage.py`
   contains `_rpc`, `_retry`, and `reconnect_idle_seconds`. Inspect the actual config and
   original command overrides; `localhost` now refers to the destination computer.
2. Confirm the Python environment and GPU availability. Use `python -m pytest -q` for local
   regression tests; this does not contact a real HBase cluster.
3. With the intended HBase service available, run `python scripts/create_tables.py` with
   the same config/connection overrides used for ingestion. It checks existing families or
   creates missing tables; it does not truncate data.
4. Rerun `python scripts/ingest_tweets.py` with the same dataset ID, CSVs and semantic settings.
   Record whether ingestion now succeeds, reconnects successfully, or exhausts retries.
5. If retries fail, obtain the new complete traceback, effective non-secret connection
   settings, HBase/Thrift startup command, deployment type (WSL, Docker, remote host, etc.),
   and server logs around that same time. Use these to distinguish stale sockets from
   persistent server write errors, transport mismatches, frame limits, or network failures.
6. Once ingestion succeeds, audit tweet coverage and continue the README pipeline. Do not
   rerun completed data/model stages unnecessarily or interpret synthetic smoke metrics as
   performance on the real dataset.

## Starter message for a new chat

```text
Continue debugging this existing Kronos tweet POC. Read poc/docs/debugging_handoff.md,
poc/README.md, and my active config first, then inspect the relevant code. We last patched
HBase ingestion for WinError 10053 with a suspected idle Thrift connection; the real-cluster result is
still unconfirmed. Preserve the existing experiment decisions and continue getting the
pipeline running on this machine. I will provide the exact command and newest logs.
```
