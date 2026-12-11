# Tweet-conditioned Kronos POC

This implements the five-company Kaggle tweet experiment: HBase ingestion, frozen FinBERT
CLS embeddings, equal-weight pooling, aligned 15-minute examples, and matched market-only
and tweet-conditioned Kronos post-training/evaluation. It does not run a trading strategy.

Read [the HBase schema](docs/hbase_schema.md) first. All settings live in
[configs/poc.yaml](configs/poc.yaml). Named scripts in `scripts/` and the `kronos-poc`
command expose the same implementation.

For continuation in a new chat or on another computer, read the
[debugging handoff](docs/debugging_handoff.md), which preserves the experiment decisions,
last HBase failure, applied recovery fixes, and next checks as of December 3, 2026.

## Defaults

| Setting | Default |
|---|---|
| Stocks | AAPL, AMZN, GOOG, MSFT, TSLA; GOOGL tweet associations map to GOOG |
| Imported period | 2017-12-01 inclusive through 2020-01-01 exclusive |
| Training targets | 2018-01-01 through 2019-01-01 exclusive |
| Validation targets | 2019-01-01 through 2019-07-01 exclusive |
| Test targets | 2019-07-01 through 2020-01-01 exclusive |
| Context / horizon | 24 observed regular-session bars / next same-session 15-minute bar |
| Text | Frozen ProsusAI/finbert final-layer CLS; maximum 256 tokens; uniform pooling |
| Market model | NeoQuasar/Kronos-small and Kronos-Tokenizer-base, original weights frozen |
| Adaptation | LoRA rank 8 on main self-attention Q/V in both arms; late cross-attention in tweet arm |
| GPU settings | CUDA FP16, batch size 32, one batch per optimizer update, and 0 loader workers |
| Optimization | AdamW, LR 1e-4, 5% warmup/linear decay, gradient norm 1, at most 5 epochs |
| Checkpoint selection | Equal-stock validation token CE; patience 2 |
| Forecasting | Batch size 32, 20 coarse/fine draws per example, temperature 1, top-p .9, mean decoded candle |

The old tweet corpus has data from before Alpaca's historical coverage. These example dates
use 2018-2019, with December 2017 for warm-up. You can extend the experiment, but 2015 market
bars need a provider that actually covers that year. All date ranges are half-open in the
configured exchange timezone; ingestion converts them to UTC microseconds.

## Install on Windows

Use Python 3.10+ (3.11 or 3.12 recommended) and run the commands below from this `poc` directory.
Create an isolated environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install a CUDA-enabled PyTorch build compatible with your NVIDIA driver using the
[official PyTorch selector](https://pytorch.org/get-started/locally/), **before** installing
the project. PyTorch 2.6+ is required for current Transformers checkpoint loading.
The CPU-only environment used for local validation is not a CUDA training installation.

```powershell
python -m pip install -e ".[test]"
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
python scripts/setup_kronos.py
```

Kronos source is pinned to `67b630e67f6a18c9e9be918d9b4337c960db1e9a`.
`vendor/kronos_source_lock.json` records hashes of the actual imported source files.
Hugging Face model and tokenizer revisions are resolved to commit SHAs and recorded in
embedding/dataset manifests. Downloaded weights are cached under `artifacts/huggingface`.
The initializer fetches no market or social dataset. Model weights download only when the
corresponding model stage first runs.

If GPU memory is tight, lower `finbert.batch_size`, `preprocess.token_batch_size`, or
`training.batch_size`; increase `training.accumulation_steps` to retain effective batch size.
BF16 is not the default for a Turing GPU. FinBERT preprocessing runs separately from training,
so the two model families do not need to occupy VRAM together.
`finbert.precision=fp16` uses CUDA autocast; CPU encoding uses FP32. The actual precision
and device type are part of the embedding cache identity.

## 1. Create tables and ingest tweets

Place the downloaded Kaggle files at:

```text
data/raw/Tweet.csv
data/raw/Company_Tweet.csv
```

The required source headers are:

```text
Tweet.csv:         tweet_id,post_date,body
Company_Tweet.csv: tweet_id,ticker_symbol
```

`post_date` accepts Unix seconds (the original dataset format) or an ISO timestamp. IDs are
read as strings. Additional columns are accepted. `Company.csv` is unnecessary because stock
associations come directly from `Company_Tweet.csv`. Source tweets are streamed; a local
SQLite index handles the large company-to-tweet join without loading the whole mapping into RAM.

Once HBase is running:

```powershell
python scripts/create_tables.py
python scripts/ingest_tweets.py
python scripts/audit_tweets.py --output artifacts/tweet_coverage.json
```

Default HBase settings are `localhost:9090`, Thrift 1, buffered/binary. See the schema document
for cluster setup and supported connection options. To work offline before the cluster exists,
add `--set storage.backend=sqlite` to each storage command. Use the same settings consistently.
The client refreshes idle connections and retries socket failures on fresh transports.
For `WinError 10053` during writes, see [connection recovery](docs/hbase_schema.md#connection-recovery-and-ingestion-errors).
Retry the same import after updating the code; transport failures do not require deleting tables.

Filtering preserves cashtags and financial punctuation, normalizes HTML/Unicode/whitespace,
replaces URLs/handles, and removes explicit `RT @...` retweets by default. Optional deterministic
English detection is available with `pip install -e ".[language]"` and
`--set data.language_filter=langdetect`. It is off by default because short financial posts
can be misclassified. The pipeline does not silently claim all retained tweets are English.

Select stocks using coverage before inspecting test forecasting performance. Changing the
stock list, dates, filtering, or source files requires a new `data.dataset_id`. Imports with
identical signatures are idempotent; partially completed imports can be rerun.

## 2. Obtain and load market bars

The loader requires one CSV with these columns:

```csv
symbol,timestamp,open,high,low,close,volume,vwap
AAPL,2018-01-02T14:30:00Z,42.5,42.6,42.4,42.55,100000,42.53
```

The numbers above illustrate the schema, not historical market observations. `amount` can be
supplied directly; otherwise the configured policy uses `volume * vwap`, or the explicitly
labeled `volume * mean(OHLC)` fallback. These are proxies rather than a claim of native exchange
turnover. The loader records which policy produced each candle. Prices and volumes must use
a consistent split-adjustment basis. `timestamp_label` can be `start` or `end`; naive timestamps
use `source_timezone`. Data is stored with both explicit start/end timestamps.

An optional Alpaca downloader is included. It requires your own keys and performs requests
only when you invoke it. It does not place orders or subscribe to paid services:

```powershell
$env:APCA_API_KEY_ID = "your-key"
$env:APCA_API_SECRET_KEY = "your-secret"
python scripts/download_bars.py
python scripts/ingest_bars.py
```

It requests the configured stocks/dates, `15Min`, SIP, and split adjustment; follows pagination;
and writes `data.market_csv` plus a request-metadata sidecar. Secrets are read only from the
environment and are not saved in configuration/checkpoints. Existing CSVs are not overwritten.
You can instead obtain compatible candles elsewhere and invoke only `ingest_bars.py`.

## 3. Encode and build aligned examples

```powershell
python scripts/embed_tweets.py
python scripts/build_dataset.py
python -m kronos_poc verify-dataset
```

For SQLite builds, `storage.sqlite_warm_cache` reads the database file sequentially before
pooling. This reduces cold random reads when the database fits in the OS file cache. Use
`--set storage.sqlite_warm_cache=false` to skip the warm-up on a machine with less memory.

FinBERT runs in eval/inference mode; no classifier fine-tuning or sentiment probabilities are
used. Each unique cleaned text is encoded once per model/preprocessing version. Multiple tweets
sharing that text each retain weight one. Likes, retweets, and comment counts never determine
weights or model features. Uniform means and counts are written to HBase.

The XNYS calendar supplies actual sessions, holidays, daylight saving, and early closes. Text
bins are `[start,end)`, so a tweet available exactly at 10:15 belongs to the following bin.
History can cross sessions, but the next-day opening bar is never a 15-minute target of the
previous close. A separate summary of the previous session's close through today's open
includes overnight/weekend/holiday discussion and is carried through the current session.

For 24 history bars, the tweet arm has 24 regular slots plus one off-hours slot. Empty slots
are masked. A learned null key is enabled only when every real slot is empty. Embeddings are
concatenated with `has_posts` and `log1p(post_count)`, projected, and given bin-kind plus elapsed
age/duration features. Cross-attention modifies only the final Kronos hidden state through a
gate initialized to zero. There is one platform in this POC, so no redundant platform embedding.

Each example's mean/std are fitted on that example's observed history. Historical input tokens
are encoded without the target. Target tokens come from a separate history-plus-target encoding,
using the same history-only normalization. Only the final forecast position contributes to loss.
No global scaler is fitted on validation/test data. Target intervals determine the split; past
history can legitimately reach into an earlier split. Missing market bars invalidate affected
windows. Unknown source tweet gaps cannot be reconstructed; archive coverage is an explicit
assumption recorded in the manifest.

Array exports are memory-mapped during training, and shared pooled vectors are indexed rather
than copied into every window. `manifest.json` is written last and includes array checksums.
Preparation refuses a nonempty output directory; select a new `preprocess.dataset_dir` to rebuild.

## 4. Train the experiment arms

```powershell
python scripts/train.py
```

The default command trains `market` and `tweets`. Each configured arm starts independently from
the same pretrained checkpoint, uses the same Q/V LoRA rank and placement, and sees the same
aligned examples. It samples stocks uniformly and then origins within stock, uses AdamW with
gradient accumulation, clipping, warmup, and decay, evaluates validation each epoch, and saves
`best.pt`, `last.pt`, `history.json`, and `run.json`.

The optional `activity` arm uses the tweet fusion architecture with a zero-filled pooled text
vector during training and evaluation. It retains tweet presence, log-count, bin type, age,
duration, and the usual empty-slot mask. It uses the existing dataset export.

```powershell
python -m kronos_poc train --set "training.arms=[activity]"
```

To compare learned tweet pooling with uniform averaging of the same tweets, export up to eight
of the most recent available tweets per bin from the existing embedding cache. The export stores
their vectors in a shared NumPy array. SQLite uses its existing tables and records the dataset
manifest as usual.

```powershell
python -m kronos_poc build-dataset --set preprocess.tweets_per_bin=8 --set preprocess.dataset_dir=artifacts/dataset-tweet-pooling
python -m kronos_poc train --set "training.arms=[tweets_uniform,tweets_learned]" --set preprocess.dataset_dir=artifacts/dataset-tweet-pooling
```

Both arms receive the same selected tweets, full bin counts, and timing features. `tweets_uniform`
averages the selected vectors. `tweets_learned` gives them weights using two trainable projections
of the tweet embeddings and the final market hidden state. The weights start uniform and are
learned jointly with fusion and LoRA from the next-candle token loss.

The `sentiment` arm uses the activity features and five sentiment summaries in the existing
fusion block. It computes the mean, population standard deviation, minimum, and maximum of
FinBERT's positive probability minus negative probability, plus the mean non-neutral probability.
Preparation scores each cached tweet embedding with the original frozen FinBERT classifier and
standardizes the bin summaries using populated training bins. The features are saved alongside
the dataset with their own checksum and signature, so the same activity checkpoint can be used
as a control on the same forecast windows.

```powershell
python -m kronos_poc prepare-sentiment
python -m kronos_poc train --set "training.arms=[sentiment]"
```

The `tfidf` arm uses the activity features and 128 lexical features from cleaned tweet text.
Preparation fits TF–IDF on up to 100,000 tweets sampled from the training period with a fixed
seed. It uses up to 25,000 terms made of single words and two-word phrases, then fits truncated
SVD to compress those terms. It averages the projected tweets within each existing time bin
and standardizes the result using populated training bins. Preparation saves the features under
`artifacts/dataset/tfidf` alongside the existing export and uses the stored clean text in SQLite.

```powershell
python -m pip install -e ".[tfidf]"
python -m kronos_poc prepare-tfidf
python -m kronos_poc train --set "training.arms=[tfidf]"
```

Loss is the mean of coarse/fine cross-entropy. Fine conditioning uses a detached sampled coarse
token, matching the upstream convention; it is not labeled exact joint log likelihood.
Biases, normalization parameters and the scalar fusion gate receive no weight decay.

Validation token CE is the default checkpoint selector because it is the proposal's primary
objective. `training.selection_metric=return_mae` switches selection to equal-stock decoded
return MAE. The test split is never used during training or checkpoint selection. Checkpoints
contain trainable adapters/fusion parameters and optimizer state, with pinned pretrained model
references; they are not standalone copies of all frozen weights. Automatic training resume
is not implemented. The saved last optimizer state is available for a future resume extension.

For a shorter first real run:

```powershell
python scripts/train.py --set training.epochs=1 --set training.max_train_samples=1000 --set evaluation.max_samples=200 --set evaluation.sample_count=3
```

Caps are for debugging. Final evaluation should use `evaluation.max_samples=null`. The evaluation
cap selects complete forecast cutoffs so the small cross-stock RankIC remains interpretable.
Its size can exceed the cap by at most one first cutoff when the cap is smaller than the stock count.

## 5. Evaluate and compare

Replace the two run directories below with the values printed by training:

```powershell
python scripts/evaluate.py --checkpoint artifacts/runs/MARKET_RUN/best.pt --split test
python scripts/evaluate.py --checkpoint artifacts/runs/TWEET_RUN/best.pt --split test
python scripts/compare.py --market-predictions artifacts/runs/MARKET_RUN/predictions-test-HASH.csv --tweet-predictions artifacts/runs/TWEET_RUN/predictions-test-HASH.csv
```

For the activity control, evaluate its checkpoint with the same split and decoding settings
and pass `--activity-predictions` with `--tweet-predictions` to `compare`.
For the two pooling arms, evaluate both checkpoints with the `dataset-tweet-pooling` export
and pass `--uniform-predictions` and `--learned-predictions` to `compare`.
For sentiment, pass `--activity-predictions` and `--sentiment-predictions`.
For TF–IDF, pass `--activity-predictions` and `--tfidf-predictions`.

To test whether a trained model uses the timing of its pooled text features, evaluate the
same checkpoint with aligned text and with text borrowed from earlier days.

```powershell
python -m kronos_poc evaluate-text-swap --checkpoint artifacts/runs/TFIDF_RUN/best.pt --swap-seed 42
```

This defaults to validation and supports `tfidf`, `sentiment`, and the mean-embedding `tweets`
arm. Each populated bin can borrow a vector from the preceding 28 calendar days for the same
ticker, local end time, bin kind and duration, with half to twice as many tweets.
Empty and unmatched bins keep their original text. The two passes use identical market
inputs, counts, bin timing, and decoding settings. The run directory gets a
`text-swap-metrics-*.json` with match coverage and metric differences, plus a
`text-swap-pairs-*.csv` with both predictions for each forecast origin.

Evaluation generates target-free sampled forecasts, decodes them with the frozen tokenizer,
undoes historical normalization, and writes per-origin predictions plus JSON metrics:

- Macro (equal-stock) and per-stock coarse/fine/average CE.
- Next-candle return MAE/RMSE, close MAE and directional accuracy.
- A persistence baseline predicting zero return.
- Cross-stock Spearman RankIC at cutoffs with at least three stocks and nonconstant ranks.
- Counts, decoding settings, elapsed time, and invalid decoded-candle frequency.

Returns are fractions, not percentages. Directional accuracy excludes zero actual returns.
Evaluation reports invalid decoded candles. Pairwise comparison requires the same dataset,
forecast origins, evaluation settings, and random seed. The JSON identifies the baseline and
candidate arms. Negative paired deltas favor the candidate arm. The differences are descriptive
because overlapping forecast windows are dependent.

Run files are always local. Add `--record-run` to train/evaluate to also persist summaries in
the `runs` HBase table. Training/evaluation otherwise require no HBase connection after export.

## Probe a frozen checkpoint for return prediction

```powershell
python -m kronos_poc probe-returns --checkpoint artifacts/runs/MARKET_RUN/best.pt --set training.batch_size=256 --set training.learning_rate=0.001
```

The probe freezes the checkpoint, extracts the final history hidden state, and fits a single
linear output on the training split. Its zero initialization predicts zero return. It learns
next-candle close-to-close returns in basis points by minimizing absolute error. The command
selects the head by equal-stock validation return MAE and reports the zero-return baseline on
the same windows. It uses the requested training batch size, learning rate, weight decay, and
epoch count for the head. It writes the head and metrics under `artifacts/runs/return-probes/`.
The metrics JSON reports returns as fractions and the per-epoch learning curves in basis points.

## Change dates and other settings

Edit the YAML or repeat `--set dotted.key=value` on any named script:

```powershell
python scripts/ingest_tweets.py --set data.dataset_id=top5_2016_2019 --set data.start=2016-01-01
python scripts/train.py --set training.batch_size=2 --set training.accumulation_steps=16 --set "training.seeds=[42,43,44]"
python scripts/evaluate.py --checkpoint artifacts/runs/TWEET_RUN/best.pt --set evaluation.sample_count=50
```

Keep one coherent config file per experiment rather than repeating different ingestion/build
settings accidentally. Moving split dates requires rebuilding aligned examples into a new output
directory. Changing data dates/universe/filtering also requires a new HBase dataset ID and reimport.
The default source is old enough that overlap with Kronos pretraining cannot be ruled out; report
the experiment as adaptation under a shared pretrained initialization, with that limitation.

## Verify before real training

```powershell
python -m pytest -q
python scripts/smoke_test.py --output artifacts/smoke
python scripts/check_pretrained.py
```

The offline smoke test creates synthetic CSVs, uses SQLite, encodes with a tiny random BERT,
uses the actual upstream Kronos/tokenizer classes with tiny random weights, trains both arms,
reloads selected checkpoints, evaluates, and compares results. Its metrics are **not research
results**. It downloads no pretrained weights and contacts no HBase server. Tests also cover
cutoff boundaries, uniform pooling, exact IDs/Google aliases, normalization leakage, market
calendar boundaries, empty-text masking, frozen weights, and target-free generation.

`check_pretrained.py` is a separate, optional integration check: it downloads the configured
real pretrained weights into the workspace cache and checks FinBERT encoding plus both model
arms' forward/backward/decoding on synthetic inputs. It also produces no financial evidence.

Live HBase/Thrift connectivity and CUDA memory/performance still need validation on your actual
cluster/GPU. A first real-data run also needs the downloaded CSVs, market candles, and model weights.

## Primary implementation references

- [Kronos source](https://github.com/shiyu-coder/Kronos), pinned in `vendor/kronos_source_lock.json`.
- [FinBERT model](https://huggingface.co/ProsusAI/finbert); the downloaded revision is recorded.
- [HappyBase API](https://happybase.readthedocs.io/en/latest/api.html).
- [Alpaca historical bars](https://docs.alpaca.markets/us/reference/stockbars).

Upstream Kronos retains its own license in `vendor/Kronos/LICENSE`. Model/dataset licenses are
not replaced by this code's packaging. Consult the respective source terms for actual use.
