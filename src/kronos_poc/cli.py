from __future__ import annotations

import argparse
import json
import logging
from contextlib import nullcontext
from pathlib import Path

from .config import load_config, resolve_path, write_json
from .storage import open_store


def main(argv=None):
    parser = argparse.ArgumentParser(description="HBase-backed tweet/Kronos proof-of-concept pipeline")
    parser.add_argument("command", choices=["create-tables", "ingest-tweets", "audit-tweets", "download-bars",
                                             "ingest-bars", "embed-tweets", "build-dataset", "prepare-sentiment",
                                             "prepare-tfidf", "prepare-events", "prepare-lexical", "prepare-novelty",
                                             "prepare-stance",
                                             "prepare-opening-quotes", "train",
                                             "evaluate", "evaluate-text-swap", "probe-returns", "compare",
                                             "study-text", "study-opening-quotes", "study-opening-controls",
                                             "verify-dataset"])
    parser.add_argument("--config", default="configs/poc.yaml")
    parser.add_argument("--set", action="append", default=[], metavar="DOTTED.KEY=VALUE",
                        help="Override any existing YAML setting; repeat for multiple values")
    parser.add_argument("--checkpoint", help="Checkpoint for evaluation or for fitting a frozen-model return probe")
    parser.add_argument("--split", choices=["train", "validation", "test"],
                        help="Evaluation split (evaluate defaults to test, evaluate-text-swap to validation)")
    parser.add_argument("--swap-seed", type=int, default=42, help="Seed for selecting earlier-day text donors")
    parser.add_argument("--text-features", choices=["sentiment", "tfidf", "events", "lexical", "novelty", "stance"],
                        default="sentiment",
                        help="Pooled text features to add in the direct forecast study")
    parser.add_argument("--record-run", action="store_true", help="Also write run/evaluation summaries to HBase")
    parser.add_argument("--market-predictions", help="Market-arm predictions CSV for compare")
    parser.add_argument("--presence-predictions", help="Presence-arm predictions CSV for compare")
    parser.add_argument("--activity-predictions", help="Activity-arm predictions CSV for compare")
    parser.add_argument("--sentiment-predictions", help="Sentiment-arm predictions CSV for compare")
    parser.add_argument("--tfidf-predictions", help="TF–IDF arm predictions CSV for compare")
    parser.add_argument("--tweet-predictions", help="Tweet-arm predictions CSV for compare")
    parser.add_argument("--uniform-predictions", help="Uniform tweet pooling predictions CSV for compare")
    parser.add_argument("--learned-predictions", help="Learned tweet pooling predictions CSV for compare")
    parser.add_argument("--output", help="Optional JSON summary output")
    args = parser.parse_args(argv)
    if args.command in {"study-text", "study-opening-quotes", "study-opening-controls"} and args.split == "train":
        parser.error(f"{args.command} fits on train and scores on validation or test")
    if args.command == "evaluate-text-swap":
        if not args.checkpoint:
            parser.error("evaluate-text-swap requires --checkpoint")
        if args.swap_seed < 0:
            parser.error("--swap-seed must be nonnegative")
    if args.command == "probe-returns":
        if not args.checkpoint:
            parser.error("probe-returns requires --checkpoint")
        if args.split not in (None, "validation"):
            parser.error("probe-returns fits on train and scores on validation")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    cfg = load_config(args.config, args.set)
    needs_store = args.command in {"create-tables", "ingest-tweets", "audit-tweets", "ingest-bars",
                                  "embed-tweets", "build-dataset", "prepare-sentiment", "prepare-tfidf",
                                  "prepare-events", "prepare-lexical", "prepare-stance", "study-text",
                                  "prepare-opening-quotes", "study-opening-quotes",
                                  "study-opening-controls"} or args.record_run
    with open_store(cfg) if needs_store else nullcontext(None) as store:
        if args.command == "create-tables":
            store.create_tables()
            result = {"backend": cfg["storage"]["backend"], "status": "tables ready"}
        elif args.command == "ingest-tweets":
            from .ingest import ingest_tweets
            result = ingest_tweets(cfg, store)
        elif args.command == "audit-tweets":
            from .ingest import audit_tweets
            result = audit_tweets(cfg, store)
        elif args.command == "download-bars":
            from .market_download import download_bars
            result = download_bars(cfg)
        elif args.command == "ingest-bars":
            from .ingest import ingest_bars
            result = ingest_bars(cfg, store)
        elif args.command == "embed-tweets":
            from .embeddings import embed_tweets
            result = embed_tweets(cfg, store)
        elif args.command == "build-dataset":
            from .prepare import build_dataset
            result = build_dataset(cfg, store)
        elif args.command == "prepare-sentiment":
            from .sentiment import build_sentiment
            result = build_sentiment(cfg, store)
        elif args.command == "prepare-tfidf":
            from .tfidf import build_tfidf
            result = build_tfidf(cfg, store)
        elif args.command == "prepare-events":
            from .events import build_events
            result = build_events(cfg, store)
        elif args.command == "prepare-lexical":
            from .lexical import build_lexical
            result = build_lexical(cfg, store)
        elif args.command == "prepare-novelty":
            from .novelty import build_novelty
            result = build_novelty(cfg)
        elif args.command == "prepare-stance":
            from .stance import build_stance
            result = build_stance(cfg, store)
        elif args.command == "prepare-opening-quotes":
            from .opening_quotes import build_opening_quotes
            result = build_opening_quotes(cfg, store)
        elif args.command == "train":
            from .engine import train_experiments
            result = train_experiments(cfg, store)
        elif args.command == "evaluate":
            from .engine import evaluate_checkpoint
            if not args.checkpoint:
                parser.error("evaluate requires --checkpoint")
            result = evaluate_checkpoint(cfg, resolve_path(cfg, args.checkpoint), args.split or "test", store)
        elif args.command == "evaluate-text-swap":
            from .text_swap import evaluate_text_swap
            result = evaluate_text_swap(cfg, resolve_path(cfg, args.checkpoint), args.split or "validation",
                                        swap_seed=args.swap_seed)
        elif args.command == "probe-returns":
            from .return_probe import train_return_probe
            result = train_return_probe(cfg, resolve_path(cfg, args.checkpoint))
        elif args.command == "study-text":
            from .content_study import study_text
            result = study_text(cfg, store, args.text_features, args.split or "validation")
        elif args.command == "study-opening-quotes":
            from .opening_quotes import study_opening_quotes
            result = study_opening_quotes(cfg, store, args.split or "validation")
        elif args.command == "study-opening-controls":
            from .opening_controls import study_opening_controls
            result = study_opening_controls(cfg, store, args.split or "validation")
        elif args.command == "compare":
            from .metrics import compare_predictions
            predictions = [(arm, path) for arm, path in (
                ("market", args.market_predictions), ("presence", args.presence_predictions),
                ("activity", args.activity_predictions),
                ("sentiment", args.sentiment_predictions), ("tfidf", args.tfidf_predictions),
                ("tweets", args.tweet_predictions), ("tweets_uniform", args.uniform_predictions),
                ("tweets_learned", args.learned_predictions),
            ) if path]
            if len(predictions) != 2:
                parser.error("compare requires prediction files for two arms")
            (baseline_arm, baseline_path), (candidate_arm, candidate_path) = predictions
            result = compare_predictions(resolve_path(cfg, baseline_path), resolve_path(cfg, candidate_path),
                                         baseline_arm=baseline_arm, candidate_arm=candidate_arm)
        else:
            from .prepare import ForecastDataset
            dataset = ForecastDataset(resolve_path(cfg, cfg["preprocess"]["dataset_dir"]), "train", verify=True)
            result = {"status": "all array checksums verified", "manifest": dataset.manifest}
    if args.output:
        write_json(Path(args.output), result)
    print(json.dumps(result, indent=2, default=str, allow_nan=False))
    return result
