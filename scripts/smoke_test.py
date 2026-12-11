import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kronos_poc.smoke import run_smoke  # noqa: E402

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Offline synthetic-data/tiny-model pipeline check")
    parser.add_argument("--output", default="artifacts/smoke")
    parser.add_argument("--config", default="configs/poc.yaml")
    args = parser.parse_args()
    print(json.dumps(run_smoke(args.output, args.config), indent=2, default=str))
