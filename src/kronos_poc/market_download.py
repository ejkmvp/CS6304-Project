"""Optional authenticated Alpaca download. Never called by ingestion or training."""
from __future__ import annotations

import csv
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request

from .config import data_bounds, from_us, resolve_path, write_json


def download_bars(cfg):
    api_key, secret = os.getenv("APCA_API_KEY_ID"), os.getenv("APCA_API_SECRET_KEY")
    if not api_key or not secret:
        raise ValueError("Set APCA_API_KEY_ID and APCA_API_SECRET_KEY in the environment")
    output = resolve_path(cfg, cfg["data"]["market_csv"])
    if output.exists():
        raise FileExistsError(f"Refusing to replace {output}; choose another data.market_csv")
    output.parent.mkdir(parents=True, exist_ok=True)
    start, end = data_bounds(cfg)
    params = {"symbols": ",".join(cfg["data"]["tickers"]), "timeframe": "15Min",
              "start": from_us(start).isoformat(), "end": from_us(end - 1).isoformat(),
              "feed": cfg["market"]["feed"], "adjustment": cfg["market"]["adjustment"],
              "limit": 10000, "sort": "asc"}
    if cfg["market"]["timestamp_column"] != "timestamp" or cfg["market"]["timestamp_label"] != "start":
        raise ValueError("Alpaca downloader requires timestamp_column=timestamp and timestamp_label=start")
    partial = output.with_suffix(output.suffix + ".partial")
    rows = 0
    seen_tokens = set()
    with partial.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["symbol", "timestamp", "open", "high", "low", "close",
                                                   "volume", "vwap", "trade_count"])
        writer.writeheader()
        while True:
            request = urllib.request.Request(
                "https://data.alpaca.markets/v2/stocks/bars?" + urllib.parse.urlencode(params),
                headers={"APCA-API-KEY-ID": api_key, "APCA-API-SECRET-KEY": secret},
            )
            for attempt in range(6):
                try:
                    with urllib.request.urlopen(request, timeout=60) as response:
                        payload = json.load(response)
                    break
                except urllib.error.HTTPError as exc:
                    if exc.code not in {429, 500, 502, 503, 504} or attempt == 5:
                        raise
                    time.sleep(min(2 ** attempt, 30))
            for ticker, bars in (payload.get("bars") or {}).items():
                for bar in bars:
                    writer.writerow({"symbol": ticker, "timestamp": bar["t"], "open": bar["o"],
                                     "high": bar["h"], "low": bar["l"], "close": bar["c"],
                                     "volume": bar["v"], "vwap": bar.get("vw", ""),
                                     "trade_count": bar.get("n", "")})
                    rows += 1
            token = payload.get("next_page_token")
            if not token:
                break
            if token in seen_tokens:
                raise ValueError("Alpaca repeated a pagination token; incomplete .partial file retained")
            seen_tokens.add(token)
            params["page_token"] = token
            time.sleep(0.32)
    if not rows:
        raise ValueError("Alpaca returned no bars; .partial file retained for inspection")
    partial.replace(output)
    write_json(str(output) + ".metadata.json", {"rows": rows, "request": {k: v for k, v in params.items()
                                                                         if k != "page_token"}})
    return {"path": str(output), "rows": rows}
