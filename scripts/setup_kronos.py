"""Fetch/verify the pinned upstream source without changing global Git configuration."""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from kronos_poc.config import file_sha256, load_config, resolve_path, write_json  # noqa: E402
from kronos_poc.kronos_backend import source_identity  # noqa: E402


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/poc.yaml")
    args = parser.parse_args()
    cfg = load_config(args.config)
    root = resolve_path(cfg, cfg["kronos"]["source_dir"]).resolve()
    pin = cfg["kronos"]["source_commit"]
    if root.exists() and (root.parent / "kronos_source_lock.json").exists():
        # Verify imported files directly, including copied checkouts owned by another OS user.
        print(json.dumps(source_identity(cfg), indent=2))
        return
    if not root.exists():
        subprocess.run(["git", "clone", "https://github.com/shiyu-coder/Kronos.git", str(root)], check=True)
        subprocess.run(["git", "-C", str(root), "checkout", "--detach", pin], check=True)
    command = ["git", "-c", f"safe.directory={root.as_posix()}", "-C", str(root)]
    head = subprocess.check_output([*command, "rev-parse", "HEAD"], text=True).strip()
    if head != pin:
        raise ValueError(f"Existing checkout is {head}; expected {pin}. Inspect it before checking out the pin.")
    dirty = subprocess.check_output([*command, "status", "--porcelain", "--", "model"], text=True)
    if dirty.strip():
        raise ValueError("Upstream model files have local changes; inspect them before locking")
    lock = {"repository": "https://github.com/shiyu-coder/Kronos", "commit": pin,
            "files": {name: file_sha256(root / "model" / name)
                      for name in ("__init__.py", "kronos.py", "module.py")}}
    write_json(root.parent / "kronos_source_lock.json", lock)
    print(json.dumps(lock, indent=2))


if __name__ == "__main__":
    main()
