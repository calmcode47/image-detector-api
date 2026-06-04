"""
tools/create_manifest.py
─────────────────────────────────────────────────────────────────────
Scans the weights/ directory and creates a manifest.json recording
all checkpoints with their metadata.

Usage:
  python tools/create_manifest.py
  python tools/create_manifest.py --set_active detector_v3_best.pth
"""

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

import torch

WEIGHTS_DIR = Path("weights")


def get_file_hash(path: Path) -> str:
    sha256 = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            sha256.update(chunk)
    return sha256.hexdigest()[:16]


def scan_weights() -> list:
    entries = []
    for pth_file in sorted(WEIGHTS_DIR.glob("*.pth")):
        try:
            ckpt = torch.load(
                pth_file, map_location="cpu", weights_only=True)
            entry = {
                "file":          pth_file.name,
                "size_mb":       round(pth_file.stat().st_size / 1e6, 1),
                "sha256_short":  get_file_hash(pth_file),
                "model_version": ckpt.get("model_version", "unknown"),
                "val_acc":       round(ckpt.get("val_acc", 0) * 100, 2),
                "epoch":         ckpt.get("epoch", "?"),
                "modified":      datetime.fromtimestamp(
                    pth_file.stat().st_mtime).strftime("%Y-%m-%d %H:%M"),
            }
        except Exception as e:
            entry = {
                "file":    pth_file.name,
                "size_mb": round(pth_file.stat().st_size / 1e6, 1),
                "error":   str(e),
            }
        entries.append(entry)
    return entries


def run(set_active: str = None):
    print("\n📋  SentryEye Weight Manifest")
    print(f"    Scanning {WEIGHTS_DIR}/\n")

    entries = scan_weights()

    manifest_path = Path("weights/calibration.json")
    active_file   = "detector_v3_best.pth"
    if manifest_path.exists():
        with open(manifest_path) as f:
            existing = json.load(f)
        active_file = existing.get("active_weights", active_file)

    if set_active:
        active_file = set_active

    manifest = {
        "active_weights":    active_file,
        "last_updated":      datetime.utcnow().isoformat(),
        "checkpoints":       entries,
    }

    # Merge with existing calibration.json (preserve threshold, temperature)
    if manifest_path.exists():
        with open(manifest_path) as f:
            existing_cal = json.load(f)
        manifest["threshold"]   = existing_cal.get("threshold", 0.55)
        manifest["temperature"] = existing_cal.get("temperature", 1.0)
        manifest["weights"]     = active_file

    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"  {'File':<40} {'Version':>8} {'Val Acc':>9} {'Epoch':>6}")
    print(f"  {'-'*68}")
    for e in entries:
        if "error" in e:
            print(f"  {e['file']:<40} {'ERROR':>8}")
            continue
        active = " ← ACTIVE" if e["file"] == active_file else ""
        print(f"  {e['file']:<40} {e.get('model_version','?'):>8} "
              f"{e.get('val_acc', 0):>8.1f}% "
              f"{str(e.get('epoch','?')):>6}{active}")

    print(f"\n  Manifest saved → weights/calibration.json")
    print(f"  Active weights: {active_file}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--set_active", default=None,
                        help="Set this file as the active weights")
    args = parser.parse_args()
    run(args.set_active)
