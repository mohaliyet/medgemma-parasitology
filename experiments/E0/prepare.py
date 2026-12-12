"""Prepare an isolated, private Kaggle script submission."""
import argparse
import json
import re
import shutil
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("username")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.username):
        parser.error("Enter a Kaggle username, not a URL or token.")
    source = Path(__file__).resolve().parent
    target = source.parents[1] / ".kaggle" / "e0"
    target.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source / "gpu_check.py", target / "gpu_check.py")
    metadata = {
        "id": f"{args.username}/medgemma-gpu-check",
        "title": "MedGemma GPU Check",
        "code_file": "gpu_check.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": False,
        "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (target / "kernel-metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n", encoding="utf-8"
    )
    print(f"Prepared {metadata['id']} in {target}")

if __name__ == "__main__":
    main()
