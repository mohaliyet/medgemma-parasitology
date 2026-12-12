"""Build a private Kaggle notebook from the tracked synthetic check."""
import argparse
import hashlib
import json
import re
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("username")
    parser.add_argument("--budget", type=int, choices=(280, 1120), default=280)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.username):
        parser.error("Enter a Kaggle username, not a token or URL.")
    source = Path(__file__).resolve().parent
    high = args.budget == 1120
    target = source.parents[1] / ".kaggle" / ("e0-2b" if high else "e0-2")
    target.mkdir(parents=True, exist_ok=True)
    raw = (source / "model_check.py").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    def cell(code):
        return {"cell_type": "code", "metadata": {}, "execution_count": None,
                "outputs": [], "source": code.splitlines(keepends=True)}
    notebook = {
        "nbformat": 4, "nbformat_minor": 4,
        "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}},
        "cells": [
            cell("import subprocess, sys\nsubprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check', 'transformers==5.15.0', 'accelerate==1.15.0', 'huggingface_hub==1.33.0'], check=True)\n"),
            cell(f"SOURCE_SHA256 = {digest!r}\nVISUAL_TOKEN_BUDGET = {args.budget}\n" + raw.decode("utf-8")),
        ],
    }
    slug = "medgemma-e4b-high-resolution" if high else "medgemma-e4b-check"
    metadata = {"id": f"{args.username}/{slug}",
                "title": "MedGemma E4B High Resolution" if high else "MedGemma E4B Check", "code_file": "model_check.ipynb",
                "language": "python", "kernel_type": "notebook", "is_private": True,
                "enable_gpu": True, "enable_internet": True,
                "machine_shape": "NvidiaTeslaT4", "dataset_sources": [],
                "competition_sources": [], "kernel_sources": []}
    for name, obj in (("model_check.ipynb", notebook), ("kernel-metadata.json", metadata)):
        (target / name).write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {metadata['id']} in {target}; budget {args.budget}; source SHA256 {digest}")

if __name__ == "__main__":
    main()
