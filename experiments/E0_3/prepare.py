"""Generate a private CPU-only Kaggle schema inspection notebook."""
import argparse
import hashlib
import json
import re
from pathlib import Path

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("username")
    parser.add_argument("--dataset", required=True, help="Kaggle owner/slug, not a token")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.username):
        parser.error("Enter a Kaggle username.")
    if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", args.dataset):
        parser.error("Enter a Kaggle dataset owner/slug.")
    source = Path(__file__).resolve().parent
    raw = (source / "inspect_schema.py").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    target = source.parents[1] / ".kaggle" / "e0-3-schema"
    target.mkdir(parents=True, exist_ok=True)
    root = "/kaggle/input/datasets/" + args.dataset
    code = f"DATASET_ROOT = {root!r}\nSOURCE_SHA256 = {digest!r}\n" + raw.decode("utf-8")
    notebook = {"nbformat": 4, "nbformat_minor": 4,
                "metadata": {"kernelspec": {"display_name": "Python 3",
                            "language": "python", "name": "python3"}},
                "cells": [{"cell_type": "code", "metadata": {}, "outputs": [],
                           "execution_count": None, "source": code.splitlines(keepends=True)}]}
    metadata = {"id": f"{args.username}/medgemma-microscopy-schema",
                "title": "MedGemma Microscopy Schema", "code_file": "schema.ipynb",
                "language": "python", "kernel_type": "notebook", "is_private": True,
                "enable_gpu": False, "enable_internet": False,
                "dataset_sources": [args.dataset], "competition_sources": [], "kernel_sources": []}
    for name, obj in (("schema.ipynb", notebook), ("kernel-metadata.json", metadata)):
        (target / name).write_text(json.dumps(obj, indent=2)+"\n", encoding="utf-8")
    print(f"Prepared private CPU notebook in {target}; source SHA256 {digest}")

if __name__ == "__main__":
    main()
