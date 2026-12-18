"""Prepare the diagnostic notebook for an existing private Kaggle kernel."""
import argparse
import json
import re
import shutil
from pathlib import Path

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--notebook-id", required=True)
p.add_argument("--dataset", required=True)
a = p.parse_args()
for value in (a.notebook_id, a.dataset):
    if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", value):
        p.error("Expected owner/slug")
source = Path(__file__).resolve().parent
target = source.parents[1] / ".kaggle" / "diagnostic"
target.mkdir(parents=True, exist_ok=True)
shutil.copyfile(source / "diagnostic.ipynb", target / "diagnostic.ipynb")
meta = dict(id=a.notebook_id, title="MedGemma E1 p1.5v2_test 1120",
            code_file="diagnostic.ipynb", language="python", kernel_type="notebook",
            is_private=True, enable_gpu=True, enable_internet=True,
            machine_shape="NvidiaTeslaT4", dataset_sources=[a.dataset],
            competition_sources=[], kernel_sources=[])
(target / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print(target)
