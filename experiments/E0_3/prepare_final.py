"""Generate a private E1 notebook with frozen protocol and cumulative operational stop."""
import argparse
import hashlib
import json
import re
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("username")
    p.add_argument("--dataset",required=True)
    p.add_argument("--dataset-version",type=int,required=True,help="Version shown in Kaggle; verify attached version manually")
    p.add_argument("--split",choices=("p1.5v2_test","p3.0_test"),required=True)
    p.add_argument("--annotation-sha256",required=True)
    p.add_argument("--budget",type=int,choices=(280,1120),default=1120)
    a=p.parse_args()
    if (not re.fullmatch(r"[A-Za-z0-9_-]+",a.username)
        or not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+",a.dataset)
        or a.dataset_version<1 or not re.fullmatch("[0-9a-f]{64}",a.annotation_sha256)):
        p.error("Invalid username, dataset, version or annotation fingerprint")
    source=Path(__file__).resolve().parent
    modules={"evaluation":source/"evaluation.py","pilot":source/"pilot.py",
             "model_check":source.parent/"E0_2"/"model_check.py"}
    content={k:v.read_text(encoding="utf-8") for k,v in modules.items()}
    hashes={k:hashlib.sha256(v.encode()).hexdigest() for k,v in content.items()}
    hashes["prepare_final"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    config=dict(root="/kaggle/input/datasets/"+a.dataset+"/"+a.split,split=a.split,
                dataset_version=a.dataset_version,budget=a.budget,development_only=False,
                protocol="E1-zero-shot-v1",expected_annotation_sha256=a.annotation_sha256,
                source_sha256=hashes)
    def cell(code):
        return dict(cell_type="code",metadata={},outputs=[],execution_count=None,source=code.splitlines(keepends=True))
    setup="import sys\nfrom pathlib import Path\nmodule_dir = Path('/kaggle/working/.final_source')\nmodule_dir.mkdir(exist_ok=True)\n"
    for name,text in content.items():
        setup+=f"(module_dir / {name+'.py'!r}).write_text({text!r}, encoding='utf-8')\n"
    setup+="sys.path.insert(0, str(module_dir))\n"
    notebook=dict(nbformat=4,nbformat_minor=4,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}},
                  cells=[cell("import subprocess,sys\nsubprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','transformers==5.15.0','accelerate==1.15.0','huggingface_hub==1.33.0'],check=True)\n"),
                         cell(setup),
                         cell("# Verify attached dataset version matches CONFIG. Restore trusted private checkpoint if resuming.\n"+f"CONFIG = {config!r}\nfrom pilot import run\n"),
                         cell("# Operational check: 10 cumulative images, no interim accuracy. Keep checkpoint.\nreport = run(CONFIG, stop_after=10)\n"),
                         cell("# Run this cell separately after operational check. Do not alter CONFIG.\nif report.get('operational_passed') is True:\n    report = run(CONFIG, stop_after=0)\nelse:\n    print('Operational check incomplete; resolve infrastructure issue first.')\n")])
    slug=f"medgemma-e1-{a.split.replace('.','-').replace('_','-')}-{a.budget}"
    meta=dict(id=f"{a.username}/{slug}",title=f"MedGemma E1 {a.split} {a.budget}",
              code_file="final.ipynb",language="python",kernel_type="notebook",is_private=True,
              enable_gpu=True,enable_internet=True,machine_shape="NvidiaTeslaT4",
              dataset_sources=[a.dataset],competition_sources=[],kernel_sources=[])
    target=source.parents[1]/".kaggle"/f"e1-{a.split}-{a.budget}"
    target.mkdir(parents=True,exist_ok=True)
    for name,obj in (("final.ipynb",notebook),("kernel-metadata.json",meta)):
        (target/name).write_text(json.dumps(obj,indent=2)+"\n")
    print(f"Prepared private E1 notebook: {target}; source digests {hashes}")

if __name__=="__main__":
    main()
