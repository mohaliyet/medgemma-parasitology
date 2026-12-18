"""Update one existing private Kaggle notebook with the two 50-image smoke runs."""
import argparse
import hashlib
import json
import re
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--notebook-id",required=True,help="Exact existing owner/slug; do not invent a new slug")
    p.add_argument("--dataset",required=True)
    p.add_argument("--dataset-version",type=int,required=True)
    p.add_argument("--annotation-sha256",nargs=2,required=True,metavar=("P15","P30"))
    a=p.parse_args()
    for value in (a.notebook_id,a.dataset):
        if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+",value):
            p.error("Expected owner/slug")
    if a.dataset_version<1 or len(set(a.annotation_sha256))!=2 or any(
            not re.fullmatch("[0-9a-f]{64}",v) for v in a.annotation_sha256):
        p.error("Expected dataset version and both qualified annotation hashes")
    source=Path(__file__).resolve().parent
    modules={"evaluation":source/"evaluation.py","pilot":source/"pilot.py",
             "model_check":source.parent/"E0_2"/"model_check.py",
             "smoke":source/"smoke.py"}
    content={k:v.read_text(encoding="utf-8") for k,v in modules.items()}
    hashes={k:hashlib.sha256(v.encode()).hexdigest() for k,v in content.items()}
    # Preserve the original E1 inference identity to allow exact checkpoint reuse.
    original_hashes={k:hashes[k] for k in ("evaluation","pilot","model_check")}
    original_hashes["prepare_final"]=hashlib.sha256((source/"prepare_final.py").read_bytes()).hexdigest()
    configs={}
    for split,ann in zip(("p1.5v2_test","p3.0_test"),a.annotation_sha256):
        configs[split]=dict(root="/kaggle/input/datasets/"+a.dataset+"/"+split,
                            split=split,dataset_version=a.dataset_version,budget=1120,
                            development_only=False,protocol="E1-zero-shot-v1",
                            expected_annotation_sha256=ann,source_sha256=original_hashes)
    def cell(code):
        return dict(cell_type="code",metadata={},outputs=[],execution_count=None,source=code.splitlines(keepends=True))
    setup="import sys\nfrom pathlib import Path\nmodule_dir = Path('/kaggle/working/.final_source')\nmodule_dir.mkdir(exist_ok=True)\n"
    for name,value in content.items():
        setup+=f"(module_dir / {name+'.py'!r}).write_text({value!r}, encoding='utf-8')\n"
    setup+="sys.path.insert(0, str(module_dir))\n"
    notebook=dict(nbformat=4,nbformat_minor=4,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}},
        cells=[cell("import subprocess,sys\nsubprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','transformers==5.15.0','accelerate==1.15.0','huggingface_hub==1.33.0'],check=True)\n"),
               cell(setup),
               cell("# Verify private dataset version. Restore trusted private checkpoint folders before running inference, if available.\n"+f"CONFIGS = {configs!r}\nfrom smoke import run_smoke\n"),
               cell("p15_report = run_smoke(CONFIGS['p1.5v2_test'])\n"),
               cell("p30_report = run_smoke(CONFIGS['p3.0_test'])\n"),
               cell("import json\nfrom pilot import atomic_json\ncombined = {'experiment':'E1-smoke50','passed':bool(p15_report.get('passed') and p30_report.get('passed')),'reports':{'P1.5v2':p15_report,'P3.0':p30_report}}\natomic_json(Path('/kaggle/working/smoke50_report.json'),combined)\nprint(json.dumps(combined,indent=2,allow_nan=False))\n")])
    # Existing notebook ID is explicit; no per-dataset or per-budget slug.
    meta=dict(id=a.notebook_id,title="MedGemma E1 p1.5v2_test 1120",
              code_file="smoke.ipynb",language="python",kernel_type="notebook",is_private=True,
              enable_gpu=True,enable_internet=True,machine_shape="NvidiaTeslaT4",
              dataset_sources=[a.dataset],competition_sources=[],kernel_sources=[])
    target=source.parents[1]/".kaggle"/"e1-smoke"
    target.mkdir(parents=True,exist_ok=True)
    for name,obj in (("smoke.ipynb",notebook),("kernel-metadata.json",meta)):
        (target/name).write_text(json.dumps(obj,indent=2)+"\n")
    print(f"Prepared update for existing notebook {a.notebook_id} in {target}; smoke source SHA256 {hashes['smoke']}")

if __name__=="__main__":
    main()
