"""Generate private development-only notebooks; no dataset identifiers committed."""
import argparse
import hashlib
import json
import re
from pathlib import Path, PurePosixPath

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("username")
    p.add_argument("--dataset",required=True)
    p.add_argument("--split",required=True,help="Relative development directory (or .)")
    p.add_argument("--annotation",default="valid.json")
    p.add_argument("--budget",type=int,choices=(280,1120),default=1120)
    p.add_argument("--final-annotation-sha256",nargs=2,required=True)
    p.add_argument("--confirm-development",action="store_true",required=True)
    a=p.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+",a.username) or not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+",a.dataset):
        p.error("Expected username and owner/slug")
    for value in (a.split,a.annotation):
        path=PurePosixPath(value)
        if path.is_absolute() or ".." in path.parts or any(
                re.search(r"(^|[._-])(test|final|cal|calibration)([._-]|$)",part,re.I) for part in path.parts):
            p.error("Use a development-only split and annotation, not test or calibration")
    if len(set(a.final_annotation_sha256))!=2 or any(not re.fullmatch("[0-9a-f]{64}",s) for s in a.final_annotation_sha256):
        p.error("Provide both final annotation SHA-256 digests")
    source=Path(__file__).resolve().parent
    modules={"evaluation":source/"evaluation.py","pilot":source/"pilot.py",
             "model_check":source.parent/"E0_2"/"model_check.py"}
    content={k:v.read_text(encoding="utf-8") for k,v in modules.items()}
    hashes={k:hashlib.sha256(v.encode()).hexdigest() for k,v in content.items()}
    hashes["prepare_pilot"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    root="/kaggle/input/datasets/"+a.dataset+"/"+a.split
    config=dict(root=root,annotation=a.annotation,budget=a.budget,development_only=True,
                forbidden_annotation_sha256=a.final_annotation_sha256,source_sha256=hashes)
    def cell(code):
        return dict(cell_type="code",metadata={},outputs=[],execution_count=None,source=code.splitlines(keepends=True))
    setup="import sys\nfrom pathlib import Path\nmodule_dir = Path('/kaggle/working/.pilot_source')\nmodule_dir.mkdir(exist_ok=True)\n"
    for name,text in content.items():
        setup+=f"(module_dir / {name+'.py'!r}).write_text({text!r}, encoding='utf-8')\n"
    setup+="sys.path.insert(0, str(module_dir))\n"
    notebook=dict(nbformat=4,nbformat_minor=4,metadata={"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"}},
                  cells=[cell("import subprocess,sys\nsubprocess.run([sys.executable,'-m','pip','install','--disable-pip-version-check','transformers==5.15.0','accelerate==1.15.0','huggingface_hub==1.33.0'],check=True)\n"),
                         cell(setup),cell("# Optional: restore a trusted private checkpoint folder here before running the next cell.\n"),
                         cell(f"from pilot import run\nreport = run({config!r})\n")])
    slug=f"medgemma-development-{a.budget}"
    meta=dict(id=f"{a.username}/{slug}",title=f"MedGemma Development {a.budget}",
              code_file="pilot.ipynb",language="python",kernel_type="notebook",is_private=True,
              enable_gpu=True,enable_internet=True,machine_shape="NvidiaTeslaT4",
              dataset_sources=[a.dataset],competition_sources=[],kernel_sources=[])
    target=source.parents[1]/".kaggle"/f"e0-3-pilot-{a.budget}"
    target.mkdir(parents=True,exist_ok=True)
    for name,obj in (("pilot.ipynb",notebook),("kernel-metadata.json",meta)):
        (target/name).write_text(json.dumps(obj,indent=2)+"\n")
    print(f"Prepared private development notebook: {target}; source digests {hashes}")

if __name__=="__main__":
    main()
