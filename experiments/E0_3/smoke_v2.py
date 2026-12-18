"""Exploratory 50-image evaluation using unchanged E1 inference and checkpoints."""
import json
import statistics
from pathlib import Path

from evaluation import evaluate, load_coco
from pilot import Checkpoint, atomic_json, response_from_row, run, digest, encode

LIMIT = 10

def summarize(samples, rows, budget, limit=LIMIT):
    if len(samples) < limit:
        raise ValueError("Insufficient manifest images")
    subset = tuple(sorted(samples, key=lambda s:s.image_id)[:limit])
    if any(s.image_id not in rows for s in subset):
        raise ValueError("Smoke subset incomplete")
    responses = {}
    bare = truncated = valid_empty = 0
    times = []
    visual_tokens = []
    for s in subset:
        row = rows[s.image_id]
        pred, valid, bare_json = response_from_row(row,s.width,s.height,budget)
        responses[s.image_id] = (pred,valid)
        bare += int(bare_json)
        truncated += int(row["truncated"])
        valid_empty += int(valid and not pred)
        times.append(row["generation_seconds"])
        visual_tokens.append(row["visual_tokens"])
    return dict(
        scope="exploratory_convenience_subset",
        sampling="first_50_ascending_coco_image_id" if limit==50 else "ascending_coco_image_id",
        subset_images=len(subset), full_manifest_images=len(samples),
        subset_id_sha256=digest(encode([s.image_id for s in subset])),
        primary=evaluate(subset,responses),
        raw_geometry=evaluate(subset,responses,raw_geometry=True),
        bare_valid_responses=bare, valid_empty_responses=valid_empty,
        truncated_responses=truncated,
        generation_seconds={"total":sum(times),"median":statistics.median(times)},
        actual_visual_tokens={"min":min(visual_tokens),"max":max(visual_tokens)})

def run_smoke(config):
    if config.get("protocol")!="E1-zero-shot-v2" or config.get("budget")!=1120:
        raise ValueError("Expected frozen primary E1 configuration")
    output=Path("/kaggle/working")
    split=config["split"]
    result_path=output/f"smoke10_v2_{split}_1120.json"
    report={"experiment":"E1-smoke10_v2","split":split,"target_images":LIMIT,
            "passed":False,"stage":"inference"}
    # A failed retry must not leave a stale success report.
    atomic_json(result_path,report)
    try:
        operational=run(config,stop_after=LIMIT)
        report.update(completed=operational.get("completed",0),
                      full_manifest_images=operational.get("images"),
                      operational_stage=operational.get("stage"))
        if operational.get("operational_passed") is not True:
            report["error_type"]=operational.get("error_type","IncompleteInference")
            return report
        report["stage"]="evaluation"
        samples,annotation_sha=load_coco(Path(config["root"]))
        if annotation_sha!=operational["annotation_sha256"]:
            raise ValueError("Annotation changed after inference")
        checkpoint=Checkpoint(output/f"E1_checkpoint_v2_{split}_1120",
                              operational["identity"],[s.image_id for s in samples])
        report.update(summarize(samples,checkpoint.rows,config["budget"]),
                      identity=operational["identity"],run_id=checkpoint.run_id,
                      resumed_images=operational.get("resumed_images",0),
                      stage="complete",passed=True)
    except Exception as exc:
        report["error_type"]=type(exc).__name__
    finally:
        atomic_json(result_path,report)
        print(json.dumps(report,indent=2,allow_nan=False),flush=True)
    return report
