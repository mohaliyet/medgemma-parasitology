"""Shared MedGemma E4B runner; final runs require qualified manifests and frozen protocol."""
import hashlib
import io
import json
import os
import platform
import statistics
import time
from pathlib import Path

from evaluation import evaluate, load_coco, parse_response, strict_json
from model_check import MODEL_ID, MODEL_REVISION, e4b_device_map

ATTENTION = {"": "eager", "vision_config": "sdpa", "text_config": "eager", "audio_config": "eager"}
MAX_NEW_TOKENS = 1024
FINAL_COUNTS = {"p1.5v2_test": (752,1781,167), "p3.0_test": (1009,7199,207)}
FINAL_PROTOCOL = "E1-zero-shot-v2"
PROMPT = "Detect and localize all helminth eggs in this stool microscopy image. Identify each detected egg as Ascaris lumbricoides, Trichuris trichiura, Hookworm, or Schistosoma mansoni. For each detected egg, provide its species name and a tight bounding box using normalized coordinates [ymin, xmin, ymax, xmax] on a scale of 0 to 1000. If no eggs are detected, return an empty list."
MAX_IMAGES = 50

def digest(data):
    return hashlib.sha256(data).hexdigest()

def encode(obj):
    return json.dumps(obj, sort_keys=True, allow_nan=False, separators=(",", ":")).encode("utf-8")

def atomic_json(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix+".tmp")
    with temp.open("wb") as stream:
        stream.write(encode(obj)+b"\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temp, path)
    fd = os.open(path.parent, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def dev_manifest(root, annotation, forbidden_digests):
    samples, annotation_sha = load_coco(root, annotation)
    if annotation_sha in forbidden_digests:
        raise ValueError("Final annotation manifest prohibited")
    if not 1 <= len(samples) <= MAX_IMAGES:
        raise ValueError("Use a separate development dataset of 1 to 50 images")
    hashes = {s.image_id: digest(s.path.read_bytes()) for s in samples}
    if len(set(hashes.values())) != len(samples):
        raise ValueError("Duplicate image content within development manifest")
    # No per-image identifiers or hashes printed; aggregate digest only.
    manifest_sha = digest(encode([[s.image_id, s.width, s.height, hashes[s.image_id]] for s in samples]))
    return samples, annotation_sha, hashes, manifest_sha

def final_manifest(root, split, expected_digest):
    if split not in FINAL_COUNTS or Path(root).name != split:
        raise ValueError("Unqualified final split")
    samples, annotation_sha = load_coco(root, "test.json")
    if annotation_sha != expected_digest:
        raise ValueError("Final annotation fingerprint mismatch")
    n, a, boundary = FINAL_COUNTS[split]
    if (len(samples), sum(len(s.raw) for s in samples)) != (n,a):
        raise ValueError("Final manifest inventory mismatch")
    # Exact clipping can also affect sub-tolerance boxes, so compare using
    # the same tolerance as the qualified schema inspector.
    crossings = sum(g.box[0] < -1e-6 or g.box[1] < -1e-6
                    or g.box[2] > s.width+1e-6 or g.box[3] > s.height+1e-6
                    for s in samples for g in s.raw)
    if crossings != boundary:
        raise ValueError("Final boundary inventory mismatch")
    hashes = {s.image_id:digest(s.path.read_bytes()) for s in samples}
    manifest_sha = digest(encode([[s.image_id,s.width,s.height,hashes[s.image_id]]
                                  for s in samples]))
    return samples, annotation_sha, hashes, manifest_sha

def operational_stop(completed, total, limit):
    """A cumulative cap changes scheduling, never the scientific manifest."""
    if type(limit) is not int or limit < 0:
        raise ValueError("Invalid cumulative stop")
    return completed < total and limit > 0 and completed >= limit

class Checkpoint:
    """Single-writer atomic file per completed image, bound to complete run identity."""
    def __init__(self, root, identity, ids):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)
        self.ids = set(ids)
        self.run_id = digest(encode(identity))
        meta = self.root/"identity.json"
        expected = {"run_id":self.run_id, "identity":identity}
        if meta.exists():
            if strict_json(meta.read_text()) != expected:
                raise ValueError("Checkpoint identity mismatch")
        else:
            if any(self.root.iterdir()):
                raise ValueError("Checkpoint directory has no identity")
            atomic_json(meta, expected)
        self.rows = {}
        for path in sorted(self.root.glob("*.result.json")):
            row = strict_json(path.read_text())
            iid = row["image_id"]
            if (type(iid) is not int or iid not in self.ids or iid in self.rows
                    or path.name != f"{iid}.result.json" or row["run_id"] != self.run_id):
                raise ValueError("Invalid checkpoint row identity")
            self.rows[iid] = row

    def commit(self, iid, result):
        if iid not in self.ids or iid in self.rows:
            raise ValueError("Unexpected or duplicate result")
        row = dict(result, image_id=iid, run_id=self.run_id)
        atomic_json(self.root/f"{iid}.result.json", row)
        self.rows[iid] = row

def response_from_row(row, width, height, budget):
    n, v = row["generated_tokens"], row["visual_tokens"]
    if (type(n) is not int or not 1 <= n <= MAX_NEW_TOKENS
            or type(v) is not int or not 1 <= v <= budget
            or type(row["truncated"]) is not bool
            or row["truncated"] != (n >= MAX_NEW_TOKENS)):
        raise ValueError("Invalid checkpoint token accounting")
    for key in ("generation_seconds", "processing_seconds"):
        if type(row[key]) not in (int,float) or not 0 <= row[key] < float("inf"):
            raise ValueError("Invalid timing")
    if not isinstance(row["raw_response"], str):
        raise ValueError("Missing raw response")
    if row["truncated"] or row["content"] is None:
        return (), False, False
    try:
        pred, wrapper, bare = parse_response(row["content"], width, height)
        return pred, True, bare
    except (ValueError, TypeError):
        return (), False, False

def run(config, *, stop_after=0):
    import fcntl
    import torch
    import transformers
    import accelerate
    import huggingface_hub
    import PIL
    from PIL import Image
    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import AutoConfig, AutoProcessor, AutoModelForMultimodalLM
    from kaggle_secrets import UserSecretsClient

    output = Path("/kaggle/working")
    final = config.get("protocol") == FINAL_PROTOCOL
    split = config.get("split") if final else "development"
    budget = config["budget"]
    if budget not in (280,1120) or (final and split not in FINAL_COUNTS):
        raise ValueError("Unsupported run identity")
    tag = f"v2_{split}_{budget}"
    report_path = output/(f"E1_{tag}_report.json" if final else "pilot_report.json")
    report = {"qualification":"E1" if final else "E0.3.2b", "development_only":not final,
              "split":split, "passed":False, "stage":"preflight", "completed":0}
    lock = None
    try:
        operational_stop(0,1,stop_after)
        if final:
            if config.get("development_only") is not False or type(config.get("dataset_version")) is not int or config["dataset_version"] < 1:
                raise ValueError("Final protocol and dataset version attestation required")
        elif config.get("development_only") is not True:
            raise ValueError("Development attestation required")
        root = Path(config["root"]).resolve()
        if not root.is_relative_to(Path("/kaggle/input").resolve()):
            raise ValueError("Expected Kaggle input directory")
        if final:
            samples, ann_sha, hashes, manifest_sha = final_manifest(root,split,config["expected_annotation_sha256"])
        else:
            forbidden = set(config["forbidden_annotation_sha256"])
            if len(forbidden) != 2 or any(len(s)!=64 or any(c not in "0123456789abcdef" for c in s) for s in forbidden):
                raise ValueError("Both final annotation digests required")
            samples, ann_sha, hashes, manifest_sha = dev_manifest(root,config["annotation"],forbidden)
        # Verify the actual embedded module files, not just supplied digests.
        import evaluation, model_check
        for name, file in (("pilot",__file__),("evaluation",evaluation.__file__),("model_check",model_check.__file__)):
            if digest(Path(file).read_bytes()) != config["source_sha256"][name]:
                raise ValueError("Source fingerprint mismatch")
        report.update(images=len(samples), annotation_sha256=ann_sha, manifest_sha256=manifest_sha,
                      visual_token_budget=budget, source_sha256=config["source_sha256"])
        if torch.cuda.device_count()!=2 or any("T4" not in torch.cuda.get_device_name(i) for i in range(2)):
            raise RuntimeError("Expected two T4 GPUs")
        runtime = dict(python=platform.python_version(), pytorch=str(torch.__version__),
                       cuda=torch.version.cuda, transformers=transformers.__version__,
                       accelerate=accelerate.__version__, huggingface_hub=huggingface_hub.__version__,
                       pillow=PIL.__version__, gpu=[torch.cuda.get_device_name(i) for i in range(2)])
        if (runtime["transformers"],runtime["accelerate"],runtime["huggingface_hub"]) != ("5.15.0","1.15.0","1.33.0"):
            raise RuntimeError("Unexpected pinned package versions")
        identity = dict(model_id=MODEL_ID, model_revision=MODEL_REVISION, prompt=PROMPT,
                        budget=budget, max_new_tokens=MAX_NEW_TOKENS, dtype="float16",
                        attention=ATTENTION, sdpa="efficient_only", greedy=True, thinking=False,
                        preprocessing="Pillow RGB, no EXIF transpose", device_map=e4b_device_map(),
                        annotation_sha256=ann_sha, manifest_sha256=manifest_sha,
                        runtime=runtime, source_sha256=config["source_sha256"])
        if final:
            identity.update(protocol=FINAL_PROTOCOL, split=split, dataset_version_attested=config["dataset_version"],
                            geometry="coco_manifest_visible_box_clip_v1", iou_threshold=0.5)
        report["identity"] = identity
        checkpoint_dir = output/(f"E1_checkpoint_{tag}" if final else f"development_checkpoint_{budget}")
        lock = (output/f".{tag}.lock").open("a")
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        checkpoint = Checkpoint(checkpoint_dir, identity, [s.image_id for s in samples])
        for sample in samples:
            if sample.image_id in checkpoint.rows:
                response_from_row(checkpoint.rows[sample.image_id],sample.width,sample.height,budget)
        report["resumed_images"] = len(checkpoint.rows)
        report["completed"] = len(checkpoint.rows)
        report["run_id"] = checkpoint.run_id
        atomic_json(report_path,report)

        def sync():
            for i in range(2):
                torch.cuda.synchronize(i)

        def memory():
            return [{"gpu":i,"peak_allocated_gib":round(torch.cuda.max_memory_allocated(i)/2**30,3),
                     "peak_reserved_gib":round(torch.cuda.max_memory_reserved(i)/2**30,3)} for i in range(2)]

        if len(checkpoint.rows) < len(samples) and not operational_stop(len(checkpoint.rows),len(samples),stop_after):
            report["stage"]="model_loading"
            token = UserSecretsClient().get_secret("Hugging_Face")
            if not token:
                raise RuntimeError("Missing Hugging_Face secret")
            start = time.perf_counter()
            processor = AutoProcessor.from_pretrained(MODEL_ID,revision=MODEL_REVISION,token=token,trust_remote_code=False)
            processor.image_processor.max_soft_tokens = budget
            if processor.image_processor.max_soft_tokens != budget:
                raise RuntimeError("Visual token budget mismatch")
            model_config = AutoConfig.from_pretrained(MODEL_ID,revision=MODEL_REVISION,token=token,trust_remote_code=False)
            if model_config.text_config.num_hidden_layers != 42:
                raise RuntimeError("Unexpected checkpoint architecture")
            model = AutoModelForMultimodalLM.from_pretrained(
                MODEL_ID,revision=MODEL_REVISION,token=token,trust_remote_code=False,
                dtype=torch.float16,device_map=e4b_device_map(),attn_implementation=ATTENTION).eval()
            del token
            expected = {"vision_config":"sdpa","text_config":"eager","audio_config":"eager"}
            actual = {k:getattr(getattr(model.config,k),"_attn_implementation",None) for k in expected}
            if actual != expected or any(str(v) not in ("0","1","cuda:0","cuda:1") for v in model.hf_device_map.values()):
                raise RuntimeError("Attention or placement mismatch")
            if any(p.device.type!="cuda" for p in model.parameters()):
                raise RuntimeError("Non-CUDA parameters")
            device = model.get_input_embeddings().weight.device
            if device != torch.device("cuda:0"):
                raise RuntimeError("Unexpected input device")
            sync()
            report["load_seconds_current_session"]=round(time.perf_counter()-start,3)
            report["actual_attention"]=actual
            report["stage"]="inference"

            # Only image pixels and the fixed prompt enter the inference function.
            def infer(image):
                start=time.perf_counter()
                messages=[{"role":"user","content":[{"type":"image","image":image},
                                                     {"type":"text","text":PROMPT}]}]
                inputs=processor.apply_chat_template(messages,tokenize=True,return_dict=True,
                    return_tensors="pt",add_generation_prompt=True,enable_thinking=False).to(device,dtype=torch.float16)
                n=inputs["input_ids"].shape[-1]
                v=int((inputs["input_ids"]==processor.image_token_id).sum().item())
                if not 1<=v<=budget:
                    raise RuntimeError("Unexpected visual token count")
                sync()
                processing=time.perf_counter()-start
                for i in range(2):
                    torch.cuda.reset_peak_memory_stats(i)
                start=time.perf_counter()
                with torch.inference_mode(),sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
                    generated=model.generate(**inputs,max_new_tokens=MAX_NEW_TOKENS,do_sample=False,num_beams=1)
                sync()
                elapsed=time.perf_counter()-start
                new=generated[0][n:]
                count=int(new.numel())
                raw=processor.decode(new,skip_special_tokens=False)
                content=None
                try:
                    candidate=processor.parse_response(raw,prefix=inputs["input_ids"])["content"]
                    if isinstance(candidate,str):
                        content=candidate
                except (ValueError,TypeError,KeyError,IndexError):
                    pass
                return dict(raw_response=raw,content=content,generated_tokens=count,visual_tokens=v,
                            input_tokens=n,truncated=count>=MAX_NEW_TOKENS,
                            generation_seconds=round(elapsed,6),processing_seconds=round(processing,6),
                            memory=memory())

            for sample in samples:
                if sample.image_id in checkpoint.rows:
                    continue
                data=sample.path.read_bytes()
                if digest(data)!=hashes[sample.image_id]:
                    raise ValueError("Image content changed after manifest")
                with Image.open(io.BytesIO(data)) as source:
                    if source.size!=(sample.width,sample.height):
                        raise ValueError("Image dimension mismatch")
                    image=source.convert("RGB")
                result=infer(image)
                response_from_row(result,sample.width,sample.height,budget)
                checkpoint.commit(sample.image_id,result)
                report["completed"]=len(checkpoint.rows)
                print(f"Completed {report['completed']}/{min(stop_after or len(samples),len(samples))}",flush=True)
                atomic_json(report_path,report)
                if operational_stop(len(checkpoint.rows),len(samples),stop_after):
                    break

        if operational_stop(len(checkpoint.rows),len(samples),stop_after):
            report["stage"]="operational_stop"
            report["operational_passed"]=True
            # Do not expose predictions or accuracy before completing the manifest.
            return report
        report["stage"]="evaluation"
        responses={}
        bare_count=0
        for sample in samples:
            pred,valid,bare=response_from_row(checkpoint.rows[sample.image_id],sample.width,sample.height,budget)
            responses[sample.image_id]=(pred,valid)
            bare_count+=int(bare)
        rows=list(checkpoint.rows.values())
        times=[r["generation_seconds"] for r in rows]
        report.update(primary=evaluate(samples,responses),
                      raw_geometry=evaluate(samples,responses,raw_geometry=True),
                      bare_valid_responses=bare_count,
                      truncated_responses=sum(r["truncated"] for r in rows),
                      actual_visual_tokens={"min":min(r["visual_tokens"] for r in rows),
                                            "max":max(r["visual_tokens"] for r in rows)},
                      generation_seconds={"total":sum(times),"median":statistics.median(times)},
                      peak_memory_gib={str(i):max(r["memory"][i]["peak_allocated_gib"] for r in rows) for i in range(2)})
        # Engineering completion is not a scientific accuracy threshold.
        report["stage"]="complete"
        report["passed"]=True
        report["operational_passed"]=True
    except Exception as exc:
        report["error_type"]=type(exc).__name__
    finally:
        # Only aggregate report, not per-image outputs, is printed.
        atomic_json(report_path,report)
        print(json.dumps(report,indent=2,allow_nan=False),flush=True)
        if lock is not None:
            lock.close()
    return report
