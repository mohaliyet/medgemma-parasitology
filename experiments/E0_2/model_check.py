"""Synthetic MedGemma 2 E4B GPU feasibility check; no microscopy data."""
import json
from contextlib import nullcontext
import platform
import re
import traceback
import time
from pathlib import Path

MODEL_ID = "google/medgemma-2-E4B-it"
MODEL_REVISION = "394ee9f08c07a240872abc64a7b63e0bb8cbc13b"
WIDTH, HEIGHT = 800, 600
EXPECTED = [120, 180, 440, 420]  # xyxy, exclusive end
PROMPT = (
    'Locate the red rectangle, if present. Return only a JSON array. '
    'Each item must contain "label": "red rectangle" and "box_2d": '
    '[ymin, xmin, ymax, xmax], using integer coordinates from 0 to 1000 '
    'relative to the full image. Return [] if absent. No explanation.'
)
BUDGET = globals().get("VISUAL_TOKEN_BUDGET", 280)
SUPPORTED_BUDGETS = (280, 1120)
MAX_NEW_TOKENS = 256

def budget_exercised(budget, image_tokens):
    """A high-budget run must actually exceed the qualified low-budget cap."""
    return (budget in SUPPORTED_BUDGETS
            and 0 < image_tokens <= budget
            and (budget != 1120 or image_tokens > 280))

def attention_implementation(budget):
    """Change only the vision backend for the high-budget qualification."""
    if budget not in SUPPORTED_BUDGETS:
        raise ValueError("Unsupported qualification budget")
    if budget == 1120:
        return {"": "eager", "vision_config": "sdpa",
                "text_config": "eager", "audio_config": "eager"}
    return "eager"

def e4b_device_map():
    """Explicit placement for the observed 42-layer E4B checkpoint.

    Keep visual and per-layer embedding paths on the input GPU. Put
    the audio tower (unused for this test) and later decoder layers
    on GPU 1. Neither CPU nor disk offloading is permitted.
    """
    placement = {
        "model.vision_tower": 0,
        "model.embed_vision": 0,
        "model.language_model.embed_tokens": 0,
        "model.language_model.embed_tokens_per_layer": 0,
        "model.language_model.per_layer_model_projection": 0,
        "model.language_model.per_layer_projection_norm": 0,
        "model.language_model.rotary_emb": 0,
        "model.language_model.norm": 1,
        "model.audio_tower": 1,
        "model.embed_audio": 1,
        "lm_head": 0,
    }
    placement.update({
        f"model.language_model.layers.{i}": 0 if i < 12 else 1
        for i in range(42)
    })
    return placement

def normalize_response(text):
    """Accept bare JSON or one complete Markdown JSON fence; never repair JSON."""
    text = text.strip()
    match = re.fullmatch(r"```(?:json)?[ \t]*\r?\n(.*?)\r?\n```", text, flags=re.DOTALL | re.IGNORECASE)
    return (match.group(1).strip(), "markdown_fence") if match else (text, "bare")

def parse_boxes(text):
    """Strict JSON schema and normalized yxyx -> original xyxy."""
    rows = json.loads(text)
    if not isinstance(rows, list):
        raise ValueError("Expected a JSON array")
    result = []
    for row in rows:
        if not isinstance(row, dict) or set(row) != {"label", "box_2d"}:
            raise ValueError("Invalid detection keys")
        if row["label"] != "red rectangle":
            raise ValueError("Unexpected class")
        box = row["box_2d"]
        if not isinstance(box, list) or len(box) != 4:
            raise ValueError("Invalid coordinate list")
        if any(type(v) is not int or not 0 <= v <= 1000 for v in box):
            raise ValueError("Coordinates must be integers in [0, 1000]")
        y1, x1, y2, x2 = box
        if x1 >= x2 or y1 >= y2:
            raise ValueError("Degenerate box")
        result.append([x1 * WIDTH / 1000, y1 * HEIGHT / 1000,
                       x2 * WIDTH / 1000, y2 * HEIGHT / 1000])
    return result

def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter)

def main():
    if BUDGET not in SUPPORTED_BUDGETS:
        raise ValueError("Unsupported qualification budget")
    output = Path("/kaggle/working")
    output.mkdir(parents=True, exist_ok=True)
    report = {"model_id": MODEL_ID, "python": platform.python_version(),
              "dtype": "float16", "visual_token_budget": BUDGET,
              "qualification": "E0.2b" if BUDGET == 1120 else "E0.2a",
              "requested_attention": attention_implementation(BUDGET),
              "sdpa_kernel_policy": "efficient_only" if BUDGET == 1120 else "not_applicable",
              "max_new_tokens": MAX_NEW_TOKENS, "prompt": PROMPT,
              "source_sha256": SOURCE_SHA256 if "SOURCE_SHA256" in globals() else None,
              "passed": False, "cases": [], "stage": "imports"}
    try:
        import torch
        from torch.nn.attention import SDPBackend, sdpa_kernel
        import transformers
        import accelerate
        import huggingface_hub
        from transformers import AutoConfig, AutoProcessor, AutoModelForMultimodalLM
        from PIL import Image, ImageDraw
        from kaggle_secrets import UserSecretsClient

        report.update(pytorch=str(torch.__version__), cuda=torch.version.cuda,
                      transformers=transformers.__version__,
                      accelerate=accelerate.__version__,
                      huggingface_hub=huggingface_hub.__version__)
        report["stage"] = "gpu_check"
        if torch.cuda.device_count() != 2:
            raise RuntimeError("Expected two GPUs")
        if any("T4" not in torch.cuda.get_device_name(i) for i in range(2)):
            raise RuntimeError("Expected T4 GPUs")

        def sync():
            for i in range(2):
                torch.cuda.synchronize(i)

        def memory():
            return [{"gpu": i, "name": torch.cuda.get_device_name(i),
                     "total_gib": round(torch.cuda.get_device_properties(i).total_memory / 2**30, 3),
                     "allocated_gib": round(torch.cuda.memory_allocated(i) / 2**30, 3),
                     "peak_allocated_gib": round(torch.cuda.max_memory_allocated(i) / 2**30, 3),
                     "peak_reserved_gib": round(torch.cuda.max_memory_reserved(i) / 2**30, 3)}
                    for i in range(2)]

        report["stage"] = "authentication"
        token = UserSecretsClient().get_secret("Hugging_Face")
        if not token:
            raise RuntimeError("Missing Hugging_Face secret")
        revision = MODEL_REVISION
        report["model_revision"] = revision
        report["stage"] = "processor_loading"
        processor = AutoProcessor.from_pretrained(
            MODEL_ID, revision=revision, token=token, trust_remote_code=False)
        processor.image_processor.max_soft_tokens = BUDGET
        report["processor_budget"] = processor.image_processor.max_soft_tokens
        if report["processor_budget"] != BUDGET:
            raise RuntimeError("Visual token budget mismatch")
        report["stage"] = "placement_plan"
        config = AutoConfig.from_pretrained(
            MODEL_ID, revision=revision, token=token, trust_remote_code=False)
        if config.text_config.num_hidden_layers != 42:
            raise RuntimeError("Unexpected decoder layer count")
        placement = e4b_device_map()
        report["placement_strategy"] = "explicit_e4b_12_30"
        report["requested_device_map"] = placement
        report["stage"] = "model_loading"
        for i in range(2):
            torch.cuda.reset_peak_memory_stats(i)
        start = time.perf_counter()
        model = AutoModelForMultimodalLM.from_pretrained(
            MODEL_ID, revision=revision, token=token, trust_remote_code=False,
            dtype=torch.float16, device_map=placement,
            attn_implementation=attention_implementation(BUDGET),
        ).eval()
        del token
        sync()
        report["load_seconds"] = round(time.perf_counter() - start, 3)
        report["load_memory"] = memory()
        report["device_map"] = {k: str(v) for k, v in model.hf_device_map.items()}
        report["stage"] = "attention_validation"
        actual_attention = {name: getattr(getattr(model.config, name), "_attn_implementation", None)
                            for name in ("vision_config", "text_config", "audio_config")}
        report["actual_attention"] = actual_attention
        expected_attention = {"vision_config": "sdpa" if BUDGET == 1120 else "eager",
                              "text_config": "eager", "audio_config": "eager"}
        if actual_attention != expected_attention:
            raise RuntimeError("Unexpected attention backend configuration")
        report["stage"] = "placement_validation"
        if any(v not in ("0", "1", "cuda:0", "cuda:1")
               for v in report["device_map"].values()):
            raise RuntimeError("Unexpected offload")
        non_cuda = [name for name, param in model.named_parameters()
                    if param.device.type != "cuda"]
        report["non_cuda_parameters"] = non_cuda
        if non_cuda:
            raise RuntimeError("Unexpected non-CUDA parameters")
        device = model.get_input_embeddings().weight.device
        if device != torch.device("cuda:0"):
            raise RuntimeError("Unexpected input device")
        report["input_device"] = str(device)
        report["stage"] = "inference"
        for case in ("positive", "negative"):
            row = {"case": case, "valid_json": False, "passed": False}
            report["cases"].append(row)
            image = Image.new("RGB", (WIDTH, HEIGHT), "white")
            if case == "positive":
                ImageDraw.Draw(image).rectangle((120, 180, 439, 419), fill="red")
            image.save(output / f"{case}.png")
            messages = [{"role": "user", "content": [
                {"type": "image", "image": image}, {"type": "text", "text": PROMPT}]}]
            inputs = processor.apply_chat_template(
                messages, tokenize=True, return_dict=True, return_tensors="pt",
                add_generation_prompt=True, enable_thinking=False,
            ).to(device, dtype=torch.float16)
            n = inputs["input_ids"].shape[-1]
            row["input_tokens"] = n
            row["actual_visual_tokens"] = int(
                (inputs["input_ids"] == processor.image_token_id).sum().item())
            row["budget_exercised"] = budget_exercised(BUDGET, row["actual_visual_tokens"])
            row["input_shapes"] = {k: list(v.shape) for k, v in inputs.items()
                                   if isinstance(v, torch.Tensor)}
            for i in range(2):
                torch.cuda.reset_peak_memory_stats(i)
            sync()
            start = time.perf_counter()
            kernel_context = (sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)
                              if BUDGET == 1120 else nullcontext())
            with torch.inference_mode(), kernel_context:
                generated = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                                           do_sample=False)
            sync()
            row["inference_seconds"] = round(time.perf_counter() - start, 3)
            row["memory"] = memory()
            new_tokens = generated[0][n:]
            row["generated_tokens"] = int(new_tokens.numel())
            row["truncated"] = row["generated_tokens"] >= MAX_NEW_TOKENS
            raw = processor.decode(new_tokens, skip_special_tokens=False)
            row["raw_response"] = raw
            try:
                response = processor.parse_response(raw, prefix=inputs["input_ids"])["content"]
                row["parsed_response"] = response
                normalized, wrapper = normalize_response(response)
                row["response_wrapper"] = wrapper
                row["normalized_response"] = normalized
                try:
                    json.loads(response)
                    row["raw_content_valid_json"] = True
                except json.JSONDecodeError:
                    row["raw_content_valid_json"] = False
                boxes = parse_boxes(normalized)
                row["valid_json"] = True
                row["boxes_xyxy"] = boxes
                if case == "positive":
                    row["iou"] = iou(boxes[0], EXPECTED) if len(boxes) == 1 else 0.0
                    row["passed"] = len(boxes) == 1 and row["iou"] >= 0.5 and not row["truncated"]
                else:
                    row["passed"] = not boxes and not row["truncated"]
            except (ValueError, TypeError, KeyError, IndexError) as exc:
                row["parse_error_type"] = type(exc).__name__
            row["passed"] = row["passed"] and row["budget_exercised"]
            del inputs, generated, new_tokens
        report["stage"] = "complete"
        report["passed"] = all(c["passed"] for c in report["cases"]) and len(report["cases"]) == 2
    except Exception as exc:
        # Avoid printing exception text that could contain request credentials.
        report["error_type"] = type(exc).__name__
        # Stack locations only: omit exception messages, locals and source lines.
        report["error_frames"] = [
            {"file": Path(frame.filename).name, "line": frame.lineno,
             "function": frame.name}
            for frame in traceback.extract_tb(exc.__traceback__)[-10:]
        ]
        if "torch" in locals() and torch.cuda.is_available():
            try:
                report["failure_memory"] = memory()
            except Exception:
                pass
    finally:
        payload = json.dumps(report, indent=2, allow_nan=False)
        (output / "model_report.json").write_text(payload + "\n", encoding="utf-8")
        print(payload, flush=True)
        print(f"{report['qualification']} " + ("PASS" if report["passed"] else "NOT PASSED"), flush=True)

if __name__ == "__main__":
    main()
