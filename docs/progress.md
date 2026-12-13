# Progress log

## E0.1: Kaggle GPU preflight

Goal: verify two T4 devices, device-local FP32 and FP16 arithmetic and report retrieval before downloading model weights. No patient data, credentials or model files required.

Status: PASS (researcher-reported execution and retrieved JSON, 2026-12-12; not independently executed by reviewer). Tested implementation commit: `60bde316705eb4ff11a4c24349f559a323f0c851` (branch head at time of reporting; remote source revision not independently attested).

| Check | Result |
|---|---|
| Python | 3.13.16 |
| PyTorch | 2.11.0+cu130 |
| CUDA | 13.0 |
| GPU count | 2 |
| GPU type | Tesla T4, compute capability 7.5 |
| Memory | 14.56 GiB per GPU; 29.12 GiB aggregate |
| FP32 matrix multiplication | PASS on both devices |
| FP16 matrix multiplication | PASS on both devices |
| Report retrieval | PASS |

A dual-GPU arithmetic check does not establish model feasibility. T4 lacks native BF16 acceleration.

## E0.2a: MedGemma 2 E4B synthetic check

Status: first run NOT PASSED (researcher-reported JSON). Authentication, processor loading and checkpoint dispatch succeeded with Transformers 5.15.0 and Accelerate 1.15.0. Automatic placement allocated 2.257 GiB on GPU 0 and 11.960 GiB on GPU 1, with `model.embed_vision`, `model.embed_audio` and parts of the audio tower on disk. The no-offload guard stopped before inference. Source SHA-256: `17d9376f93ad6f96a772da14d5738eb2e2e6f325f800e6c24dd5d66aedb488e9`; model revision `394ee9f08c07a240872abc64a7b63e0bb8cbc13b`.

Corrective candidate: explicit 12/30 decoder-layer split, co-locate visual and PLE input paths on GPU 0, retain FP16 and the same checkpoint revision, verify CUDA residency and capture sanitized traceback locations. Second interactive run (researcher-reported): GPU-only placement and both inference calls passed, zero non-CUDA parameters. Loading 127.297 s; GPU allocated peaks 9.622/5.842 GiB; positive/negative inference 6.476/0.691 s. Source SHA-256 `a14f7876184a23463d4e5ecbbcfe45dc57a9f571575a5ed13fceba662c036f50`. Overall NOT PASSED because positive JSON was enclosed in Markdown fences. Negative returned `[]`. Offline coordinate calculation from positive response [301,136,714,564] gives xyxy [108.8,180.6,451.2,428.4] and IoU approximately 0.9009, not a replacement for the original failed report. Parser correction accepts exactly one complete JSON fence, preserves raw output and separately records raw JSON compliance; third-run results follow below. See [instructions](../experiments/E0_2/README.md). The synthetic rectangle/blank pair qualifies engineering behavior, not parasite recognition. No 26B feasibility result yet.

### E0.2a final qualification: PASS (2026-12-12)

Researcher-reported interactive Kaggle run. The SHA-256 of the tracked model_check.py at commit `3ac1b0cbac2c4799f50d7a69172e86c210a5ed34` was independently recomputed and matches the reported source digest `2391ff5ed48ada86ba5c96c136067f0dc00d180b794bdff3015d528dba0f1e27`. This verifies consistency of the reported digest with the repository source, not independent attestation of GPU execution.

| Check | Result |
|---|---|
| Model revision | `394ee9f08c07a240872abc64a7b63e0bb8cbc13b` |
| Runtime | Python 3.13.16; PyTorch 2.11.0+cu130; CUDA 13.0; Transformers 5.15.0; Accelerate 1.15.0; HF Hub 1.33.0 |
| Configuration | FP16, eager attention, greedy, thinking disabled, 280 visual tokens, 256 generation limit |
| Placement | Explicit 12/30 decoder split; all named parameters on CUDA |
| Model loading time | 301.833 s (includes retrieval/loading work; not a controlled benchmark) |
| Loading allocation, GPU 0/1 | 8.997 / 5.796 GiB |
| Peak allocated memory, GPU 0/1 | 9.622 / 5.842 GiB |
| Peak reserved memory, GPU 0/1 | 9.664 / 5.873 GiB |
| Positive fixture | 44 generated tokens; 6.622 s; IoU 0.9008602199092369 |
| Negative fixture | 2 generated tokens; 0.722 s; zero detections |
| Output validity | 2/2 after normalization; 1/2 bare JSON; no truncation |

Positive normalized yxyx: [301,136,714,564]; original-image xyxy: [108.8,180.6,451.2,428.4]. Expected xyxy: [120,180,440,420]. Positive response used a complete Markdown fence, negative response was bare JSON. No semantic repair performed.

The processor reported 2,520 patch positions (each 768 components) and 348 total input sequence tokens. Both fixtures produced the same shapes. The two positive runs with explicit placement produced identical coordinates; this is limited repeatability evidence, not a determinism guarantee.

Scope: only synthetic two-image engineering qualification at 280 visual tokens. CPU unit-test execution has not been independently confirmed. No microscopy performance, 1,120-token feasibility, or 26B feasibility is established. Next: qualify 1,120 visual tokens using the same fixtures, then proceed to a development-only microscopy pilot.

## E0.2b: high visual token budget qualification

Status: implementation prepared, execution pending. Independent private Kaggle notebook with budget 1,120; E0.2a evidence preserved. Same pinned model revision, prompt, images, FP16 and explicit device map. Pin the observed package versions and log runtime versions. Count actual visual placeholders; require >280 and <=1120 on both fixtures in addition to existing acceptance criteria. Patch tensor dimensions may include padding. See [execution instructions](../experiments/E0_2/README.md#e02b-high-visual-token-budget-1120). No high-budget or microscopy feasibility claim until execution.

### E0.2b execution and targeted retry

Researcher-reported first run stopped at Kaggle secret retrieval (BackendError); subsequent run passed authentication, loading and CUDA residency. Source digest reported: `cc63de524933107ea28cab8dea80a72bff3c6df6b109695e8dd5a5b68e066789`, implementation head `5bddd71447e7d39169fcede3972eb1052c63fb94`. Eager high-budget attempt: 1,064 actual visual tokens, 1,146 total tokens, padded patch tensor [1,10080,768]. Positive generation stopped with OutOfMemoryError in eager_attention_forward/softmax, before any prediction. GPU 0/1 peak allocated 13.861/5.796 GiB; peak reserved 13.988/5.799 GiB; loading allocations unchanged at 8.997/5.796 GiB. No negative fixture reached. Overall NOT PASSED.

Corrective candidate: vision-only SDPA with PyTorch efficient-attention-only kernel policy; verify all three backbone config settings, leave 280-token default eager and preserve the high-budget device map, checkpoint, precision and prompt. No automatic fallback, offload, quantization or resolution change. Retry pending; actual kernel compatibility is unverified. Budget and attention backend will differ between E0.2a and corrected E0.2b, so do not attribute latency or memory changes solely to resolution.

### E0.2b final qualification: PASS (2026-12-12)

Researcher-reported interactive Kaggle execution. Independently recomputed SHA-256 of model_check.py at implementation commit `f08881849c6e57e9ba5e9ba605c4aeb5549eed07` matches report: `0a4f7f0ab9c653ae0022bac20fcf099a39868c9edf6189aa26637c4e522ffe2b`. Model revision and runtime versions unchanged. Actual configured attention: vision SDPA, text/audio eager; efficient-only SDPA policy. All named parameters CUDA-resident; explicit 12/30 layer partition retained.

| Metric | Result |
|---|---|
| Visual budget / actual image tokens | 1,120 / 1,064 (both cases) |
| Total sequence / padded patch tensor | 1,146 / [1,10080,768] |
| Load time | 136.744 s |
| GPU 0/1 load allocation | 8.997 / 5.796 GiB |
| GPU 0/1 peak allocated (max across cases) | 9.442 / 5.960 GiB |
| GPU 0/1 peak reserved | 9.545 / 6.016 GiB |
| Positive fixture | 44 tokens, 8.032 s, IoU 0.9159096256592426 |
| Negative fixture | 2 tokens, 1.924 s, zero detections |
| Format | 2/2 normalized valid; 1/2 bare JSON; no truncation |

Positive normalized yxyx [301,145,724,556], original xyxy [116.0,180.6,444.8,434.4]. Compared with E0.2a, observed IoU increases by 1.505 percentage points. At the same high budget, GPU 0's observed peak is 4.419 GiB (31.88%) below the failed eager run's recorded peak. This is a comparison against an incomplete run, not a full-inference memory savings benchmark. Different budget and attention backend confound E0.2a vs E0.2b; single positive/negative fixture and uncontrolled timings do not establish a resolution effect or microscopy performance. Source digest verification does not independently attest execution. CPU tests not independently executed. E0.2 synthetic qualification complete; next E0.3 development-only microscopy pilot. A matched 280-token SDPA control is required before attributing any differences to resolution alone.

## E0.3.1: final dataset schema inspection

Prepared private CPU-only notebook for read-only structural checks on the two independent final test partitions. No image decoding, inference or prompt tuning. Dataset identifier supplied locally; no private image paths or annotations published. Execution pending. A development-only microscopy dataset remains required for E0.3.2. The experimental protocol now defines independent evaluations rather than ID/OOD assignments relative to pretraining. See [instructions](../experiments/E0_3/README.md).

### Initial schema report: NOT PASSED

Researcher-reported source digest `d8e1fbeec2f0188ef5679584292d3e03e2c8a4ebb3443082e91f34ea92e61542` at candidate `3fb328c4b0f39423ca54d25fed694bf5b0de5bf7`. Both splits accessible; COCO-like JSON, four consistent category IDs, zero missing references, duplicate IDs, orphan IDs or invalid box dimensions. P1.5v2: 753 image files, 752 JSON images/YOLO files, 1,781 boxes; 1 extra image, 167 out-of-bounds. P3.0: 1,009 image files/JSON images/YOLO files, 7,199 boxes; 207 out-of-bounds. Trichuris name differs by spelling. No inference or pixel decoding reported. Added aggregate read-only boundary diagnostics (header dimensions, overlap, YOLO raw/clipped proximity, extra-image label presence). No clipping, exclusion or modification approved. Rerun pending.

### Boundary diagnostic report and proposed evaluation policy

Researcher-reported digest `7b6ec180882617b02000b458a7f1fff0d2f7d1219d3374d982fa5ef362913c09` at implementation `10576bcf655ef9e2a7c487e89cf6cf111eb9c8ef`. All 1,761 referenced image headers match declared dimensions; all referenced YOLO labels readable. All 374 outside boxes overlap the image and have a same-class raw YOLO candidate within 1 px (existence only). Visible area fraction min/median/max P1.5v2 0.974138/0.993536/0.999748; P3.0 0.827111/0.998840/0.999793. Extra JPEG has no YOLO label. Raw gate NOT PASSED, documented exceptions are compatible with proposed visible-box evaluation. Use original COCO manifest, preserve all annotated objects, clip GT in memory for primary metrics and report raw-box sensitivity separately; do not modify source or infer extra image is negative. Added policy-specific gate retaining raw status and original JSON digests; rerun pending. No final image decoding or inference. Historical metric equivalence unverified; separate development dataset still required.

### E0.3.1 policy qualification: PASS

Researcher-reported CPU-only Kaggle execution of candidate `f9febb5c1e6281c7125268a14cc384ee816ffe46`; reported inspector SHA-256 `f5b0026f986dbcc657a70babfb1330be09ae56bcd8bfbf04b8837b45922077b3`. Both split-specific policy checks passed and overall passed=true under coco_manifest_visible_box_clip_v1. The original strict raw gate remains false. Neither final image pixels nor model inference was used.

| Dataset | COCO manifest images | Annotations | Boundary-crossing boxes | Unreferenced image files |
|---|---:|---:|---:|---:|
| P1.5v2 | 752 | 1781 | 167 | 1 |
| P3.0 | 1009 | 7199 | 207 | 0 |

All 1,761 referenced headers match annotation dimensions; all 374 affected boxes have positive image overlap and a same-class raw YOLO candidate within one pixel. The final report records each original annotation JSON's SHA-256; retain these fingerprints in the private run records. No original annotations modified. Primary evaluation uses the COCO manifest and visible-box clipping; raw coordinates are retained for sensitivity analysis. The unreferenced unlabeled JPEG is not a manifest member or known negative. The schema-policy check is qualified on the supplied report; actual clipping in the evaluation adapter, full image-content fingerprinting, dataset version pinning, historical metric compatibility, independent CPU test execution, and microscopy inference remain outstanding. Next: E0.3.2 on a separate authorized development-only partition.

## E0.3.2a: detection and evaluation core

Implemented dependency-free CPU core: draft target-specific prompt, strict JSON/fence parser, exact COCO class mapping, manifest loading and in-memory visible geometry, raw-coordinate sensitivity, maximum-cardinality then maximum-summed-IoU class-aware matching, micro/per-class detection metrics, counting MAE/bias, invalid-response rate and negative-image false positives. Missing results block aggregation. Synthetic tests include adversarial matching and boundary cases. No private data or GPU execution. Next: separate development-only dataset and inference runner with restart-safe checkpoints, version/content fingerprints, runtime provenance and matched SDPA controls. Prompt and configuration not frozen.

## E0.3.2b: checkpointed development pilot

Prepared private GPU notebook generator and single-image inference runner, with pinned E4B revision, explicit dual-T4 placement, FP16, matched efficient-only vision SDPA for both budgets, 1024 provisional generation cap, fixed draft prompt and aggregate detection/count evaluation. Content hashes and run identity bind per-image atomic checkpoints. Separate development data required (1–50 unique images), reject exact final JSON digests and test/calibration path names, but independent split provenance and overlap verification remain required. Same-session resume supported; cross-session restore requires private checkpoint transfer. CPU synthetic tests and GPU execution pending. No final test inference or data modification.

## E1 direct frozen-protocol evaluation candidate

Founder approved full direct zero-shot evaluation rather than separate development data. E1-zero-shot-v1 freezes prompt/parser, model revision, primary 1120 visual cap and matched 280 control, FP16, efficient SDPA, 1024 generation cap, visible-box primary and raw sensitivity. Qualified annotation digest, image-content manifest, runtime and source fingerprints bind checkpoints. First ten images are a cumulative operational stop with no interim accuracy; all retained in final results. Separate private notebooks per dataset/budget. Kaggle version attested manually; no inference yet, CPU regression and GPU qualification pending. Previous development requirement superseded for this baseline. No performance-driven test tuning.

## E1 smoke50 and single-notebook workflow

Researcher reported initial model-loading BackendError, then checkpoint evidence of successful inference with natural-language no-detection response; no aggregate accuracy reported. Requested bounded interactive smoke test (50 images per dataset) and reuse of existing Kaggle notebook ID. Implemented new smoke wrapper/generator; original E1 sources unchanged to preserve checkpoint identity. Exploratory convenience subset, fixed 1120 token configuration; two split-specific aggregate reports plus combined JSON, no full-run cell or 280-token control. Dataset version and exact existing notebook ID manually verified before push. CPU tests and interactive execution pending. No remote Kaggle notebook created by agent.
