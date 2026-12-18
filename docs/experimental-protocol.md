# Experimental protocol (proposed)

## Objective

Measure instruction-only, frozen-weight parasite egg detection in microscopy. Zero-shot refers to the downstream protocol, not proof of absence of target species or images from foundation-model training.

## Models

- Gemma 4 E4B: general-purpose baseline.
- MedGemma 1.5 4B: previous medical generation.
- MedGemma 2 E4B: primary model.
- MedGemma 2 26B A4B: conditional, subject to Kaggle memory and inference feasibility; document quantization and backend as potential confounders.
- Modified NanoDet-Plus: historical supervised reference, no retraining planned. Compare only compatible dataset partitions, class definitions and metric implementations; disclose any differences.

## Milestones

E0 infrastructure, synthetic multimodal inference, final dataset schema qualification and CPU evaluation core; E1 frozen-protocol baseline detection including an operational checkpoint; E2 model comparison; E3 prompt, resolution and tiling ablations; E4 robustness (secondary, without assuming ID/OOD labels); E5 uncertainty (conditional); E6 article and reproducibility package.

## Data and evaluation

Use authorized microscopy datasets only. P1.5v2 and P3.0 are standalone final evaluation datasets; report each separately using identical frozen prompts, inference configurations and metric definitions. Do not assume either is in- or out-of-distribution relative to foundation-model pretraining. Acquisition and species differences may be discussed descriptively. A historical supervised reference is comparable only on compatible partitions and classes. Direct evaluation on both complete final manifests is authorized. No development dataset is required for this baseline. Final images and predictions must not be used for prompt development or configuration selection. Schema-only inspection of final datasets is allowed before protocol freeze. Use memory-efficient vision SDPA at both visual token budgets for matched comparisons, subject to qualification. Freeze final manifests; never provide ground-truth annotations or labeled demonstrations to the model. Freeze the prompt and parser in the E1 implementation before inference; no performance-driven modification in the confirmatory baseline. Target Ascaris, Trichuris, hookworm and S. mansoni; define exact label mapping in the protocol before evaluation. Include negative fields and evaluate non-target species separately where authorized. Record malformed responses and missing images rather than silently excluding them.

Primary metrics: precision, recall and F1 at IoU >= 0.5 with one-to-one class-aware matching (maximize match count, then total IoU; deterministic tie break). Also report per-class metrics, matched IoU, false positives per negative image, invalid-response rate and latency. For unparseable responses, report failure and score as no detections in the primary analysis, with explicit failure counts; infrastructure failures must be resolved or disclosed, not silently omitted. Use AP only with a defensible, prespecified ranking score. Report uncertainty intervals using slide-level or higher-level resampling if grouping metadata permits.

Record exact model revisions, precision, quantization, preprocessing, prompts, decoding settings, software, hardware, raw outputs and evaluation version. Do not publish per-image results, identifiers or data without authorization. No clinical use is implied.

References: [MedGemma model card](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card), [Kaggle CLI](https://github.com/Kaggle/kaggle-cli).

## Annotation compatibility (schema policy qualified)

Both final datasets report category IDs 0 Ascaris lumbricoides, 1 Trichuris trichiura (source spellings T. trichuria and T. trichiura), 2 Hookworm, 3 Schistosoma mansoni. Map these exact source aliases deterministically without rewriting annotations. Initial structural inspection reports one unreferenced image and out-of-bounds boxes in both datasets. Primary geometry and manifest policy, qualified by the E0.3.1 structural report before any final inference (evaluation adapter still to be implemented and tested): authoritative COCO image manifest, 752 P1.5v2 and 1,009 P3.0 images, excluding only the unreferenced JPEG from the manifest (not a known negative). Retain every annotated object; intersect ground-truth boxes with the image rectangle in memory, reject zero-area intersections as integrity failures, and preserve original boxes for a prespecified raw-coordinate sensitivity analysis using identical predictions and matching. Do not modify source annotations. Report both raw and policy-specific integrity gates and original JSON SHA-256. Historical supervised comparisons require matching manifest and geometry/metric policy; do not claim equivalence until verified. Do not inspect final image pixels or model predictions to choose the policy.

E0.3.1 passed for both final datasets under `coco_manifest_visible_box_clip_v1`; strict raw validation remains false. Original JSON fingerprints were recorded in the private report. This qualifies the documented structural exceptions, not annotation correctness, image-content identity, or the yet-to-be-tested evaluation adapter. Pin Kaggle dataset versions and content manifests before final inference.

## E1 zero-shot protocol v1 (frozen before inference)

Primary configuration: MedGemma 2 E4B pinned revision, full original image RGB, FP16 explicit 12/30 decoder placement on dual T4, efficient-only vision SDPA, text/audio eager, 1120 visual token cap, greedy single beam, thinking disabled, 1024 new-token cap, batch size 1. Prespecified secondary matched control: 280 visual token cap; otherwise identical. Exact prompt, class parser and evaluation implementation in evaluation.py, runner in pilot.py, private notebook in prepare_final.py. No score-based selection between budgets. Dataset version manually verified against Kaggle attachment, qualified original annotation SHA-256 enforced, all image byte hashes aggregated into the run identity before inference. Each split and budget has separate checkpoint. The first ten manifest images in ascending COCO image ID are an operational checkpoint, not a development sample. No partial accuracy or raw predictions displayed; same predictions retained on resumption. Infrastructure failures may be repaired without changing scientific configuration; any change to prompt, generation cap, parser or preprocessing requires documented new protocol and is exploratory if informed by final data. Full manifest aggregation only. Invalid/truncated model responses retained as empty predictions with failure counts. Report each dataset and budget separately, visible-box primary and raw-box sensitivity. No mAP without ranking scores. CPU tests must pass before inference. No claims of microscopic efficacy or equivalence to historical supervised results before actual execution.

## E1-smoke50 amendment (after initial response inspection)

Resource-limited exploratory smoke test: 50 images per dataset in ascending COCO image ID, primary 1120-token configuration only. This is a convenience subset, not a representative or confirmatory full benchmark. The decision follows initial qualitative response inspection and practical interactive Kaggle runtime constraints. Keep the original E1 inference settings, parser, evaluator and run identity unchanged; reuse identical checkpoints where available. Report each subset independently, including class counts, invalid/truncated outputs, detection/count metrics and raw geometry sensitivity. No full evaluation or 280-token control launched by the smoke notebook. Future performance-driven changes are exploratory. Preserve the original E1 protocol as historical plan.
