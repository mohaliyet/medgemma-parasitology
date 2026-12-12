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

E0 infrastructure, synthetic multimodal inference and development-only microscopy pipeline qualification; E1 baseline detection; E2 model comparison; E3 prompt, resolution and tiling ablations; E4 robustness (secondary, without assuming ID/OOD labels); E5 uncertainty (conditional); E6 article and reproducibility package.

## Data and evaluation

Use authorized microscopy datasets only. P1.5v2 and P3.0 are standalone final evaluation datasets; report each separately using identical frozen prompts, inference configurations and metric definitions. Do not assume either is in- or out-of-distribution relative to foundation-model pretraining. Acquisition and species differences may be discussed descriptively. A historical supervised reference is comparable only on compatible partitions and classes. Use the separate development-only data for E0.3; final test images must not be used for prompt development or selection. Schema-only inspection of final datasets is allowed before protocol freeze. Use memory-efficient vision SDPA at both visual token budgets for matched comparisons, subject to qualification. Freeze development and test manifests separately; never provide ground-truth annotations or labeled demonstrations to the model. Develop prompts and parsing on the development split, then freeze them before final evaluation. Target Ascaris, Trichuris, hookworm and S. mansoni; define exact label mapping in the protocol before evaluation. Include negative fields and evaluate non-target species separately where authorized. Record malformed responses and missing images rather than silently excluding them.

Primary metrics: precision, recall and F1 at IoU >= 0.5 with one-to-one class-aware matching (maximize match count, then total IoU; deterministic tie break). Also report per-class metrics, matched IoU, false positives per negative image, invalid-response rate and latency. For unparseable responses, report failure and score as no detections in the primary analysis, with explicit failure counts; infrastructure failures must be resolved or disclosed, not silently omitted. Use AP only with a defensible, prespecified ranking score. Report uncertainty intervals using slide-level or higher-level resampling if grouping metadata permits.

Record exact model revisions, precision, quantization, preprocessing, prompts, decoding settings, software, hardware, raw outputs and evaluation version. Do not publish per-image results, identifiers or data without authorization. No clinical use is implied.

References: [MedGemma model card](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card), [Kaggle CLI](https://github.com/Kaggle/kaggle-cli).

## Annotation compatibility (schema policy qualified)

Both final datasets report category IDs 0 Ascaris lumbricoides, 1 Trichuris trichiura (source spellings T. trichuria and T. trichiura), 2 Hookworm, 3 Schistosoma mansoni. Map these exact source aliases deterministically without rewriting annotations. Initial structural inspection reports one unreferenced image and out-of-bounds boxes in both datasets. Primary geometry and manifest policy, qualified by the E0.3.1 structural report before any final inference (evaluation adapter still to be implemented and tested): authoritative COCO image manifest, 752 P1.5v2 and 1,009 P3.0 images, excluding only the unreferenced JPEG from the manifest (not a known negative). Retain every annotated object; intersect ground-truth boxes with the image rectangle in memory, reject zero-area intersections as integrity failures, and preserve original boxes for a prespecified raw-coordinate sensitivity analysis using identical predictions and matching. Do not modify source annotations. Report both raw and policy-specific integrity gates and original JSON SHA-256. Historical supervised comparisons require matching manifest and geometry/metric policy; do not claim equivalence until verified. Do not inspect final image pixels or model predictions to choose the policy.

E0.3.1 passed for both final datasets under `coco_manifest_visible_box_clip_v1`; strict raw validation remains false. Original JSON fingerprints were recorded in the private report. This qualifies the documented structural exceptions, not annotation correctness, image-content identity, or the yet-to-be-tested evaluation adapter. Pin Kaggle dataset versions and content manifests before final inference.
