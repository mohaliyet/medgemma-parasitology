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

E0 infrastructure and synthetic multimodal inference qualification; E1 baseline detection; E2 model comparison; E3 prompt, resolution and tiling ablations; E4 robustness; E5 uncertainty (conditional); E6 article and reproducibility package.

## Data and evaluation

Use authorized microscopy datasets only. Freeze development and test manifests separately; never provide ground-truth annotations or labeled demonstrations to the model. Develop prompts and parsing on the development split, then freeze them before final evaluation. Target Ascaris, Trichuris, hookworm and S. mansoni; define exact label mapping in the protocol before evaluation. Include negative fields and evaluate non-target species separately where authorized. Record malformed responses and missing images rather than silently excluding them.

Primary metrics: precision, recall and F1 at IoU >= 0.5 with one-to-one class-aware matching (maximize match count, then total IoU; deterministic tie break). Also report per-class metrics, matched IoU, false positives per negative image, invalid-response rate and latency. For unparseable responses, report failure and score as no detections in the primary analysis, with explicit failure counts; infrastructure failures must be resolved or disclosed, not silently omitted. Use AP only with a defensible, prespecified ranking score. Report uncertainty intervals using slide-level or higher-level resampling if grouping metadata permits.

Record exact model revisions, precision, quantization, preprocessing, prompts, decoding settings, software, hardware, raw outputs and evaluation version. Do not publish per-image results, identifiers or data without authorization. No clinical use is implied.

References: [MedGemma model card](https://developers.google.com/health-ai-developer-foundations/medgemma/model-card), [Kaggle CLI](https://github.com/Kaggle/kaggle-cli).
