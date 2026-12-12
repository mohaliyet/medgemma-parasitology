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

Status: implementation proposed; GPU execution pending. See [instructions](../experiments/E0_2/README.md). The synthetic rectangle/blank pair qualifies engineering behavior, not parasite recognition. No 26B feasibility result yet.
