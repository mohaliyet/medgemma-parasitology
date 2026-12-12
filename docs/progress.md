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

Corrective candidate: explicit 12/30 decoder-layer split, co-locate visual and PLE input paths on GPU 0, retain FP16 and the same checkpoint revision, verify CUDA residency and capture sanitized traceback locations. Retry pending; no GPU-only or inference claim. See [instructions](../experiments/E0_2/README.md). The synthetic rectangle/blank pair qualifies engineering behavior, not parasite recognition. No 26B feasibility result yet.
