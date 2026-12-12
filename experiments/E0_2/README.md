# E0.2: MedGemma 2 E4B synthetic inference

Goal: verify gated model access, FP16 loading across dual T4s, image-conditioned generation, structured parsing and memory/latency logging. No research dataset. A red rectangle and a blank image are engineering fixtures, not scientific performance evidence.

## First-time authorization

1. Sign in to [the model page](https://huggingface.co/google/medgemma-2-E4B-it) and accept the model's access terms.
2. Reuse an existing read-only or fine-grained gated-model read token, or create one at [Hugging Face tokens](https://huggingface.co/settings/tokens) if needed. Do not paste it into code, terminal commands, GitHub or chat.
3. From repository root:

```bash
python3 -m unittest discover -s experiments/E0_2 -p 'test_*.py'
read -rp "Kaggle username: " KAGGLE_USER
python3 experiments/E0_2/prepare.py "$KAGGLE_USER"
kaggle kernels push -p .kaggle/e0-2 --no-run --accelerator NvidiaTeslaT4
```

4. Open https://www.kaggle.com/code/YOUR_USERNAME/medgemma-e4b-check in the editor. Add-ons > Secrets: attach the existing `Hugging_Face` secret (or create it with the existing token value if the token name exists only on Hugging Face). The Kaggle secret label is case-sensitive. Verify private visibility, internet enabled and GPU T4 x2. Use Run All in the interactive editor to avoid the committed GPU queue, or Save Version > Save & Run All for a committed execution. For an interactive run, retrieve the report from /kaggle/working or download it through the notebook output interface; CLI output retrieval refers to committed execution. Do not re-push via CLI after attaching secrets without rechecking attachment.

```bash
kaggle kernels status "$KAGGLE_USER/medgemma-e4b-check"
kaggle kernels output "$KAGGLE_USER/medgemma-e4b-check" -p .kaggle/e0-2-output -o
cat .kaggle/e0-2-output/model_report.json
```

If dependency installation fails before a report is written, inspect the notebook log. A completed kernel alone does not establish PASS: inspect the report's stage and passed flag. Failure diagnostics omit exception messages and include stack locations only to avoid credential exposure. Share the report, never tokens.

## Configuration and interpretation

Transformers 5.15.0, FP16, eager attention, explicit placement: input embeddings, per-layer embeddings, vision modules and decoder layers 0–11 on GPU 0; layers 12–41, final norm and audio modules on GPU 1. LM head stays on GPU 0. Pin the previously downloaded model revision `394ee9f08c07a240872abc64a7b63e0bb8cbc13b`. No CPU/disk offload permitted; check all named parameters are CUDA-resident. The explicit map and fence-aware parser passed both synthetic fixtures in the researcher-reported third interactive run; see [progress log](../../docs/progress.md) for evidence. 280 visual token budget for initial qualification (1,120 will be checked separately before full detection). Greedy decoding with thinking disabled; 256 generated token limit. Package versions recorded; full dependency lock remains future work. HF cache stays outside the Kaggle output directory. Measure allocated and reserved peaks per GPU, not entire device usage.

Positive fixture: one rectangle, IoU >= 0.5 with expected original-image box. Negative fixture: empty JSON array. Both must parse and avoid truncation. Accept bare JSON or a single complete Markdown JSON fence; retain the original response, wrapper type and strict raw JSON compliance separately. No extraction from prose, syntax repair or coordinate repair is permitted. A failure may be a model capability or format failure rather than a hardware failure; inspect individual stages. No automatic semantic repair or retry. The 26B quantized model is a separate conditional qualification.

Reference: [official model card and Transformers example](https://huggingface.co/google/medgemma-2-E4B-it), [Kaggle CLI secrets](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md).

## E0.2b: high visual token budget (1,120)

Preserve E0.2a's qualified result and use a separate private notebook. From the repository root:

```bash
python3 -m unittest discover -s experiments/E0_2 -p 'test_*.py'
read -rp "Kaggle username: " KAGGLE_USER
python3 experiments/E0_2/prepare.py "$KAGGLE_USER" --budget 1120
kaggle kernels push -p .kaggle/e0-2b --no-run --accelerator NvidiaTeslaT4
```

Open https://www.kaggle.com/code/YOUR_USERNAME/medgemma-e4b-high-resolution. Enable the existing Hugging_Face secret, internet and dual T4; keep private. Run All interactively. Share model_report.json from /kaggle/working (or printed report); the low-budget notebook is not overwritten. The generator now pins the observed Transformers, Accelerate and HF Hub versions; the Kaggle base image remains externally managed and runtime versions are logged.

The checkpoint, images, prompt, FP16, device map and decoding limit are unchanged. The original eager attention attempt failed; the qualified high-budget configuration uses vision SDPA as described below. Set max_soft_tokens=1120 and count the actual image placeholder tokens in input_ids. The cap is not necessarily the realized token count. Each fixture must exercise >280 and <=1120 image tokens and satisfy the original detection and parsing criteria. Both must complete without offload or truncation. Record patch tensor shapes, actual token counts, IoU, memory and inference latency. Comparison to E0.2a is descriptive (separate sessions, single run per fixture); not a controlled speed benchmark or microscopy result. Do not automatically lower the budget if the run fails.

### E0.2b retry after eager vision attention OOM

The first high-budget inference attempt reached 1,064 actual image tokens and a padded patch length of 10,080, then failed in eager attention softmax. Preserve the same fixture, budget, model revision, FP16, placement and decoding. For 1,120 only, request vision SDPA and keep text/audio eager. Verify loaded sub-config attention settings and use PyTorch `sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION)` during generation to prevent a silent fallback to memory-intensive SDPA math. The researcher-reported final run passed both fixtures with this kernel policy and loaded configuration; failure is reported rather than automatically changing resolution, attention or placement. The 280-token run remains eager. Any high-budget versus previous low-budget comparison now changes two factors (budget and vision attention); a matched SDPA low-budget control would be needed for causal cost attribution. Start a fresh interactive session before retrying to release the old model and allocations.

References: [Transformers 5.15.0 attention backends](https://huggingface.co/docs/transformers/v5.15.0/attention_interface), [PyTorch SDPA](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.scaled_dot_product_attention.html).

**Final status:** E0.2b PASS on the reported dual-T4 run. Actual image tokens 1,064; positive IoU 0.9159096256592426; negative empty; GPU 0/1 peak allocated 9.442/5.960 GiB. See the [progress log](../../docs/progress.md) for provenance, comparison limitations and experimental scope.
