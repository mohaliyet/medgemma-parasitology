# E0.1: Kaggle GPU preflight

Prerequisites: Python 3.10+, authenticated current Kaggle CLI, GPU quota and account access. No local GPU or PyTorch installation needed.

From repository root:

```bash
kaggle --version
kaggle kernels list --mine
read -rp "Kaggle username: " KAGGLE_USER
python3 experiments/E0/prepare.py "$KAGGLE_USER"
kaggle kernels push -p .kaggle/e0 --accelerator NvidiaTeslaT4
kaggle kernels status "$KAGGLE_USER/medgemma-gpu-check"
```

After Kaggle reports completion:

```bash
kaggle kernels output "$KAGGLE_USER/medgemma-gpu-check" -p .kaggle/e0-output
cat .kaggle/e0-output/gpu_report.json
```

If the run fails, use `kaggle kernels logs "$KAGGLE_USER/medgemma-gpu-check"`.

Pass requires two NVIDIA T4 GPUs and successful FP32 and FP16 matrix multiplication on each; the JSON report must say `passed: true`. The private kernel disables internet and mounts no datasets. No secrets are needed. Generated files and retrieved reports are ignored by Git. A local CPU-only check is not a substitute for the remote run.

The official [Kaggle kernels CLI reference](https://github.com/Kaggle/kaggle-cli/blob/main/docs/kernels.md) documents NvidiaTeslaT4 as dual T4.
