"""Qualify the Kaggle dual-T4 execution environment."""
import json
import platform
from pathlib import Path

def main():
    report = {"python": platform.python_version(), "devices": [], "passed": False}
    try:
        import torch
        report.update(
            pytorch=str(torch.__version__),
            cuda_version=torch.version.cuda,
            cuda_available=torch.cuda.is_available(),
            gpu_count=torch.cuda.device_count(),
        )
        for i in range(report["gpu_count"]):
            props = torch.cuda.get_device_properties(i)
            device = {"index": i, "name": props.name,
                      "vram_gib": round(props.total_memory / 2**30, 2),
                      "compute_capability": [props.major, props.minor],
                      "tests": {}}
            report["devices"].append(device)
            for name, dtype in (("fp32", torch.float32), ("fp16", torch.float16)):
                try:
                    x = torch.ones((128, 128), device=f"cuda:{i}", dtype=dtype)
                    result = x @ x
                    torch.cuda.synchronize(i)
                    device["tests"][name] = bool(torch.all(result == 128).item())
                    del x, result
                except Exception as exc:
                    device["tests"][name] = False
                    device[f"{name}_error"] = str(exc)
        report["passed"] = (
            report["cuda_available"] and report["gpu_count"] == 2
            and all("T4" in d["name"] and all(d["tests"].values())
                    for d in report["devices"])
        )
    except Exception as exc:
        report["error"] = str(exc)
    finally:
        payload = json.dumps(report, indent=2)
        print(payload, flush=True)
        Path("/kaggle/working/gpu_report.json").write_text(payload + "\n", encoding="utf-8")
    if not report["passed"]:
        raise SystemExit("GPU PREFLIGHT FAILED")
    print("GPU PREFLIGHT PASSED")

if __name__ == "__main__":
    main()
