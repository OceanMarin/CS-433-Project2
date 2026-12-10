"""Run an existing trainer, FLOP check, or evaluator with the W47 study GPT."""

import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import sys


CUDA_PACKAGES = ("triton", "kernels", "nvidia-cublas-cu12", "nvidia-cudnn-cu12", "nvidia-nccl-cu12")


def configure_strict(receipt_dir):
    import torch
    from nanochat import common, flash_attention

    torch.use_deterministic_algorithms(True, warn_only=False)
    flash_attention.USE_FA3 = False
    torch.backends.cuda.enable_math_sdp(True)
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)

    rank = int(os.environ.get("RANK", 0))
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    device = torch.cuda.get_device_properties(local_rank)
    sdp = torch.backends.cuda
    env_keys = (
        "CUBLAS_WORKSPACE_CONFIG", "CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES",
        "PYTHONHASHSEED", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR",
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    )
    environment = {k: os.environ.get(k) for k in env_keys}
    environment.update({k: v for k, v in os.environ.items() if k.startswith("NCCL_")})
    receipt = {
        "mode": "deterministic",
        "rank": rank,
        "local_rank": local_rank,
        "world_size": int(os.environ.get("WORLD_SIZE", 1)),
        "node": os.uname().nodename,
        "gpu": device.name,
        "gpu_bytes": device.total_memory,
        "capability": [device.major, device.minor],
        "python": sys.version,
        "torch": torch.__version__,
        "torch_git": torch.version.git_version,
        "cuda": torch.version.cuda,
        "packages": {name: importlib.metadata.version(name) for name in CUDA_PACKAGES},
        "compute_dtype": str(common.COMPUTE_DTYPE),
        "fa3": flash_attention.USE_FA3,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "math_sdp": sdp.math_sdp_enabled(),
        "flash_sdp": sdp.flash_sdp_enabled(),
        "efficient_sdp": sdp.mem_efficient_sdp_enabled(),
        "cudnn_sdp": sdp.cudnn_sdp_enabled(),
        "environment": environment,
    }
    Path(receipt_dir).mkdir(parents=True, exist_ok=True)
    Path(receipt_dir, f"rank-{rank}.json").write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main():
    from model_variant import install

    strict = os.environ.get("W47_STRICT") == "1"
    if strict:
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    else:
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)

    architecture, mode, target, *arguments = sys.argv[1:]
    install(architecture)
    if strict:
        receipt_dir = os.environ.get("W27_RECEIPT_DIR")
        if not receipt_dir:
            raise RuntimeError("W47_STRICT=1 requires W27_RECEIPT_DIR")
        configure_strict(receipt_dir)

    sys.argv[:] = [target, *arguments]
    if mode == "module":
        runpy.run_module(target, run_name="__main__", alter_sys=True)
    elif mode == "path":
        runpy.run_path(target, run_name="__main__")
    else:
        raise ValueError(mode)


if __name__ == "__main__":
    main()
