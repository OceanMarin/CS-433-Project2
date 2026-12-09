"""Apply W22's deterministic CUDA configuration before launching a frozen trainer."""

import argparse
import importlib.metadata
import json
import os
from pathlib import Path
import runpy
import sys


CUDA_PACKAGES = ("triton", "kernels", "nvidia-cublas-cu12", "nvidia-cudnn-cu12", "nvidia-nccl-cu12")


def base_probe_source(path, stop_after):
    source = path.read_text(encoding="utf-8")
    anchor = "last_step = step == num_iterations"
    if source.count(anchor) != 1:
        raise ValueError(f"Expected one pretraining loop anchor in {path}")
    return compile(source.replace(anchor, f"last_step = step == {stop_after}"), str(path), "exec")


def configure(mode):
    if mode == "deterministic":
        os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    else:
        os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)

    import torch

    from nanochat import common, flash_attention

    if mode == "deterministic":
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
    environment_keys = ("CUBLAS_WORKSPACE_CONFIG", "CUDA_DEVICE_ORDER", "CUDA_VISIBLE_DEVICES",
                        "PYTHONHASHSEED", "TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR",
                        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
    environment = {key: os.environ.get(key) for key in environment_keys}
    environment.update({key: value for key, value in os.environ.items() if key.startswith("NCCL_")})
    receipt = {
        "mode": mode, "rank": rank, "local_rank": local_rank,
        "world_size": int(os.environ.get("WORLD_SIZE", 1)),
        "node": os.uname().nodename, "gpu": device.name, "gpu_bytes": device.total_memory,
        "capability": [device.major, device.minor], "python": sys.version,
        "torch": torch.__version__, "torch_git": torch.version.git_version, "cuda": torch.version.cuda,
        "packages": {name: importlib.metadata.version(name) for name in CUDA_PACKAGES},
        "compute_dtype": str(common.COMPUTE_DTYPE), "fa3": flash_attention.USE_FA3,
        "deterministic": torch.are_deterministic_algorithms_enabled(),
        "deterministic_warn_only": torch.is_deterministic_algorithms_warn_only_enabled(),
        "math_sdp": sdp.math_sdp_enabled(), "flash_sdp": sdp.flash_sdp_enabled(),
        "efficient_sdp": sdp.mem_efficient_sdp_enabled(), "cudnn_sdp": sdp.cudnn_sdp_enabled(),
        "environment": environment,
    }
    receipt_path = Path(os.environ["W27_RECEIPT_DIR"]) / f"rank-{rank}.json"
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("default", "deterministic"))
    parser.add_argument("source", type=Path)
    parser.add_argument("--base-stop-after", type=int)
    if "--" not in sys.argv[1:]:
        parser.error("separate the trainer arguments with --")
    boundary = sys.argv.index("--")
    options = parser.parse_args(sys.argv[1:boundary])
    source = options.source.resolve()
    if options.base_stop_after is not None:
        if source.name != "base_train.py" or options.base_stop_after < 1:
            parser.error("--base-stop-after requires base_train.py and a positive update count")
    configure(options.mode)
    sys.argv = [str(source), *sys.argv[boundary + 1:]]
    if options.base_stop_after is None:
        runpy.run_path(str(source), run_name="__main__")
    else:
        exec(base_probe_source(source, options.base_stop_after), {"__name__": "__main__", "__file__": str(source)})


if __name__ == "__main__":
    main()
