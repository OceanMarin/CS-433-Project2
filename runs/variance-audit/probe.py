"""Run the exact committed trainer with optional deterministic SDPA training."""

import importlib.metadata
import os
from pathlib import Path
import runpy
import sys

import torch

mode, source = sys.argv[1:3]
sys.argv = [source, *sys.argv[3:]]
sys.path.insert(0, str(Path(source).resolve().parents[1]))
from nanochat import common, flash_attention

if mode == "deterministic":
    torch.use_deterministic_algorithms(True)
    flash_attention.USE_FA3 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)

print({
    "mode": mode, "python": sys.version, "torch": torch.__version__,
    "cuda": torch.version.cuda, "triton": importlib.metadata.version("triton"),
    "dtype": str(common.COMPUTE_DTYPE), "fa3": flash_attention.USE_FA3,
    "flash_sdp": torch.backends.cuda.flash_sdp_enabled(),
    "efficient_sdp": torch.backends.cuda.mem_efficient_sdp_enabled(),
    "cudnn_sdp": torch.backends.cuda.cudnn_sdp_enabled(),
    "cublas_workspace": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
    "deterministic": torch.are_deterministic_algorithms_enabled(),
}, flush=True)
runpy.run_path(source, run_name="__main__")
