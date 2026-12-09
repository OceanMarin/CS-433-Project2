"""Run an existing trainer, FLOP check, or evaluator with the study GPT."""

import runpy
import sys

from model_variant import install

architecture, mode, target, *arguments = sys.argv[1:]
install(architecture)
sys.argv[:] = [target, *arguments]
if mode == "module":
    runpy.run_module(target, run_name="__main__", alter_sys=True)
elif mode == "path":
    runpy.run_path(target, run_name="__main__")
else:
    raise ValueError(mode)
