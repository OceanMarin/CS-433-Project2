"""Restore full SFT optimizer state and advance the shared parent schedule."""

import os
from pathlib import Path
import sys

import trainer


class ForkSource:
    def __init__(self, path, offset):
        self.path = path
        self.offset = offset

    def __str__(self):
        return str(self.path)

    def read_text(self, **kwargs):
        source = self.path.read_text(**kwargs)
        start = source.index("if args.load_optimizer:")
        end = source.index("# GradScaler", start)
        source = source[:start] + (
            "assert args.load_optimizer == 1 and args.source == 'sft'\n"
            f"assert args.model_step == {self.offset} and meta['step'] == {self.offset}\n"
            "assert meta['user_config']['num_iterations'] == args.num_iterations\n"
            "optimizer_data = load_optimizer_state(args.source, device, rank=ddp_rank, "
            "model_tag=args.model_tag, step=args.model_step)\n"
            "assert optimizer_data is not None and optimizer_data['state']\n"
            "optimizer.load_state_dict(optimizer_data)\n"
            "del optimizer_data\n"
            "assert all('initial_lr' in group for group in optimizer.param_groups)\n"
            f"print0('Fork resumed optimizer state at optimizer update {self.offset}')\n\n"
        ) + source[end:]
        edits = {
            'for group in optimizer.param_groups:\n    group["lr"] = group["lr"] * args.init_lr_frac\n'
            '    group["initial_lr"] = group["lr"]': "",
            "it = 0  # iteration counter": f'it = {self.offset} * grad_accum_steps if split == "train" else 0',
            "muon_momentum = get_muon_momentum(step)": f"muon_momentum = get_muon_momentum(step + {self.offset})",
            "lrm = get_lr_multiplier(progress)": (
                "lrm = get_lr_multiplier(progress)\n"
                "    if step == 0:\n"
                f"        assert abs(progress - ({self.offset} + 1 + 1 / grad_accum_steps) / args.num_iterations) < 1e-10\n"
                "        print0(f'Fork first update schedule: progress={progress:.12f} lrm={lrm:.12f}')"
            ),
        }
        for anchor, replacement in edits.items():
            if source.count(anchor) != 1:
                raise ValueError(f"Expected one frozen trainer anchor {anchor!r}")
            source = source.replace(anchor, replacement)
        return source


if __name__ == "__main__":
    offset = int(os.environ["TRUNK_OFFSET"])
    original = trainer.adapted_source
    if "--preflight" in sys.argv:
        original(ForkSource(Path("scripts/chat_sft.py"), offset))
    else:
        trainer.adapted_source = lambda path: original(ForkSource(path, offset))
        trainer.main()
