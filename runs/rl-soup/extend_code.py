"""Prepare, run, and submit the 4-replicate soup-then-rl-code extension (r04-r07 at 39M code RL)."""

from pathlib import Path
import os
import sys

import study
from soup import read, write


EXT_SEEDS = {
    4: (53401, 53402),
    5: (53501, 53502),
    6: (53601, 53602),
    7: (53701, 53702),
}
EXT_CODE_TOKENS = 39_000_000


def prepare_ext(root):
    from nanochat.rl import COST_PER_TOKEN

    base_plan = read(root / "plan.json")
    used = {b["seed"] for b in base_plan["branches"]}
    w41b = Path(os.environ["W53_W41B"])
    used.update(b["seed"] for b in read(w41b / "budget.json")["branches"])
    w51 = Path(os.environ["W53_W38"]).parent / "cs433-weight-averaging-6a85a28-w51/plan.json"
    if w51.exists():
        used.update(b["seed"] for b in read(w51)["branches"])
    w52 = Path(os.environ["W53_W38"]).parent / "cs433-weight-averaging-0d48585-w52/plan.json"
    if w52.exists():
        for r in read(w52)["recipes"]:
            used.update(r["parent_seeds"])
            used.update(t["seed"] for t in r["tails"])

    unit_flops = base_plan["unit_flops"]
    planned_rl_flops = round(EXT_CODE_TOKENS * COST_PER_TOKEN * unit_flops)
    branches, controls, rl_runs = [], [], []
    for rep, seeds in EXT_SEEDS.items():
        assert not set(seeds) & used, (rep, seeds, used)
        used.update(seeds)
        for b_idx, seed in enumerate(seeds, 1):
            branches.append({
                "replicate": rep,
                "branch": b_idx,
                "seed": seed,
                "label": f"r0{rep}-b{b_idx}",
                "parent_updates": study.PARENT_UPDATES,
                "parent_horizon": study.PARENT_HORIZON,
                "tail_updates": study.TAIL_UPDATES,
                "tail_horizon": study.TAIL_HORIZON,
                "lineage_flops": study.BASE_FLOPS + (study.PARENT_UPDATES + study.TAIL_UPDATES) * study.RATE,
            })
        controls.append({
            "replicate": rep,
            "arm": "no-rl-control",
            "tag": f"no-rl-control-r0{rep}",
            "seeds": list(seeds),
            "parent_updates": study.PARENT_UPDATES,
            "tail_updates": study.TAIL_UPDATES,
            "flops": study.SHORT_SOUP_FLOPS,
        })
        rl_runs.append({
            "replicate": rep,
            "arm": "soup-then-rl-code",
            "tag": f"soup-then-rl-code-r0{rep}",
            "kind": "soup_then_rl",
            "math": 0,
            "code": EXT_CODE_TOKENS,
            "total_rl_tokens": EXT_CODE_TOKENS,
            "start_flops": study.SHORT_SOUP_FLOPS,
            "planned_rl_flops": planned_rl_flops,
            "planned_total_flops": study.SHORT_SOUP_FLOPS + planned_rl_flops,
        })

    ext_plan = {
        "design": base_plan["design"],
        "base": base_plan["base"],
        "base_flops": base_plan["base_flops"],
        "rate_flops": base_plan["rate_flops"],
        "unit_flops": unit_flops,
        "rl_fingerprints": base_plan["rl_fingerprints"],
        "branches": branches,
        "controls": controls,
        "rl_runs": rl_runs,
    }
    write(root / "extend-plan.json", ext_plan)
    print(f"Wrote extend-plan.json: {len(branches)} SFT branches, {len(controls)} controls, "
          f"{len(rl_runs)} code-RL runs ({EXT_CODE_TOKENS:,} tokens, planned total "
          f"{study.SHORT_SOUP_FLOPS + planned_rl_flops:,} FLOPs).")


if __name__ == "__main__":
    root_arg, action, *args = sys.argv[1:]
    root = Path(root_arg)
    if action == "prepare":
        prepare_ext(root)
    else:
        ext_plan = read(root / "extend-plan.json")
        if action == "sft":
            study.sft_branch(root, ext_plan, int(args[0]))
        elif action == "ctrl":
            study.run_ctrl(root, ext_plan, int(args[0]))
        elif action == "rl":
            study.run_rl(root, ext_plan, int(args[0]))
        elif action == "rl-final-only":
            from collect_all import run_rl_final_only
            run_rl_final_only(root, ext_plan, int(args[0]))
        else:
            raise ValueError(action)
