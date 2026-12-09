"""Verify W25b starts and measured RL ledgers."""

from pathlib import Path
import json
import sys

from combo_reference import read
from nanochat.datapipe import exclude_signature, fingerprints, read_manifest
from nanochat.rl import PROBLEM_SOURCES, SOURCES, excluded_problems
from scripts.plan_budget import build_model
from verify import CAP, SCOUT

ARMS = {"large-code": ("short", 0, 20_000_000, 50),
        "large-mixed": ("short", 10_000_000, 10_000_000, 50),
        "control": ("full", 0, 5_000_000, 25)}
LABELS = ("25pct", "50pct", "75pct", "final")
PARENT_MIX = "gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1"
TAIL_MIX = "gsm8k:16,mbpp:8,tinygsm:0.125"
PLANNED_COST = 1_538_383_914


def planned_cost(math, code):
    # A planning allowance for measured cost variation and the last update of each domain.
    overshoot = 256 * 1024 * (int(math > 0) + int(code > 0))
    return 1_600_000_000 * (math + code + overshoot)


def preflight(root, archived):
    base = read(root / "nanochat/base_checkpoints/d14/meta_004737.json")
    ledger = base["compute_ledger"]
    model = build_model({"depth": 14})
    assert vars(model.config) == base["model_config"]
    unit_cost = model.estimate_flops()
    assert unit_cost == 1_139_543_640
    update = unit_cost * 98_304
    pre, = ledger["stages"]
    pre_flops = int(ledger["train_flops"])
    assert pre["stage"] == "base_train" and pre["step"] == 4737
    assert pre["tokens"] == 4737 * 524_288
    assert pre_flops == pre["flops"] == pre["tokens"] * unit_cost
    sft_sources = fingerprints(("gsm8k", "mbpp", "tinygsm", "metamathqa"), "sft")
    tail_sources = {k: v for k, v in sft_sources.items() if k != "metamathqa"}
    reference = read(archived / "nanochat/chatsft_checkpoints/t-s1/meta_000025.json")
    assert reference["compute_ledger"]["stages"][0] == pre
    assert reference["compute_ledger"]["stages"][1]["data"] == {"sft": sft_sources}
    assert reference["compute_ledger"]["stages"][2]["data"] == {"sft": tail_sources}
    rl_sources = fingerprints(("gsm8k", "tinygsm", "mbpp"), "rl")
    for source in rl_sources:
        item = read_manifest(source, "rl")
        assert item["spec"] == PROBLEM_SOURCES[source]
        assert item["decontamination"]["exclude"] == exclude_signature(excluded_problems(source))
    reserve = max(planned_cost(math, code) for group, math, code, _ in ARMS.values()
                  if group == "short")
    # Reserve another 9e14 before taking the largest whole parent update that fits.
    short_cap = (CAP - pre_flops - reserve - 900_000_000_000_000) // update - 25
    caps = {"short": short_cap, "full": 1416}
    assert 0 < short_cap < caps["full"]
    plans = {}
    for arm, (group, math, code, interval) in ARMS.items():
        start = pre_flops + (caps[group] + 25) * update
        upper = start + planned_cost(math, code)
        assert upper <= CAP
        plans[arm] = dict(group=group, math=math, code=code, interval=interval,
                          start_flops=start, projected_flops=start+(math+code)*PLANNED_COST,
                          envelope_flops=upper)
    print(json.dumps(dict(caps=caps, plans=plans, update_flops=update,
                          base=base["model_config"], base_stage=pre,
                          sft_sources=sft_sources, tail_sources=tail_sources,
                          rl_sources=rl_sources), indent=2))


def verify_start(root, group, seed, plan):
    checkpoints = root / "nanochat/chatsft_checkpoints"
    parent_tag, tail_tag = f"{group}-parent-s{seed}", f"{group}-tail-s{seed}"
    cap = plan["caps"][group]
    parent = read(checkpoints / parent_tag / f"meta_{cap:06d}.json")
    tail = read(checkpoints / tail_tag / "meta_000025.json")
    assert parent["model_config"] == tail["model_config"] == plan["base"]
    before = parent["compute_ledger"]
    ledger = tail["compute_ledger"]
    pre_stage, parent_stage, tail_stage = ledger["stages"]
    assert pre_stage == plan["base_stage"] and before["stages"] == ledger["stages"][:2]
    assert parent_stage["parent"] == "base:d14:4737"
    assert tail_stage["parent"] == f"sft:{parent_tag}:{cap}"
    for stage, step, mixture, sources in (
            (parent_stage, cap, PARENT_MIX, plan["sft_sources"]),
            (tail_stage, 25, TAIL_MIX, plan["tail_sources"])):
        assert stage["stage"] == "sft" and stage["step"] == step and stage["mixture"] == mixture
        assert stage["data"] == {"sft": sources}
        assert stage["tokens"] == step * 98_304 and stage["flops"] == step * plan["update_flops"]
    for meta, horizon, frac in ((parent, 2220, 0.8), (tail, 150, 0.4)):
        cfg = meta["user_config"]
        assert cfg["num_iterations"] == horizon and cfg["init_lr_frac"] == frac
        assert cfg["max_seq_len"] == 192 and cfg["batch_size"] == 512 and cfg["load_optimizer"] == 0
    assert before["train_flops"] == pre_stage["flops"] + parent_stage["flops"]
    assert ledger["train_flops"] == before["train_flops"] + tail_stage["flops"] <= CAP
    assert all(ledger["train_flops"] == p["start_flops"] for p in plan["plans"].values()
               if p["group"] == group)
    return tail


def verify_run(root, arm, seed, plan, start):
    spec = plan["plans"][arm]
    tag = f"{arm}-s{seed}"
    before = start["compute_ledger"]
    sources = {source for domain in ("math", "code") if spec[domain] for source in SOURCES[domain]}
    rows = {}
    for path in sorted((root / f"nanochat/chatrl_checkpoints/{tag}").glob("meta_*.json")):
        step = int(path.stem.split("_")[1])
        meta = read(path)
        ledger = meta["compute_ledger"]
        train = ledger["stages"][-1]
        assert meta["model_config"] == start["model_config"]
        assert ledger["stages"][:-1] == before["stages"]
        assert train["stage"] == "rl" and train["step"] == step and train["model_tag"] == tag
        assert train["parent"] == f"sft:{spec['group']}-tail-s{seed}:25"
        assert train["data"] == {"rl": {key: plan["rl_sources"][key] for key in sources}}
        assert all(bool(train[f"{d}_tokens"]) == bool(spec[d]) or train[f"{d}_tokens"] == 0
                   for d in ("math", "code"))
        assert train["flops"] >= train["rollout_flops"] > 0
        assert ledger["train_flops"] == before["train_flops"] + train["flops"]
        assert path.with_name(f"model_{step:06d}.pt").stat().st_size > 0
        rows[step] = ledger
    return rows


def selection(rows, spec):
    final = max(rows)
    end = rows[final]["stages"][-1]
    assert all(end[f"{domain}_tokens"] >= spec[domain] for domain in ("math", "code"))
    total = spec["math"] + spec["code"]
    available = set(rows) - {final}
    choices = []
    for fraction in (0.25, 0.50, 0.75):
        assert available, "Expected at least three periodic RL saves"
        def offset(step):
            stage = rows[step]["stages"][-1]
            return abs(stage["math_tokens"] + stage["code_tokens"] - fraction * total), step
        step = min(available, key=offset)
        available.remove(step)
        choices.append(step)
    assert choices == sorted(choices)
    return {label: step for label, step in zip(LABELS, [*choices, final])
            if rows[step]["train_flops"] <= CAP}


if __name__ == "__main__":
    action, raw_root, *args = sys.argv[1:]
    root = Path(raw_root)
    if action == "preflight":
        preflight(root, Path(args[0]))
        raise SystemExit
    plan = read(root / "preflight.json")
    if action == "cap":
        print(plan["caps"][args[0]])
    elif action == "dose":
        spec = plan["plans"][args[0]]
        print(*(spec[k] for k in ("math", "code", "interval")))
    elif action == "start":
        verify_start(root, args[0], int(args[1]), plan)
    elif action == "select":
        arm, seed = args[0], int(args[1])
        spec = plan["plans"][arm]
        start = verify_start(root, spec["group"], seed, plan)
        rows = verify_run(root, arm, seed, plan, start)
        for step, ledger in rows.items():
            if ledger["train_flops"] > CAP:
                print(f"{SCOUT}: {arm}, seed {seed}, step {step}, "
                      f"{ledger['train_flops']:.0f} FLOPs", file=sys.stderr)
        for label, step in selection(rows, spec).items():
            print(label, step)
    else:
        raise SystemExit(f"Unknown action: {action}")
