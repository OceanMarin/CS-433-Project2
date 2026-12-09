"""Check the W34 W25 replication's input lineage and saved RL checkpoints."""

from pathlib import Path
import sys

from combo_reference import compare, evaluation, read, run_stats
from nanochat.datapipe import exclude_signature, fingerprints, read_manifest
from nanochat.rl import PROBLEM_SOURCES, SOURCES, excluded_problems
from scripts.evaluate import OFFICIAL_CONFIG

from report import CAP, STACKED_RL, TAIL_MIX, checkpoint, task_arm_seed, verified_parent

DOSE = 5_000_000
INTERMEDIATE_STEPS = (25, 50)
SCOUT = "SCOUTING ONLY, not submittable"


def planning(per_position, start):
    # W25b's planning allowance covers one final update past the token cap.
    envelope = start + (DOSE + 262_144) * 1_600_000_000
    assert envelope <= CAP
    data = fingerprints(SOURCES["code"], "rl")
    for source in data:
        manifest = read_manifest(source, "rl")
        assert manifest["spec"] == PROBLEM_SOURCES[source]
        assert manifest["decontamination"]["exclude"] == exclude_signature(excluded_problems(source))
    return {"start_flops": start, "rl_planning_envelope": envelope,
            "rl_nominal_flops": start + DOSE * per_position * 135 // 100, "rl_fingerprints": data}


def verified_start(root, plan, arm, seed):
    model_dir = root / "nanochat/chatsft_checkpoints"
    assert (model_dir / f"{arm}-parent-s{seed}/model_001416.pt").stat().st_size > 0
    assert (model_dir / f"{arm}-s{seed}/model_000025.pt").stat().st_size > 0
    inherited = verified_parent(root, plan, arm, seed)["compute_ledger"]
    meta = checkpoint(root, plan, f"{arm}-s{seed}", 25, TAIL_MIX, 150, 192, 32, 512,
                      inherited, f"sft:{arm}-parent-s{seed}:1416", "tail", tail_stop=25)
    start = int(meta["compute_ledger"]["train_flops"])
    assert start == plan["start_flops"]
    assert planning(plan["flops_per_update"] // 98_304, start)["rl_planning_envelope"] == plan["rl_planning_envelope"] <= CAP
    return meta


def verified_evaluation(root, filename, model, ledger):
    stem = root / "results" / filename
    receipt, groups = evaluation(
        stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
        OFFICIAL_CONFIG, ledger["train_flops"],
    )
    assert receipt["model"] == model and receipt["suite"] == "data/val"
    return receipt, groups


def rl_checkpoints(root, arm, seed):
    tail = 25
    start = verified_start(root, read(root / "preflight.json"), arm, seed)
    before = start["compute_ledger"]
    tag = f"{arm}-s{seed}"
    checkpoint_dir = root / f"nanochat/chatrl_checkpoints/{tag}"
    planned_sources = read(root / "preflight.json")["rl_fingerprints"]
    checkpoints = {}
    for path in sorted(checkpoint_dir.glob("meta_*.json")):
        step = int(path.stem.split("_")[1])
        meta = read(path)
        ledger = meta["compute_ledger"]
        stage = ledger["stages"][-1]
        assert ledger["stages"][:-1] == before["stages"]
        assert meta["model_config"] == start["model_config"]
        assert stage["stage"] == "rl" and stage["step"] == step
        assert stage["parent"] == f"sft:{tag}:{tail}" and stage["model_tag"] == tag
        assert stage["data"] == {"rl": planned_sources}
        assert stage["math_tokens"] == 0 and stage["code_tokens"] > 0
        assert stage["flops"] >= stage["rollout_flops"] > 0
        assert ledger["train_flops"] == before["train_flops"] + stage["flops"]
        assert path.with_name(f"model_{step:06d}.pt").stat().st_size > 0
        checkpoints[step] = ledger
    return checkpoints


def selection(checkpoints):
    final = max(checkpoints)
    assert checkpoints[final]["stages"][-1]["code_tokens"] >= DOSE
    candidates = [(f"step-{step}", step) for step in INTERMEDIATE_STEPS if step < final]
    assert all(step in checkpoints for _, step in candidates)
    candidates.append(("final", final))
    return [(label, step) for label, step in candidates if checkpoints[step]["train_flops"] <= CAP]



def read_arm(root, plan, arm, seeds):
    receipts = {}
    for seed in seeds:
        tag = f"{arm}-s{seed}"
        if not (root / "results" / f"{tag}.done").is_file():
            print(f"- {tag}: pending")
            continue
        start = verified_start(root, plan, arm, seed)["compute_ledger"]
        receipts.setdefault("start", []).append(verified_evaluation(root, f"{tag}-25", f"sft:{tag}:25", start))
        checkpoints = rl_checkpoints(root, arm, seed)
        for step, ledger in checkpoints.items():
            if ledger["train_flops"] > CAP:
                print(f"- {SCOUT}: {tag}, RL step {step}, {ledger['train_flops']:.0f} FLOPs")
        for label, step in selection(checkpoints):
            record = verified_evaluation(root, f"{tag}-{label}", f"rl:{tag}:{step}", checkpoints[step])
            receipts.setdefault(label, []).append(record)
            print(f"- {tag} {label}: {record[0]['summary']['final_score']:.2%}, "
                  f"{checkpoints[step]['train_flops']:.0f} FLOPs")
    return receipts


def markdown(root, plan, groups, seeds, stacked):
    print("\n## Terminal 5M code RL confirmation\n")
    candidate = "stacked" if stacked else "rl5m"
    receipts = read_arm(root, plan, candidate, seeds)
    if stacked:
        reference = ("same-array terminal RL", read_arm(root, plan, "control", seeds).get("final", []))
    else:
        reference = ("same-array tail 75", groups.get(("control", 75), []))
    final = receipts.get("final", [])
    print("\n| Contrast | Candidate mean | Control mean | Δ (pp) | Item 95% CI | SFT seed 95% CI |")
    print("|---|---:|---:|---:|---|---|")
    for label, control in (reference, ("own tail 25", receipts.get("start", []))):
        if len(final) != len(seeds) or len(control) != len(seeds):
            continue
        paired = compare(final, control)
        intervals = [f"[{lo:+.2f}, {hi:+.2f}]" for lo, hi in (paired["item_ci_pp"], paired["seed_ci_pp"])]
        print(f"| Terminal RL vs {label} | {run_stats(final)['mean_pct']:.2f}% | "
              f"{run_stats(control)['mean_pct']:.2f}% | {paired['mean_pp']:+.2f} | " + " | ".join(intervals) + " |")


if __name__ == "__main__":
    command, directory, *args = sys.argv[1:]
    root = Path(directory)
    if command == "recovery-check":
        plan = read(root / "preflight.json")
        for index in map(int, args):
            arm, seed = task_arm_seed(index)
            assert STACKED_RL or arm == "rl5m"
            tag = f"{arm}-s{seed}"
            assert not (root / "results" / f"{tag}.done").exists()
            assert not (root / "nanochat/chatrl_checkpoints" / tag).exists()
            verified_start(root, plan, arm, seed)
            print(f"{index} {tag}: saved start {plan['start_flops']} FLOPs, "
                  f"5M planning envelope {plan['rl_planning_envelope']} FLOPs")
    elif command == "start":
        arm, seed = args[0], int(args[1])
        plan = read(root / "preflight.json")
        verified_start(root, plan, arm, seed)
        print(f"{arm}-s{seed}: saved start {plan['start_flops']} FLOPs, "
              f"5M planning envelope {plan['rl_planning_envelope']} FLOPs")
    elif command == "select":
        arm, seed = args[0], int(args[1])
        checkpoints = rl_checkpoints(root, arm, seed)
        for step, ledger in checkpoints.items():
            if ledger["train_flops"] > CAP:
                print(f"{SCOUT}: seed {seed}, RL step {step}, "
                      f"{ledger['train_flops']:.0f} FLOPs", file=sys.stderr)
        for label, step in selection(checkpoints):
            print(label, step)
    else:
        raise SystemExit(f"Unknown action: {command}")
