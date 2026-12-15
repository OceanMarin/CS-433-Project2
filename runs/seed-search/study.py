"""Pin W69 runner seeds and verify each final package and selection gate."""

from fractions import Fraction
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path.cwd() / "runs/repro-rl-code"))
from audit import budget, package_weights, sha

ITEMS = (("math/arithmetic", 200), ("math/gsm8k_easy", 147),
         ("code/python_math", 200), ("code/mbpp_easy", 91))
CAP = 3_000_000_000_000_000_000
TAG = "soup-then-rl-code-r02"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def prepare(root):
    canonical = Path("runs/experiment.sh").read_text(encoding="utf-8")
    assert canonical.count("for seed in 53201 53202; do") == 1
    assert canonical.count("--runner runs/experiment.sh --data-card") == 1
    policy = canonical.replace(
        "for seed in 53201 53202; do",
        'local -a lineage_seeds\n    read -r -a lineage_seeds <<< "${SEEDS:-53201 53202}"\n'
        '    [[ ${#lineage_seeds[@]} == 2 && ${lineage_seeds[0]} =~ ^[0-9]+$ && '
        '${lineage_seeds[1]} =~ ^[0-9]+$ && ${lineage_seeds[0]} != "${lineage_seeds[1]}" ]]\n'
        '    for seed in "${lineage_seeds[@]}"; do',
    ).replace("--runner runs/experiment.sh --data-card",
              '--runner "${W69_RUNNER:-${BASH_SOURCE[0]}}" --data-card')
    (root / "policy.sh").write_text(policy, encoding="utf-8")


def pair(slot):
    return 69001 + 100 * slot, 69002 + 100 * slot


def runner(root, slot):
    text = (root / "policy.sh").read_text(encoding="utf-8")
    out = root / "runs" / f"{slot:02d}" / "experiment.sh"
    assert text.count("SEEDS:-53201 53202") == 1
    out.write_text(text.replace("SEEDS:-53201 53202", "SEEDS:-" + " ".join(map(str, pair(slot)))),
                   encoding="utf-8")


def values(receipt):
    assert receipt["suite"] == "data/val" and receipt["summary"]["num_problems"] == 638
    assert receipt["budget"]["within_budget"] and receipt["budget"]["total_flops"] <= CAP
    subsets = receipt["summary"]["subsets"]
    results = []
    for name, n in ITEMS:
        row = subsets[name]
        assert row["n"] == n
        p = row["accuracy"]
        count = round(p * n)
        assert 0 <= count <= n and abs(p * n - count) < 1e-8
        results.append(Fraction(count, n))
    overall = sum(results) / 4
    assert abs(float(overall) - receipt["summary"]["final_score"]) < 1e-12
    return results, overall


def verify(root, slot):
    out = root / "runs" / f"{slot:02d}"
    data, package = out / "nanochat", out / "submission"
    receipt, reference = read(data / "evaluation.json"), read(root / "reference-evaluation.json")
    assert receipt["config"] == reference["config"]
    accuracy, score = values(receipt)
    baseline, baseline_score = values(reference)
    assert round(float(baseline_score) * 100, 2) == 53.10
    ledgers = budget(data / "chatrl_checkpoints" / TAG)
    step = max(ledgers)
    weights = package_weights(package)
    policy_hash = sha(weights)
    assert weights.name == f"model_{step:06d}.pt"
    assert policy_hash == sha(data / "chatrl_checkpoints" / TAG / weights.name)
    assert abs(int(receipt["budget"]["total_flops"]) - ledgers[step]["total"]) <= 1024
    for seed in pair(slot):
        for stage in ("parent", "tail"):
            env = read(data / f"w53-{stage}-s{seed}-runtime/rank-0.json")
            assert env["gpu"] == "NVIDIA L40S" and env["world_size"] == 1
            assert env["deterministic"] and env["math_sdp"] and not env["deterministic_warn_only"]
            assert not any(env[k] for k in ("fa3", "flash_sdp", "efficient_sdp", "cudnn_sdp"))
    qualifies = (score >= Fraction(541, 1000) and accuracy[0] >= Fraction(4, 5)
                 and all(x - y >= -Fraction(1, 20) for x, y in zip(accuracy, baseline, strict=True)))
    verification = dict(slot=slot, seeds=pair(slot), policy_sha=policy_hash,
                        node=(out / "node").read_text(encoding="utf-8").strip(),
                        subsets=[float(x) for x in accuracy], score=float(score), qualifies=qualifies,
                        ledgers=ledgers, terminal_step=step, predictions_sha=sha(data / "predictions.jsonl"))
    (out / "audit.json").write_text(json.dumps(verification, indent=2) + "\n", encoding="utf-8")
    if qualifies:
        (out / "qualified").touch()


def collect(root):
    receipts = sorted((root / "jobs").glob("*.job-id"))
    jobs = {int(p.stem.split(".")[0]): p.read_text().strip() for p in receipts}
    states = {}
    if jobs:
        cmd = ["sacct", "-X", "-nP", "-j", ",".join(jobs.values()), "-o", "JobIDRaw,State,ExitCode"]
        for line in subprocess.check_output(cmd, text=True).splitlines():
            if line.strip():
                job, state, code = line.split("|")
                states[job] = f"{state} ({code})"
    print("# W69 SFT seed-pair search")
    print("\n| Pair | Seeds | Slurm job | State | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Official | Measured ledger (FLOPs) | Policy SHA-256 | Gate |")
    print("|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---|---|")
    for slot, job in jobs.items():
        out = root / "runs" / f"{slot:02d}"
        if (out / "done").is_file():
            row = read(out / "audit.json")
            assert row["seeds"] == list(pair(slot))
            sub_digits = " | ".join(f"{p:.2%}" for p in row["subsets"])
            term = row["ledgers"][str(row["terminal_step"])]
            ledger_str = f"{term['measured_sum']:,}"
            status = "Qualifies" if row["qualifies"] else "Below gate"
            result = f"{sub_digits} | {row['score']:.4%} | {ledger_str} | `{row['policy_sha']}` | {status}"
        else:
            terminal = states.get(job, "").startswith(
                ("FAILED", "CANCELLED", "DEADLINE", "TIMEOUT", "OUT_OF_MEMORY", "NODE_FAIL")
            )
            result = "— | — | — | — | — | — | — | " + ("No verified policy" if terminal else "Pending")
        print(f"| {slot:02d} | {pair(slot)[0]}/{pair(slot)[1]} | {job} | {states.get(job, 'Accounting pending')} | {result} |")


if __name__ == "__main__":
    action, target, *args = sys.argv[1:]
    root = Path(target)
    if action == "prepare":
        prepare(root)
    elif action == "runner":
        runner(root, int(args[0]))
    elif action == "verify":
        verify(root, int(args[0]))
    elif action == "collect":
        collect(root)
    else:
        raise ValueError(action)
