"""Verify W68 base receipts and render the five-base comparison."""

import hashlib
import json
from pathlib import Path
from statistics import mean, stdev
import sys

SCRATCH = Path("/scratch/bche")
ARCHIVE = SCRATCH / "cs433-fullbudget-pretrain-a5c7c4a/d14/nanochat/base_checkpoints/d14"
REBUILT = SCRATCH / "cs433-repro-w2-pretrain-797556a/nanochat/base_checkpoints/w2"
W53 = SCRATCH / "results/submission/w53-rl-code-r02/evaluation.json"
W67 = SCRATCH / "cs433-repro-rl-code-cold-356db031/run/nanochat/evaluation.json"
EXPECTED_FLOPS = 2_830_116_177_932_451_840
EXPECTED_SHAS = (
    "bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e",
    "356db031070201814bd33ed0441b5e7f8dc93dca468f9d2d598f3a2391cbd697",
)
SUBSETS = ("math/arithmetic", "math/gsm8k_easy", "code/python_math", "code/mbpp_easy")
SEEDS = (1, 2, 3)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def base(directory, seed):
    meta = read(directory / "meta_004737.json")
    stage, = meta["compute_ledger"]["stages"]
    assert stage["stage"] == "base_train" and stage["step"] == 4737
    assert stage["tokens"] == 4737 * 524_288 and int(stage["flops"]) == EXPECTED_FLOPS
    record = dict(base_bpb=meta["val_bpb"], base_sha=sha(directory / "model_004737.pt"),
                  flops=int(stage["flops"]), seed=seed)
    signature = {key: stage[key] for key in ("data", "mixture", "tokens", "step")}
    signature.update(model=meta["model_config"], cursor=meta["dataloader_state_dict"])
    return record, signature


def official(receipt):
    assert receipt["suite"] == "data/val" and receipt["summary"]["num_problems"] == 638
    assert receipt["budget"]["within_budget"] and receipt["budget"]["total_flops"] <= 3e18
    assert int(receipt["budget"]["pretrain_flops"]) == EXPECTED_FLOPS
    subsets = receipt["summary"]["subsets"]
    assert [subsets[key]["n"] for key in SUBSETS] == [200, 147, 200, 91]
    values = [subsets[key]["accuracy"] for key in SUBSETS]
    for n, acc in zip((200, 147, 200, 91), values, strict=True):
        assert 0 <= acc <= 1 and abs(acc * n - round(acc * n)) < 1e-8
    score = receipt["summary"]["final_score"]
    assert abs(mean(values) - score) < 1e-12
    return dict(subsets=values, score=score, total_flops=int(receipt["budget"]["total_flops"]))


def references(root):
    rows, signatures = [], []
    for label, directory, path, digest, score in zip(
        ("Archived W2", "Rebuilt W2"), (ARCHIVE, REBUILT), (W53, W67),
        EXPECTED_SHAS, (53.10, 48.96), strict=True,
    ):
        record, signature = base(directory, 42)
        receipt = read(path)
        assert record["base_sha"] == digest
        assert round(100 * receipt["summary"]["final_score"], 2) == score
        rows.append(dict(record, label=label, **official(receipt)))
        signatures.append(signature)
    assert signatures[0] == signatures[1]
    assert read(W53)["config"] == read(W67)["config"]
    write(root / "references.json", dict(rows=rows, signature=signatures[0], config=read(W53)["config"]))


def verify_base(root, seed):
    out = root / f"seed-{seed}" / "pretrain"
    reference = read(root / "references.json")
    record, signature = base(out / "nanochat/base_checkpoints/w2", seed)
    assert signature == reference["signature"], "W68 model, corpus, mixture or final loader cursor differs"
    assert record["base_sha"] not in EXPECTED_SHAS
    logs = (out / "base.log").read_text()
    assert all(f"W68 rank {rank}/4, Torch CPU/CUDA seed {seed}" in logs for rank in range(4))
    write(out / "receipt.json", record)
    print(f"seed {seed}: {record['base_sha']}, BPB {record['base_bpb']:.8f}, FLOPs {record['flops']:,}")


def collect(root):
    reference = read(root / "references.json")
    rows = list(reference["rows"])
    for seed in SEEDS:
        parent = root / f"seed-{seed}"
        pre = parent / "pretrain"
        pol = parent / "policy"
        record = read(pre / "receipt.json") if (pre / "done").exists() else {}
        if (pol / "done").exists():
            receipt = read(pol / "nanochat/evaluation.json")
            audit = read(pol / "audit.json")
            assert record["base_sha"] == audit["hashes"]["base"]
            assert receipt["config"] == reference["config"]
            record.update(official(receipt), audit=audit)
        rows.append(dict(record, label=f"W68 seed {seed}", seed=seed))

    digests = [row["base_sha"] for row in rows if "base_sha" in row]
    assert len(digests) == len(set(digests))
    print("# W68 pretraining-seed sensitivity\n")
    print("| Base | Init seed | Base SHA-256 | Base validation BPB | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Official |")
    print("|---|---:|---|---:|---:|---:|---:|---:|---:|")
    for row in rows:
        scores = " | ".join(f"{value:.2%}" for value in [*row["subsets"], row["score"]]) if "score" in row else "— | — | — | — | Pending"
        bpb = f"{row['base_bpb']:.8f}" if "base_bpb" in row else "Pending"
        print(f"| {row['label']} | {row['seed']} | {row.get('base_sha', 'Pending')} | {bpb} | {scores} |")
    if all("score" in row for row in rows):
        scores = [100 * row["score"] for row in rows]
        print(f"\nFive-base mean **{mean(scores):.2f}%**, sample SD **{stdev(scores):.2f} pp** "
              f"({mean(scores) - 51.43:+.2f} pp versus the historical seven-replicate 51.43% mean on archived W2).")
        print(f"New seeds 1–3 mean **{mean(scores[2:]):.2f}%**, sample SD **{stdev(scores[2:]):.2f} pp**.")
    print("\n| Policy | Node | RL steps | Measured code tokens | Terminal measured stage sum | Policy SHA-256 |")
    print("|---|---|---:|---:|---:|---|")
    for row in rows:
        if "audit" not in row:
            continue
        audit = row["audit"]
        step = audit["step"]
        terminal = audit["ledgers"][str(step)]
        assert all(max(v["total"], v["measured_sum"]) <= 3e18 for v in audit["ledgers"].values())
        print(f"| {row['label']} | {audit['node']} | {step} | {terminal['code_tokens']:,} | "
              f"{terminal['measured_sum']:,} | {audit['hashes']['policy']} |")


if __name__ == "__main__":
    action, target, *args = sys.argv[1:]
    root = Path(target)
    if action == "references":
        references(root)
    elif action == "verify-base":
        verify_base(root, int(args[0]))
    elif action == "collect":
        collect(root)
    else:
        raise ValueError(action)
