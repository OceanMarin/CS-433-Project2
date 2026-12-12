"""Rebuild the W53 row selection and audit the measured RL ledger."""

import hashlib
import json
from pathlib import Path
import re
import sys

CAP = 3_000_000_000_000_000_000
SOUP_FLOPS = 2_938_105_094_791_495_680
RL_TAG = "soup-then-rl-code-r02"
SOURCES = ("gsm8k", "mbpp", "tinygsm", "metamathqa")
STEPS = ("base", "parent1", "tail1", "parent2", "tail2", "soup", "policy")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def select(path):
    from nanochat.tokenizer import get_tokenizer
    from tasks import registry

    tok = get_tokenizer()
    end, bos = tok.encode_special("<|assistant_end|>"), tok.get_bos_token_id()
    members = {}
    for name in SOURCES:
        task, _ = registry.build_task(name)
        indices = []
        for index in range(len(task)):
            ids, mask = tok.render_conversation(task[index], max_tokens=1026)
            assert ids[0] == bos and bos not in ids[1:]
            if len(ids) <= 513 and ids[-1] == end:
                assert any(mask)
                indices.append(index)
        members[name] = indices
    path.write_text(json.dumps(members) + "\n", encoding="utf-8")


def budget(rl_dir):
    records = {}
    for meta_path in sorted(rl_dir.glob("meta_*.json")):
        step = int(meta_path.stem.split("_")[-1])
        ledger = read(meta_path)["compute_ledger"]
        stages = ledger["stages"]
        assert [s["stage"] for s in stages] == ["base_train", "sft", "sft", "sft", "sft", "rl"]
        assert len({s["uid"] for s in stages}) == 6
        assert sum(int(s["flops"]) for s in stages[:-1]) == SOUP_FLOPS
        rl = stages[-1]
        assert rl["parent"] == "sft:no-rl-control-r02:0" and rl["step"] == step
        assert rl["math_tokens"] == 0 and rl["code_tokens"] > 0
        assert set(rl["data"]["rl"]) == {"mbpp", "tinygsm"}
        assert rl["flops"] > rl["rollout_flops"] > 0
        total, measured = int(ledger["train_flops"]), SOUP_FLOPS + int(rl["flops"])
        assert abs(total - measured) <= 1024 and max(total, measured) <= CAP, (step, total, measured)
        assert (rl_dir / f"model_{step:06d}.pt").is_file()
        records[step] = dict(code_tokens=int(rl["code_tokens"]), total=total, measured_sum=measured,
                             rl_flops=int(rl["flops"]), rollout_flops=int(rl["rollout_flops"]))
    assert records
    final = max(records)
    assert records[final]["code_tokens"] >= 40_000_000
    assert all(row["code_tokens"] < 40_000_000 for step, row in records.items() if step != final)
    assert list(records.values()) == sorted(records.values(), key=lambda row: row["total"])
    return records


def package_weights(package):
    (weights,) = (package / "policy").glob("model_*.pt")
    return weights


def local_weights(data, package):
    sft = data / "chatsft_checkpoints"
    return {
        "base": data / "base_checkpoints/w2/model_004737.pt",
        "parent1": sft / "w53-parent-s53201/model_000457.pt",
        "tail1": sft / "w53-tail-s53201/model_000025.pt",
        "parent2": sft / "w53-parent-s53202/model_000457.pt",
        "tail2": sft / "w53-tail-s53202/model_000025.pt",
        "soup": sft / "no-rl-control-r02/model_000000.pt",
        "policy": package_weights(package),
    }


def verify(run):
    data, package = run / "nanochat", run / "submission"
    paths = local_weights(data, package)
    records = budget(data / "chatrl_checkpoints" / RL_TAG)
    policy_step = max(records)
    assert paths["policy"].name == f"model_{policy_step:06d}.pt"
    hashes = {k: sha(v) for k, v in paths.items()}
    native = data / "chatrl_checkpoints" / RL_TAG / paths["policy"].name
    assert hashes["policy"] == sha(native)
    for tag in ("w53-parent-s53201", "w53-parent-s53202", "w53-tail-s53201", "w53-tail-s53202"):
        env = read(data / f"{tag}-runtime/rank-0.json")
        assert env["gpu"] == "NVIDIA L40S" and env["world_size"] == 1
        assert env["deterministic"] and env["math_sdp"] and not env["deterministic_warn_only"]
        assert not any(env[k] for k in ("fa3", "flash_sdp", "efficient_sdp", "cudnn_sdp"))
    receipt = read(data / "evaluation.json")
    assert receipt["summary"]["num_problems"] == 638
    assert receipt["budget"]["within_budget"] and receipt["budget"]["total_flops"] <= CAP
    assert abs(receipt["budget"]["total_flops"] - records[policy_step]["total"]) <= 1024
    (run / "audit.json").write_text(json.dumps(dict(hashes=hashes, ledgers=records, step=policy_step,
                                                   score=receipt["summary"]["final_score"],
                                                   node=(run / "node").read_text().strip(),
                                                   predictions=sha(data / "predictions.jsonl")), indent=2) + "\n")


def rewards(path):
    return re.findall(r"Step (\d+) \| code \| (mean reward .*? tokens) \|", path.read_text(encoding="utf-8"))


def reference(root, historical, package):
    def branch(idx, stage, step):
        return historical / f"branches/r02-b{idx}/nanochat/chatsft_checkpoints/{stage}/model_{step:06d}.pt"

    paths = {
        "base": historical / "nanochat/base_checkpoints/w2/model_004737.pt",
        "parent1": branch(1, "parent", 457),
        "tail1": branch(1, "tail", 25),
        "parent2": branch(2, "parent", 457),
        "tail2": branch(2, "tail", 25),
        "soup": historical / "soups/no-rl-control-r02/nanochat/chatsft_checkpoints/no-rl-control-r02/model_000000.pt",
        "policy": package_weights(package),
    }
    hashes = {k: sha(v) for k, v in paths.items()}
    assert hashes["base"] == "bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e"
    assert hashes["soup"] == "9498626d80d3f6bf36114f3e053f1ac4c935d734f9de4ca9fb7504d5937e499c"
    assert hashes["policy"] == "c3cdb4c96aeccbca428a4d4138083437442f7e071144f2f78b1a837a8b5b56bb"
    rl = historical / "runs" / RL_TAG
    ledger = budget(rl / "nanochat/chatrl_checkpoints" / RL_TAG)
    assert ledger[841]["total"] == 2_998_445_168_526_137_856
    (root / "reference.json").write_text(json.dumps(dict(hashes=hashes, logs=rewards(rl / "rl.log"),
                                                        ledgers=ledger), indent=2) + "\n")


def collect(root):
    reference_data = read(root / "reference.json")
    audits = {rep: read(root / rep / "audit.json") for rep in ("a", "b") if (root / rep / "done").exists()}
    print("# W53 code-only RL reproduction\n")
    print("| Stage | Archived SHA-256 | Rerun A SHA-256 | Rerun B SHA-256 |")
    print("|---|---|---|---|")
    for label in STEPS:
        print(f"| {label} | " + " | ".join([reference_data["hashes"][label], *(
            audits[r]["hashes"][label] if r in audits else "Pending" for r in ("a", "b"))]) + " |")
    print("\n| Replay | Node | RL step | Code tokens | Measured total FLOPs | Official score | Prediction SHA-256 |")
    print("|---|---|---:|---:|---:|---:|---|")
    for rep, row in audits.items():
        final = row["ledgers"][str(row["step"])]
        print(f"| {rep} | {row['node']} | {row['step']} | {final['code_tokens']:,} | {final['total']:,} | "
              f"{row['score']:.4%} | {row['predictions']} |")
        earliest = next((key for key in STEPS if row["hashes"][key] != reference_data["hashes"][key]), "none")
        print(f"\nReplay {rep} first differing SHA-256 vs archived: {earliest}.")
    if len(audits) == 2:
        a, b = audits["a"], audits["b"]
        assert a["node"] != b["node"]
        earliest = next((key for key in STEPS if a["hashes"][key] != b["hashes"][key]), "none")
        print(f"\nFirst differing SHA-256 between replays: {earliest}.")
    logs = {"archived": [tuple(row) for row in reference_data["logs"]],
            **{rep: rewards(root / rep / "nanochat/rl.log") for rep in audits}}
    for left, right in (("a", "archived"), ("b", "archived"), ("a", "b")):
        if left in logs and right in logs:
            first = next((i + 1 for i, (x, y) in enumerate(zip(logs[left], logs[right])) if x != y), None)
            print(f"First differing rounded RL reward/token log for {left} vs {right}: {first or 'none in shared prefix'}.")


if __name__ == "__main__":
    action, target, *extra = sys.argv[1:]
    path = Path(target)
    if action == "select":
        select(path)
    elif action == "budget":
        print(max(budget(path)))
    elif action == "reference":
        reference(path, *(Path(arg) for arg in extra))
    elif action == "verify":
        verify(path)
    elif action == "collect":
        collect(path)
    else:
        raise ValueError(action)
