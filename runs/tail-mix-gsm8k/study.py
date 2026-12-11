"""Freeze parent checkpoints, run paired tail mixes, and gate fresh blocks."""

from fractions import Fraction
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

from report import LABELS, evaluation, item_intervals, run_means
from soup import BASE_SHA, ckpt, fingerprint, metadata, read, sha, stages, write

FLOPS = 2_999_941_072_080_076_800
RATE = 112_021_697_986_560
W59 = Path(os.environ["W59_ROOT"])
SCRATCH = W59.parent
W52 = SCRATCH / "cs433-weight-averaging-0d48585-w52"
W52B = SCRATCH / "cs433-weight-averaging-0d48585-w52b"
W59_ARCHIVE = SCRATCH / "results/submission/w59-split2-t50-r01"
DEFAULT = "gsm8k:16,mbpp:8,tinygsm:0.125"
ARMS = {
    "control": DEFAULT,
    "a-gsm24": "gsm8k:24,mbpp:8,tinygsm:0.125",
    "b-tiny025": "gsm8k:16,mbpp:8,tinygsm:0.25",
    "c-meta005": DEFAULT + ",metamathqa:0.05",
}
PARENT_MIX = "gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1"
FRESH = (
    (W52B, "w2-split2-t50-r04", (65133, 65134)),
    (W52B, "w2-split2-t50-r05", (65233, 65234)),
    (W52B, "w2-split2-t50-r06", (65333, 65334)),
    (W52, "split2-t50-r02", (65433, 65434)),
)


def verify_parent(info, config):
    path = Path(info["path"])
    assert fingerprint(path, {}) == {key: info[key] for key in ("path", "sha256", "meta_sha256")}
    meta = read(metadata(path))
    assert meta["model_config"] == config and meta["step"] == 708
    base, parent = stages(meta)
    assert base["stage"] == "base_train" and base["step"] == 4737
    assert parent["stage"] == "sft" and parent["mixture"] == PARENT_MIX
    assert int(parent["flops"]) == 708 * RATE
    assert meta["user_config"]["num_iterations"] == 1110
    return base, parent


def prepare(root):
    from scripts.evaluate import OFFICIAL_CONFIG
    from scripts.prepare_data import _sft_registry

    print("SFT catalog:")
    for name, (description, _) in _sft_registry().items():
        print(f"  {name}: {description}")
    assert "metamathqa" in _sft_registry()
    official = W59 / "rerun-a/evaluation.json"
    assert sha(official.with_name("predictions.jsonl")) == sha(W59 / "rerun-b/predictions.jsonl")
    ref_path = root / "references/w59"
    ref_path.with_suffix(".json").symlink_to(official)
    ref_path.with_suffix(".predictions.jsonl").symlink_to(official.with_name("predictions.jsonl"))
    source = read(official)
    assert source["config"] == OFFICIAL_CONFIG
    model = source["model"]
    reference = evaluation(ref_path, model, FLOPS, OFFICIAL_CONFIG, [])
    assert round(100 * run_means([reference])[0, 0], 2) == 52.49
    ingredients = read(W59_ARCHIVE / "ingredients.json")
    source_weights = Path(model) / "model_000000.pt"
    assert sha(source_weights) == sha(W59_ARCHIVE / "policy/model_000000.pt") == ingredients["sha256"]
    model_config = read(metadata(source_weights))["model_config"]
    base = W59 / "inputs/base_checkpoints/w2/model_004737.pt"
    assert sha(base) == BASE_SHA

    parents = []
    for idx, pseed in enumerate((52131, 52132), 1):
        tag = f"split2-t50-parent-{idx}-s{pseed}"
        info = fingerprint(ckpt(W59 / "rerun-a", tag, 708), {})
        assert info["sha256"] == ingredients["w59_stage_weights"][f"parent{idx}"]["sha256"]
        parents.append(dict(info, tag=tag, seed=pseed))
    blocks = [dict(parents=parents, tail_seeds=(52133, 52134), parent_panel="W59 promoted r01")]
    for library, tag, seeds in FRESH:
        folder = "weight-averaging-w52b" if library == W52B else "weight-averaging-w52"
        archive = SCRATCH / "results/checkpoints/sft" / folder / tag
        record = read(archive / "ingredients.json")
        assert record["train_flops_exact"] == FLOPS
        blocks.append(dict(parents=[dict(info, tag=f"parent{idx}")
                                    for idx, info in enumerate(record["parents"], 1)],
                           tail_seeds=seeds, parent_panel=tag))

    base_uids = set()
    parent_uids = set()
    for block in blocks:
        for parent in block["parents"]:
            base_stage, parent_stage = verify_parent(parent, model_config)
            base_uids.add(base_stage["uid"])
            assert parent_stage["uid"] not in parent_uids
            parent_uids.add(parent_stage["uid"])
    assert len(base_uids) == 1 and len(parent_uids) == 10
    assert base_uids == {stages(read(metadata(base)))[0]["uid"]}
    assert len({s for block in blocks for s in block["tail_seeds"]}) == 10
    data_root = W59 / "inputs/data/sft"
    data = {name: read(data_root / name / "manifest.json")["fingerprint"]
            for name in ("gsm8k", "mbpp", "tinygsm", "metamathqa")}
    for block in blocks:
        for spec in block["parents"]:
            assert stages(read(metadata(Path(spec["path"]))))[-1]["data"]["sft"] == data
    print(f"Verified W59 controls at {run_means([reference])[0, 0]:.2%}, ten reusable parents, catalog data.")
    write(root / "plan.json", dict(config=OFFICIAL_CONFIG, model_config=model_config,
                                    blocks=blocks, w59_model=model, data=data,
                                    reference_hashes=[sha(ref_path.with_suffix(suffix))
                                                      for suffix in (".json", ".predictions.jsonl")]))


def tail(out, plan, tag, parent, seed, mix):
    path = ckpt(out, tag, 50)
    receipt = out / f"{tag}-runtime"
    receipt.mkdir(exist_ok=True)
    env = dict(os.environ, W27_RECEIPT_DIR=str(receipt))
    args = [
        str(Path(sys.executable).with_name("torchrun")), "--standalone", "--nproc_per_node=1", "--",
        "runs/sft-redesign/adapter.py", "deterministic", "scripts/chat_sft.py", "--",
        "--load-optimizer", "0", "--val-every", "-1", "--seed", str(seed), "--source", "sft",
        "--model-tag", parent["tag"], "--model-step", "708", "--output-tag", tag,
        "--max-seq-len", "192", "--device-batch-size", "32", "--batch-size", "512",
        "--mixture", mix, "--num-iterations", "150", "--stop-after", "50", "--save-every", "50",
        "--init-lr-frac", "0.4", "--warmdown-ratio", "0.5", "--embedding-lr", "0.3",
        "--unembedding-lr", "0.008", "--matrix-lr", "0.02",
    ]
    if not path.is_file() or not metadata(path).is_file():
        print(f"Tail {tag}, seed {seed}, {mix}", flush=True)
        with (out / f"{tag}.log").open("w") as log:
            subprocess.run(args, env=env, check=True, stdout=log, stderr=subprocess.STDOUT)
    meta = read(metadata(path))
    assert meta["model_config"] == plan["model_config"] and meta["step"] == 50
    ledger = stages(meta)
    assert ledger[:-1] == stages(read(metadata(Path(parent["path"]))))
    current = ledger[-1]
    assert current["mixture"] == mix and current["step"] == 50 and current["flops"] == 50 * RATE
    assert current["data"]["sft"] == {name: plan["data"][name] for name, _ in
                                     (entry.split(":") for entry in mix.split(","))}
    cfg = meta["user_config"]
    assert (cfg["seed"], cfg["num_iterations"], cfg["load_optimizer"]) == (seed, 150, 0)
    assert (meta["max_seq_len"], meta["device_batch_size"], meta["batch_size"]) == (192, 32, 512)
    assert (cfg["init_lr_frac"], cfg["warmdown_ratio"], cfg["embedding_lr"], cfg["unembedding_lr"],
            cfg["matrix_lr"]) == (0.4, 0.5, 0.3, 0.008, 0.02)
    strict = read(receipt / "rank-0.json")
    assert strict["gpu"] == "NVIDIA L40S" and strict["world_size"] == 1
    assert strict["deterministic"] and strict["math_sdp"] and not strict["deterministic_warn_only"]
    assert not any(strict[k] for k in ("fa3", "flash_sdp", "efficient_sdp", "cudnn_sdp"))
    return path


def result(root, plan, arm, slot, index):
    tag = f"{arm}-r{slot:02}"
    return evaluation(root / "results" / tag, f"sft:{tag}:0", FLOPS, plan["config"], index)


def run(root, plan, slot):
    block = plan["blocks"][slot]
    options = list(ARMS)
    if slot >= 2:
        options = ["control"] + [arm for arm, decision in read(root / "gate.json").items() if decision["passed"]]
    if slot == 0:
        options.remove("control")
    out = root / "runs" / f"block-{slot:02}"
    data = out / "nanochat"
    parents = data / "chatsft_checkpoints"
    parents.mkdir(parents=True, exist_ok=True)
    for name in ("tokenizer", "data", "base_checkpoints"):
        link = data / name
        if not link.is_symlink():
            link.symlink_to(W59 / "inputs" / name)
    os.environ["NANOCHAT_BASE_DIR"] = str(data)
    for spec in block["parents"]:
        verify_parent(spec, plan["model_config"])
        link = parents / spec["tag"]
        if not link.is_symlink():
            link.symlink_to(Path(spec["path"]).parent)
    for arm in options:
        tag = f"{arm}-r{slot:02}"
        done = root / "results" / f"{tag}.done"
        if done.exists():
            continue
        inputs = [
            tail(out, plan, f"{tag}-tail{i}", spec, seed, ARMS[arm])
            for i, (spec, seed) in enumerate(zip(block["parents"], block["tail_seeds"], strict=True), 1)
        ]
        weights = ckpt(out, tag, 0)
        if not weights.exists():
            subprocess.run([sys.executable, "runs/weight-averaging/export_split2.py",
                            *(str(path) for path in inputs), "--out", str(weights.parent)],
                           check=True)
        stem = root / "results" / tag
        subprocess.run([sys.executable, "-m", "scripts.evaluate", "--model", f"sft:{tag}:0",
                        "--output", f"{stem}.json", "--save-outputs", f"{stem}.predictions.jsonl"], check=True)
        result(root, plan, arm, slot, [])
        destination = Path(os.environ["TAIL_MIX_ARCHIVE"]) / tag
        destination.mkdir(exist_ok=True)
        record = read(metadata(weights))["weight_average"]
        assert record["train_flops_exact"] == FLOPS and record["sha256"] == sha(weights)
        for path in (weights, metadata(weights)):
            link = destination / path.name
            if not link.exists():
                link.hardlink_to(path)
            assert link.samefile(path)
        write(destination / "ingredients.json", dict(record, parent_panel=block["parent_panel"],
                                                       parents=block["parents"], tail_seeds=block["tail_seeds"],
                                                       mixture=ARMS[arm]))
        files = (destination / name for name in (weights.name, metadata(weights).name, "ingredients.json"))
        (destination / "SHA256SUMS").write_text("".join(f"{sha(path)}  {path.name}\n" for path in files))
        done.touch()


def control(root, plan, slot, index):
    if slot != 0:
        return result(root, plan, "control", slot, index)
    stem = root / "references/w59"
    assert [sha(stem.with_suffix(suffix)) for suffix in (".json", ".predictions.jsonl")] == plan["reference_hashes"]
    return evaluation(stem, plan["w59_model"], FLOPS, plan["config"], index)


def overall(panel):
    return sum(Fraction(int(values.sum()), len(values)) for values in panel) / len(panel)


def gate(root, plan):
    index = []
    controls = [control(root, plan, slot, index) for slot in (0, 1)]
    decisions = {}
    for arm in list(ARMS)[1:]:
        changes = [overall(result(root, plan, arm, slot, index)) - overall(ctrl)
                   for slot, ctrl in enumerate(controls)]
        decisions[arm] = dict(delta_pp=[float(100 * d) for d in changes],
                              passed=all(d > Fraction(1, 100) for d in changes))
    write(root / "gate.json", decisions)
    print(",".join(arm for arm, d in decisions.items() if d["passed"]))


def compare(title, pairs):
    left, right = zip(*pairs, strict=True)
    a, b = run_means(left).mean(axis=0), run_means(right).mean(axis=0)
    delta = [np.array(x) - np.array(y)
             for x, y in zip(zip(*left, strict=True), zip(*right, strict=True), strict=True)]
    for label, x, y, (low, high) in zip(LABELS, a, b, item_intervals(delta), strict=True):
        print(f"| {title} | {len(pairs)} | {label} | {x:.2%} | {y:.2%} | "
              f"{100*(x-y):+.2f} | [{100*low:+.2f}, {100*high:+.2f}] |")


def collect(root, plan):
    index = []
    decisions = read(root / "gate.json") if (root / "gate.json").exists() else {}
    panels = {arm: [] for arm in list(ARMS)[1:]}
    contrasts = []
    print("# GSM8K-oriented tail mixes on W2 split2-t50\n")
    print("| Checkpoint | Parent panel | " + " | ".join(LABELS) + " | Python Math check |")
    print("|---|---|---:|---:|---:|---:|---:|---|")
    for slot, block in enumerate(plan["blocks"]):
        options = list(ARMS) if slot <= 1 else ["control"] + [
            arm for arm, decision in decisions.items() if decision["passed"]]
        if slot >= 2 and options == ["control"]:
            continue
        matched = None
        for arm in options:
            tag = f"{arm}-r{slot:02}"
            label = "W59 submission" if slot == 0 and arm == "control" else tag
            if label != "W59 submission" and not (root / "results" / f"{tag}.done").is_file():
                print(f"| {label} | {block['parent_panel']} | Pending | — | — | — | — | — |")
                continue
            vals = control(root, plan, slot, index) if arm == "control" else result(root, plan, arm, slot, index)
            summary = run_means([vals])[0]
            values = " | ".join(f"{v:.2%}" for v in summary)
            print(f"| {label} | {block['parent_panel']} | {values} | {'FLAG' if summary[3] < .55 else 'Pass'} |")
            if arm == "control":
                matched = vals
            elif matched is not None:
                pair = (vals, matched)
                panels[arm].append((slot, pair))
                contrasts.append((tag, [pair]))
    print("\nIntervals use 20,000 paired item draws stratified by the four official subsets. "
          "Intervals condition on the tested parent blocks and tail seeds.\n")
    print("| Contrast | Matched blocks | Metric | Treatment | Control | Delta (pp) | Paired item 95% CI (pp) |")
    print("|---|---:|---|---:|---:|---:|---|")
    for arm, pairs in panels.items():
        for label, slots in (("screen", (0, 1)), ("fresh confirmation", (2, 3, 4)), ("all", (0, 1, 2, 3, 4))):
            selected = [pair for slot, pair in pairs if slot in slots]
            if len(selected) == len(slots):
                compare(f"{arm} {label}", selected)
    for title, pairs in contrasts:
        compare(title, pairs)
    print("\n## Extension decisions\n")
    for arm in panels:
        if arm not in decisions:
            print(f"- {arm} pending.")
        else:
            d = decisions[arm]
            print(f"- {arm} {'eligible' if d['passed'] else 'screened out'}, "
                  f"submitted block {d['delta_pp'][0]:+.2f} pp, fresh block {d['delta_pp'][1]:+.2f} pp.")


if __name__ == "__main__":
    root_arg, action, *args = sys.argv[1:]
    root = Path(root_arg)
    if action == "prepare":
        prepare(root)
    else:
        plan = read(root / "plan.json")
        if action == "train":
            run(root, plan, int(args[0]))
        elif action == "gate":
            gate(root, plan)
        elif action == "collect":
            collect(root, plan)
        else:
            raise ValueError(action)
