"""Verify W52 source receipts, audit the full launcher, and compare independent reruns."""

import hashlib
import json
from pathlib import Path
import re
import sys

W2 = Path("/scratch/bche/cs433-fullbudget-pretrain-a5c7c4a/d14/nanochat/base_checkpoints/d14")
W52 = Path("/scratch/bche/cs433-weight-averaging-0d48585-w52/runs/split2-t50-r01")
PACKAGE = Path("/scratch/bche/results/submission/w52-split2-t50-r01")
FROZEN = Path("/scratch/bche/cs433-marin-integration-9796ab9/repo")
FLOPS = 2_999_941_072_080_076_800
BASE = 2_830_116_177_932_451_840
STEP_FLOPS = 112_021_697_986_560

STAGES = (
    ("parent1", 708, "split2-t50-parent-1-s52131", "b0498e72d0e3f36fce2d8f90ff73bff54b5630e1c5451df2278955fda30e57b1"),
    ("tail1", 50, "split2-t50-tail-1-s52133", "364249d757c4bf8d488931b2bfdb5edbeb2e86744b200f72922be80b71b84262"),
    ("parent2", 708, "split2-t50-parent-2-s52132", "45a4b9d6dd147d2d0b8ad5d05437957144601729768edafcf966206446a86823"),
    ("tail2", 50, "split2-t50-tail-2-s52134", "628159dc19a3774ded894d01deef57a263dd6cc9fec08bcdea4528fc2bb3d810"),
    ("soup", 0, "split2-t50-r01", "d20f404247b7d8b8433f48ea65a2f0d2b7c91948f2a9cebefad4be94b9e63e7b"),
)
SUBSETS = ("math/arithmetic", "math/gsm8k_easy", "code/python_math", "code/mbpp_easy")


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(path.read_text())


def write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def metadata(weight):
    return weight.with_name(weight.name.replace("model_", "meta_")).with_suffix(".json")


def archived(name, step):
    directory = PACKAGE / "policy" if name == "soup" else W52 / "nanochat/chatsft_checkpoints" / name
    return directory / f"model_{step:06}.pt"


def records(meta):
    return meta["compute_ledger"]["stages"]


def verify_chain(soup_weight, base_records):
    meta = read(metadata(soup_weight))
    ledger = records(meta)
    assert ledger[:1] == base_records
    assert [s["stage"] for s in ledger] == ["base_train", "sft", "sft", "sft", "sft"]
    assert [s["step"] for s in ledger] == [4737, 708, 50, 708, 50]
    assert len({s["uid"] for s in ledger}) == 5
    assert sum(int(s["flops"]) for s in ledger) == FLOPS <= 3 * 10**18
    assert int(meta["compute_ledger"]["train_flops"]) == FLOPS
    for stage in ledger[1:]:
        assert int(stage["flops"]) == stage["step"] * STEP_FLOPS
        assert stage["tokens"] == stage["step"] * 98_304
    return meta


def prepare(root):
    from nanochat.gpt import GPT, GPTConfig
    import torch

    ref = {}
    base = root / "inputs/base_checkpoints/w2/model_004737.pt"
    base_digest = sha(base)
    assert base.resolve() == W2 / base.name
    assert base_digest == "bf3bae516215cf5765d26d295d948bb09bb540cac154b6dbb9c0af1f755a988e"
    base_meta = read(metadata(base))
    base_records = records(base_meta)
    assert len(base_records) == 1 and int(base_records[0]["flops"]) == BASE
    with torch.device("meta"):
        model = GPT(GPTConfig(**base_meta["model_config"]))
    assert model.estimate_flops() * 98_304 == STEP_FLOPS
    for name, step, _, expected in STAGES:
        path = archived(name, step)
        assert sha(path) == expected, path
        ref[name] = {"path": str(path), "sha256": expected}
    meta = verify_chain(archived("soup", 0), base_records)
    for name, digest in (("tokenizer.pkl", "38d623aecdf3741068dc96b41bb5c0bac837d480b99cb2c14268a7b0ce90e459"),
                         ("token_bytes.pt", "39a41bced1efd7f665e37c213136951d540daf04b0300e1387d85881fa85b996")):
        assert sha(root / "inputs/tokenizer" / name) == sha(PACKAGE / "policy/tokenizer" / name) == digest
    inputs = {}
    for stage in records(meta):
        for kind, data in stage["data"].items():
            for name, digest in data.items():
                directory = root / "inputs/data" / (name if kind == "pretrain" else f"sft/{name}")
                manifest = read(directory / "manifest.json")
                assert manifest["fingerprint"] == digest and manifest["data_flops"] == 0
                if kind == "sft":
                    inputs[name] = {f: sha(directory / f) for f in ("manifest.json", "train.jsonl", "val.jsonl")}
    archived_eval = read(PACKAGE / "evaluation.json")
    assert archived_eval["summary"]["num_problems"] == 638 and archived_eval["suite"] == "data/val"
    source = Path("runs/experiment-split2-t50.sh").read_text()
    marker = "export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONHASHSEED=0"
    assert source.count(marker) == 1
    suffix = marker + source.split(marker, 1)[1]
    assert all(token not in suffix for token in ("scripts.base_train", "scripts.tok_train", "scripts.prepare_data"))
    (root / "sft-only.sh").write_text(suffix)
    differences = {}
    for path in ("scripts/chat_sft.py", "scripts/base_train.py", "scripts/evaluate.py", "nanochat/gpt.py", "nanochat/optim.py",
                 "nanochat/inference.py", "nanochat/tokenizer.py", "tasks/registry.py", "data/val/code_val.jsonl",
                 "data/val/math_val.jsonl"):
        here, old = sha(Path(path)), sha(FROZEN / path)
        if here != old:
            differences[path] = {"runner": here, "w52": old}
    write(root / "inputs.json", dict(base_sha256=base_digest, base_ledger=base_records, reference=ref,
                                    sft_data=inputs, source_differences=differences, reference_eval=archived_eval))
    print(f"Verified 5 checkpoint hashes, base, tokenizer, catalog manifests, official receipt, and {FLOPS:,} exact FLOPs.")
    print("Trainer/evaluator snapshot differences:", ", ".join(differences))


def weight_difference(current, reference):
    import torch

    x, y = [torch.load(p, map_location="cpu", weights_only=True, mmap=True) for p in (current, reference)]
    assert x.keys() == y.keys()
    different = (name for name in x if not torch.equal(x[name], y[name]))
    different = list(different)
    if not different:
        return dict(tensors=len(x), differing=0, max_abs=0, relative_l2=0)
    squared, denom, maximum = 0.0, 0.0, 0.0
    for name in x:
        assert x[name].shape == y[name].shape and x[name].dtype == y[name].dtype
        for a, b in zip(x[name].flatten().split(1_048_576), y[name].flatten().split(1_048_576), strict=True):
            a, b = a.double(), b.double()
            delta = a - b
            maximum = max(maximum, float(delta.abs().max()))
            squared += float(delta.dot(delta))
            denom += float(b.dot(b))
    return dict(tensors=len(x), differing=len(different), max_abs=maximum, relative_l2=(squared / denom) ** 0.5)


def loss_rows(path):
    pattern = re.compile(r"step (\d+) .*?loss: ([0-9.]+)")
    return [(int(a), float(b)) for a, b in pattern.findall(path.read_text())]


def verify(root, rep):
    frozen = read(root / "inputs.json")
    out = root / f"rerun-{rep}"
    all_results = {}
    new_log = loss_rows(out / "sft.log")
    cursor = 0
    for name, step, tag, expected in STAGES:
        path = out / "nanochat/chatsft_checkpoints" / tag / f"model_{step:06}.pt"
        current = sha(path)
        reference = archived(name, step)
        delta = weight_difference(path, reference)
        info = dict(sha256=current, reference_sha256=expected, bytes_equal=current == expected, **delta)
        if name != "soup":
            run = loss_rows(W52 / f"{name}.log")
            replay = new_log[cursor:cursor + step]
            cursor += step
            assert len(run) == len(replay) == step and [i for i, _ in replay] == list(range(1, step + 1))
            info["first_logged_loss_delta"] = next(((a, old, new) for (a, old), (b, new) in zip(run, replay, strict=True)
                                                   if a == b and old != new), None)
            assert records(read(metadata(path)))[:1] == frozen["base_ledger"]
            original = read(W52 / name / "rank-0.json")
            observed = read(out / "nanochat" / f"{tag}-runtime/rank-0.json")
            keys = ("mode", "gpu", "capability", "python", "torch", "torch_git", "cuda", "packages", "compute_dtype",
                    "deterministic", "deterministic_warn_only", "math_sdp", "fa3", "flash_sdp", "efficient_sdp", "cudnn_sdp")
            info["runtime_differences"] = {k: [original[k], observed[k]] for k in keys if original[k] != observed[k]}
            info["nodes"] = [original["node"], observed["node"]]
        else:
            verify_chain(path, frozen["base_ledger"])
            packaged = out / "submission/policy/model_000000.pt"
            assert sha(packaged) == current
            verify_chain(packaged, frozen["base_ledger"])
        all_results[name] = info
    assert cursor == len(new_log)
    package_data = read(out / "submission/data_manifest.json")
    assert len(package_data["sources"]) == 7 and not package_data["problems"]
    receipt = read(out / "evaluation.json")
    assert receipt["config"] == frozen["reference_eval"]["config"]
    assert receipt["summary"]["num_problems"] == 638 and receipt["suite"] == "data/val"
    assert receipt["budget"]["rl_flops"] == receipt["budget"]["data_flops"] == 0
    assert abs(receipt["budget"]["total_flops"] - FLOPS) <= 1024
    write(out / "verification.json", dict(stages=all_results, evaluation=receipt, ledger_exact=FLOPS))


def collect(root):
    frozen = read(root / "inputs.json")
    print("# W59 independent SFT reproducibility receipts\n")
    for rep in ("a", "b"):
        out = root / f"rerun-{rep}"
        if not (out / "done").exists():
            print(f"## Rerun {rep.upper()} pending\n")
            continue
        result = read(out / "verification.json")
        print(f"## Rerun {rep.upper()}\n")
        print("| Stage | Archived SHA-256 | Rerun SHA-256 | Bitwise | Differing tensors | Max abs | Relative L2 | First logged loss difference |")
        print("|---|---|---|---|---:|---:|---:|---|")
        for stage, row in result["stages"].items():
            print(f"| {stage} | `{row['reference_sha256']}` | `{row['sha256']}` | {row['bytes_equal']} | "
                  f"{row['differing']} | {row['max_abs']:.8g} | {row['relative_l2']:.8g} | "
                  f"{row.get('first_logged_loss_delta') or '—'} |")
        values = result["evaluation"]["summary"]
        print(f"\nOfficial packaged evaluation overall {values['final_score']:.4%}. "
              + ", ".join(f"{s} {values['subsets'][s]['accuracy']:.2%}" for s in SUBSETS) + ".\n")
        print(f"Strict ledger {result['ledger_exact']:,} FLOPs.\n")
        print("Runtime comparisons:")
        for stage, row in result["stages"].items():
            if "nodes" in row:
                print(f"- {stage} nodes {row['nodes']}. Runtime field differences {row['runtime_differences']}.")
        first = next((name for name, row in result["stages"].items() if row["differing"]), "none")
        print(f"\nFirst tensor divergence versus archive: {first}.\n")
    print("Changed source files relative to W52 frozen runtime: " + ", ".join(frozen["source_differences"]))
    a, b = [root / f"rerun-{rep}/verification.json" for rep in ("a", "b")]
    if a.is_file() and b.is_file():
        print("\nBetween-rerun byte matches:")
        for stage, row in read(a)["stages"].items():
            print(f"- {stage} {row['sha256'] == read(b)['stages'][stage]['sha256']}")


if __name__ == "__main__":
    path, action, *args = sys.argv[1:]
    {"prepare": prepare, "verify": verify, "collect": collect}[action](Path(path), *args)
