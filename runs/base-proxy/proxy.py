"""Score the fixed W30 battery on a batch of frozen bases or on one new base."""

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import time

import torch

from nanochat.checkpoint_manager import build_model
from nanochat.engine import Engine
from tasks.eval_suite import aggregate_scores, load_suite, score_item

from prepare import digest, write_json


@torch.inference_mode()
def bits_per_byte(model, rows, token_bytes, device):
    nats, bytes_scored = 0.0, 0
    ordered = sorted(rows, key=lambda row: len(row[0]))
    for offset in range(0, len(rows), 16):
        batch = ordered[offset:offset + 16]
        width = max(2, max(len(ids) for ids, _ in batch) - 1)
        inputs, targets = [], []
        for ids, start in batch:
            padding = [-1] * (width + 1 - len(ids))
            inputs.append(ids[:-1] + [0] * len(padding))
            targets.append([-1] * (start - 1) + ids[start:] + padding)
            bytes_scored += sum(token_bytes[token] for token in ids[start:])
        x = torch.tensor(inputs, device=device)
        y = torch.tensor(targets, device=device)
        nats += model(x, y, loss_reduction="sum").item()
    return nats / (math.log(2) * bytes_scored)


def fewshot(model, tokenizer, prompts, items):
    engine = Engine(model, tokenizer)
    by_subset = defaultdict(list)
    for item in items:
        by_subset[item["subset"]].append(item)
    records = []
    for subset, group in by_subset.items():
        limit = 24 if group[0]["family"] == "math" else 80
        group.sort(key=lambda item: len(prompts[item["id"]]))
        for offset in range(0, len(group), 64):
            batch = group[offset:offset + 64]
            batch_prompts = [prompts[item["id"]] for item in batch]
            decoded, _ = engine.generate_multi(batch_prompts, max_tokens=limit, temperature=0.0)
            for item, (tokens,) in zip(batch, decoded, strict=True):
                completion = tokenizer.decode(tokens).split("\n\nQuestion:", 1)[0]
                correct, _ = score_item(item, completion)
                records.append({
                    "id": item["id"], "family": item["family"], "subset": subset, "correct": correct,
                    "generated_tokens": len(tokens),
                })
    summary = aggregate_scores(records)
    metrics = {"fewshot_macro_pct": 100 * summary["final_score"]}
    metrics.update({f"fewshot_{name.split('/')[1]}_pct": 100 * row["accuracy"]
                    for name, row in summary["subsets"].items()})
    return metrics, records


def score(row, output, probes, tokenizer_dir, items, input_sha, device):
    start = time.monotonic()
    path = Path(row["path"])
    step_match = re.fullmatch(r"model_(\d{6})\.pt", path.name)
    if not step_match:
        raise ValueError(f"Expected a standard base weight filename: {path}")
    step = int(step_match[1])
    checksum = digest(path)
    if row.get("weights_sha256") and row["weights_sha256"] != checksum:
        raise ValueError(f"Weight hash differs from frozen inventory: {path}")
    load_path = Path(row.get("load_path", row["path"]))
    metadata = load_path.with_name(f"meta_{step:06}.json")
    if row.get("metadata_sha256") and digest(metadata) != row["metadata_sha256"]:
        raise ValueError(f"Metadata hash differs from frozen inventory: {metadata}")
    model, tokenizer, meta = build_model(load_path.parent, step, device, phase="eval", tokenizer_dir=str(tokenizer_dir))
    ledger = meta["compute_ledger"]["stages"]
    if len(ledger) != 1 or ledger[0]["stage"] != "base_train":
        raise ValueError(f"Expected a pretraining-only ledger: {path}")
    stage = ledger[0]
    assert meta["step"] == stage["step"] == step
    if "ledger_uid" in row:
        assert stage["uid"] == row["ledger_uid"]
        assert model.config.n_layer == int(row["depth"])
        assert stage["flops"] == float(row["pretrain_flops"])
    print(f"loaded {row['base_id']} d{model.config.n_layer} update {step}: {checksum}", flush=True)
    token_bytes = torch.load(tokenizer_dir / "token_bytes.pt", map_location="cpu").tolist()
    metrics = {name: bits_per_byte(model, rows, token_bytes, device)
               for name, rows in probes["teacher_forced"].items()}
    metrics["answer_macro_bpb"] = sum(metrics[f"answer_{name}_bpb"] for name in ("gsm8k", "tinygsm", "mbpp")) / 3
    metrics["general_macro_bpb"] = sum(metrics[f"general_{name}_bpb"] for name in ("fineweb", "finemath", "codeparrot")) / 3
    metrics["target_macro_bpb"] = (metrics["target_arithmetic_bpb"] + metrics["target_python_bpb"]) / 2
    generation, records = fewshot(model, tokenizer, probes["fewshot"], items)
    metrics.update(generation)
    if not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError(f"Nonfinite proxy metric for {path}")
    seconds = time.monotonic() - start
    budget_status = "SCOUTING ONLY, not submittable" if stage["flops"] > 3e18 else "base ledger <= 3e18"
    write_json(output, {"base_id": row["base_id"], "path": str(path), "weights_sha256": checksum,
                        "probe_sha256": input_sha, "ledger_uid": stage["uid"], "step": step,
                        "depth": model.config.n_layer, "pretrain_flops": stage["flops"],
                        "budget_status": budget_status, "seconds": seconds, "gpu": torch.cuda.get_device_name(),
                        "torch": str(torch.__version__), "metrics": metrics, "fewshot_items": records})
    print(f"scored {row['base_id']} in {seconds:.1f} s: {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probes", required=True, type=Path)
    parser.add_argument("--suite", required=True, type=Path)
    parser.add_argument("--tokenizer", required=True, type=Path)
    sub = parser.add_subparsers(dest="mode", required=True)
    batch = sub.add_parser("batch")
    batch.add_argument("inventory", type=Path)
    batch.add_argument("output", type=Path)
    batch.add_argument("shard", type=int, choices=(0, 1))
    single = sub.add_parser("single")
    single.add_argument("checkpoint", type=Path)
    single.add_argument("output", type=Path)
    single.add_argument("--id", required=True)
    args = parser.parse_args()

    input_sha = digest(args.probes)
    probes = json.loads(args.probes.read_text(encoding="utf-8"))
    assert digest(args.tokenizer / "tokenizer.pkl") == probes["tokenizer_sha256"]
    assert {name: digest(args.suite / name) for name in probes["suite_sha256"]} == probes["suite_sha256"]
    items = load_suite(str(args.suite))
    assert {item["id"] for item in items} == set(probes["fewshot"])
    torch.set_num_threads(1)
    torch.manual_seed(42)
    device = torch.device("cuda")
    common = probes, args.tokenizer, items, input_sha, device
    if args.mode == "single":
        args.output.parent.mkdir(parents=True, exist_ok=True)
        score({"base_id": args.id, "path": str(args.checkpoint)}, args.output, *common)
        return
    models = json.loads(args.inventory.read_text())["available"][args.shard::2]
    failed = []
    for index, row in enumerate(models):
        output = args.output / f"{args.shard}-{index:03}.json"
        if output.exists():
            prior = json.loads(output.read_text(encoding="utf-8"))
            assert prior["weights_sha256"] == row["weights_sha256"] and prior["probe_sha256"] == input_sha
            continue
        try:
            score(row, output, *common)
        except (RuntimeError, ValueError, AssertionError, OSError) as error:
            failed.append(row["base_id"])
            print(f"FAILED {row['base_id']}: {type(error).__name__}: {error}", flush=True)
        torch.cuda.empty_cache()
    if failed:
        raise SystemExit(f"{len(failed)} failed bases: {', '.join(failed)}")


if __name__ == "__main__":
    main()
