"""Verify the training exposures and compare paired validation results."""

import json
import math
from pathlib import Path
import sys

import numpy as np

from curriculum_train import phases_for, SOURCES, STEPS, MICROBATCHES_PER_UPDATE
from pairing import paired_interval, predictions


ARMS = ("front", "late", "mixed", "best")
PHASES = ("base", "sft")
DRAWS = 20_000
SEED = 42


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def audit_exposure(root):
    exposures = {}
    by_rank = {}
    for arm in ARMS[:2]:
        audits = [read(root / arm / f"exposure-rank{rank}.json") for rank in range(4)]
        expected_phases = [{"updates": total, "microbatches": {"fineweb": 4 * (total - math_steps),
                                                            "finemath": 4 * math_steps}}
                           for total, math_steps in phases_for(arm)]
        for rank, row in enumerate(audits):
            assert row["rank"] == rank and row["arm"] == arm
            assert (row["world_size"], row["steps"], row["microbatches_per_update"],
                    row["device_batch"], row["sequence_length"]) == (4, STEPS, MICROBATCHES_PER_UPDATE, 32, 1024)
            assert [{"updates": r["updates"], "microbatches": r["microbatches"]} for r in row["phase_exposure"]] == expected_phases
            for source in SOURCES:
                assert row["microbatches"][source] == sum(p["microbatches"][source] for p in row["phase_exposure"])
                assert row["microbatches"][source] * 32_768 == row["target_positions"][source]
                assert row["target_positions"][source] == sum(p["target_positions"][source] for p in row["phase_exposure"])
        exposures[arm] = {source: sum(row["target_positions"][source] for row in audits) for source in SOURCES}
        by_rank[arm] = audits

    mismatched_rank_sources = []
    count_deltas = []
    for front, late in zip(by_rank["front"], by_rank["late"]):
        for source in SOURCES:
            count_delta = front["target_positions"][source] - late["target_positions"][source]
            count_deltas.append({"rank": front["rank"], "source": source, "front_minus_late": count_delta})
            digest_match = front["packed_input_target_sha256"][source] == late["packed_input_target_sha256"][source]
            if not digest_match:
                mismatched_rank_sources.append({"rank": front["rank"], "source": source})
    return {"target_positions": exposures, "rank_source_target_deltas": count_deltas,
            "mismatched_rank_source_digests": mismatched_rank_sources,
            "exact_packed_stream_match": not mismatched_rank_sources and all(d["front_minus_late"] == 0 for d in count_deltas),
            "audits": by_rank}


def bpb_difference(front, late, rng):
    assert front["ordered_token_digests_by_rank"] == late["ordered_token_digests_by_rank"]
    assert front["bytes_by_global_batch"] == late["bytes_by_global_batch"]
    sizes = np.asarray(front["bytes_by_global_batch"])
    differences = np.asarray(front["nats_by_global_batch"]) - np.asarray(late["nats_by_global_batch"])
    assert sizes.shape == differences.shape == (80,)
    block_nats = differences.reshape(10, 8).sum(axis=1)
    block_bytes = sizes.reshape(10, 8).sum(axis=1)
    draws = rng.integers(0, 10, size=(DRAWS, 10))
    distribution = block_nats[draws].sum(axis=1) / (math.log(2) * block_bytes[draws].sum(axis=1))
    estimate = differences.sum() / (math.log(2) * sizes.sum())
    assert math.isclose(estimate, front["fineweb_heldout_bpb"] - late["fineweb_heldout_bpb"], abs_tol=1e-12)
    return {"delta": float(estimate), "ci95": np.quantile(distribution, [0.025, 0.975]).tolist()}


def analyze(root):
    reference = read(root / "mixed/sft.evaluation.json")
    rng = np.random.default_rng(SEED)
    exposure = audit_exposure(root)
    scores = {}
    items = {}
    bpb = {}
    for arm in ARMS:
        bpb_file = "base.bpb-0.25.json" if arm == "best" else "fineweb-bpb.json"
        bpb[arm] = read(root / arm / bpb_file)
        scores[arm] = {}
        for phase in PHASES:
            evaluation = read(root / arm / f"{phase}.evaluation.json")
            ledger = read(root / arm / f"{phase}.ledger.json")
            assert evaluation["summary"]["num_problems"] == 638
            assert evaluation["config"] == reference["config"] and evaluation["suite"] == reference["suite"]
            assert ledger["train_flops"] == evaluation["budget"]["total_flops"]
            if arm in ARMS[:2] and phase == "base":
                assert ledger["train_flops"] <= 9.968570500739236e17
            scores[arm][phase] = {"summary": evaluation["summary"], "ledger": ledger}
            items[arm, phase] = predictions(root / arm / f"{phase}.predictions.jsonl")

    assert scores["best"]["sft"]["summary"]["final_score"] == 0.11705062794348507
    differences = {}
    for left, right in (("front", "late"), ("front", "mixed"), ("late", "mixed"), ("front", "best"), ("late", "best")):
        result = {}
        for phase in PHASES:
            interval = paired_interval(items[left, phase], items[right, phase], rng, DRAWS)
            value = scores[left][phase]["summary"]["final_score"] - scores[right][phase]["summary"]["final_score"]
            assert math.isclose(interval["delta"], value, abs_tol=1e-12)
            result[phase] = interval
        differences[f"{left} - {right}"] = result
    return {"scores": scores, "fineweb_bpb": bpb, "official_score_differences": differences,
            "front_minus_late_fineweb_bpb": bpb_difference(bpb["front"], bpb["late"], rng),
            "exposure": exposure, "bootstrap": {"draws": DRAWS, "seed": SEED, "fineweb_block_batches": 8}}


def interval(result, multiplier, decimals):
    lo, hi = result["ci95"]
    return f"{result['delta'] * multiplier:+.{decimals}f} [{lo * multiplier:+.{decimals}f}, {hi * multiplier:+.{decimals}f}]"


def report(root, result):
    lines = ["# CS-433 FineMath curriculum results", "",
             "Each curriculum uses 1,474 FineWeb updates and 983 FineMath updates. The high-FineMath block contains 737 of 1,228 "
             "updates from FineMath and the low-FineMath block contains 246 of 1,229. The arms swap the two block schedules while "
             "preserving the order of the packed batches within each source.", ""]
    exposure = result["exposure"]
    if exposure["exact_packed_stream_match"]:
        positions = exposure["target_positions"]["front"]
        lines.append(f"All eight rank-by-source packed input/target digests matched across the two arms. Each model consumed "
                     f"{positions['fineweb']:,} FineWeb and {positions['finemath']:,} FineMath target positions. "
                     "The exposure difference was zero for each rank and source.")
    else:
        lines.append("Exposure verification detected a difference. `comparison.json` records the mismatched rank/source "
                     "digests and count differences. The score contrast combines ordering and exposure differences.")
    job = (root / "train-job-id").read_text().strip()
    lines.extend(["", "| Arm | Official base | Official fixed SFT | Shared FineWeb base BPB | Job |",
                  "|---|---:|---:|---:|---|"])
    labels = ("Front-loaded FineMath", "Late-loaded FineMath", "Historical mixed 60/40", "Historical 11.7051% best")
    for arm, label, task in zip(ARMS, labels, (f"{job}_0", f"{job}_1", "5225114_0", "5225395_1")):
        scores = result["scores"][arm]
        base, sft = (scores[phase]["summary"]["final_score"] for phase in PHASES)
        bpb = result["fineweb_bpb"][arm]["fineweb_heldout_bpb"]
        lines.append(f"| {label} | {base:.4%} | {sft:.4%} | {bpb:.6f} | `{task}` |")
    lines.extend(["", "| Contrast | Base pp (paired 95% CI) | Fixed-SFT pp (paired 95% CI) |", "|---|---:|---:|"])
    for name, contrast in result["official_score_differences"].items():
        lines.append(f"| {name} | {interval(contrast['base'], 100, 3)} | {interval(contrast['sft'], 100, 3)} |")
    bpb_diff = interval(result["front_minus_late_fineweb_bpb"], 1, 6)
    lines.extend(["", f"Front minus late on shared FineWeb BPB was {bpb_diff} (paired 95% interval, lower BPB is better). "
                  "The BPB interval resamples ten contiguous blocks of eight batches from the identical 10,485,760-position sample. "
                  "The score intervals pair the same item within each of the four equally weighted official validation subsets. "
                  "Both use 20,000 replicates and condition on the trained models. Training-seed variability remains unmeasured.", "",
                  "The archived 60/40 model packs a continuously mixed document stream. The historical best also uses CodeParrot "
                  "and a different cooldown ratio. Both supply context for the two curricula.", "",
                  "Each new model ledger records `9.968570500739236e17` pretraining FLOPs and `5.964102008989286e16` SFT FLOPs, "
                  "for `1.0564980701638164e18` training FLOPs. The warmup and cooldown continued across the source-schedule boundary.", "",
                  f"The new base models and all four rank optimizer shards per arm are under `{root.parent}/<arm>/base_checkpoints/d12/`. "
                  "The compact evidence archive includes the per-rank stream audits, full per-item predictions, stage ledgers, and Slurm receipts."])
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    result = analyze(root)
    (root / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    document = report(root, result)
    (root / "RESULTS.md").write_text(document, encoding="utf-8")
    print(document, end="")
