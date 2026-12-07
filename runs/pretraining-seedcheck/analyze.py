"""Compare substitution effects at two initialization seeds on identical validation items."""

import json
import math
from pathlib import Path
import sys

import numpy as np

from historical_analysis import DRAWS, SEED, SUBSETS, estimate, format_interval, load_predictions, read_json


ARMS = {
    "control": (42, "100/0/0"),
    "historical-60-40-0": (42, "60/40/0"),
    "100-0-0": (123, "100/0/0"),
    "60-40-0": (123, "60/40/0"),
}
HISTORICAL_PAIR, NEW_PAIR = tuple(ARMS)[:2], tuple(ARMS)[2:]
CONTRASTS = {
    "Seed 42": (-1, 1, 0, 0),
    "Seed 123": (0, 0, -1, 1),
    "Seed 123 minus seed 42": (1, -1, -1, 1),
}


def verify_initialization(root):
    audits = {}
    for arm in NEW_PAIR:
        audits[arm] = []
        for rank in range(4):
            initial = read_json(root / arm / f"initial-rank{rank}.json")
            audit = read_json(root / arm / f"first-update-rank{rank}.json")
            assert {k: v for k, v in audit.items() if k != "first_update_parameters"} == initial
            assert audit["rank"] == rank and audit["init_seed"] == ARMS[arm][0]
            assert audit["reference_init_seed"] == 42
            assert audit["embedding_dtype_before_init"] == "torch.float32"
            assert audit["initial_parameters"] == audit["first_forward_parameters"]
            assert len({audit[key] for key in ("seed42_parameters", "initial_parameters", "first_update_parameters")}) == 3
            assert audit["reference_post_init_rng"] == audit["restored_post_init_rng"]
            audits[arm].append(audit)
    rows = [audit for arm in NEW_PAIR for audit in audits[arm]]
    for key in ("initial_parameters", "seed42_parameters", "reference_post_init_rng"):
        assert len({audit[key] for audit in rows}) == 1, key
    for arm in NEW_PAIR:
        assert len({audit["first_update_parameters"] for audit in audits[arm]}) == 1, arm
    return audits


def analyze(root):
    inputs = read_json(root / "fingerprints.json")
    reference = read_json(root / "control/sft.evaluation.json")
    historical_comparison = read_json(root / "historical-comparison.json")
    audits = verify_initialization(root)
    arms = {}
    predictions = {phase: {} for phase in ("base", "sft")}
    for arm, (seed, ratio) in ARMS.items():
        path = root / arm
        meta = read_json(path / "base.metadata.json")
        sft_meta = read_json(path / "sft.metadata.json")
        bpb = read_json(path / "fineweb-bpb.json")
        mixture = {"fineweb": 1} if ratio == "100/0/0" else {"fineweb": 0.6, "finemath": 0.4}
        assert meta["mixture"] == mixture
        assert meta["user_config"].get("init_seed", 42) == seed
        assert bpb["fingerprint"] == inputs["pretrain"]["fineweb"]
        assert tuple(bpb[key] for key in ("world_size", "device_batch_size", "seq_len", "eval_steps",
                                          "eval_token_positions")) == (4, 32, 1024, 80, 10_485_760)
        assert math.isfinite(bpb["fineweb_heldout_bpb"])
        entry = {"initialization_seed": seed, "mixture": ratio, "fineweb_bpb": bpb["fineweb_heldout_bpb"],
                 "base_metadata": meta, "sft_metadata": sft_meta}
        for phase in predictions:
            evaluation = read_json(path / f"{phase}.evaluation.json")
            ledger = read_json(path / f"{phase}.ledger.json")
            assert evaluation["config"] == reference["config"] and evaluation["suite"] == reference["suite"] == "data/val"
            assert evaluation["summary"]["num_problems"] == 638
            assert evaluation["budget"]["total_flops"] == ledger["train_flops"]
            stages = ledger["stages"]
            assert len(stages) == (1 if phase == "base" else 2)
            assert (stages[0]["step"], stages[0]["tokens"]) == (2457, 1_288_175_616)
            assert math.isclose(stages[0]["flops"], 9.968570500739236e17, rel_tol=1e-12)
            assert stages[0]["data"]["pretrain"] == {name: inputs["pretrain"][name] for name in mixture}
            if phase == "sft":
                assert stages[:1] == entry["base"]["ledger"]["stages"]
                sft = stages[1]
                assert (sft["step"], sft["tokens"]) == (147, 77_070_336)
                assert math.isclose(sft["flops"], 5.964102008989286e16, rel_tol=1e-12)
                assert sft["data"]["sft"] == inputs["sft"]
            predictions[phase][arm] = load_predictions(path / f"{phase}.predictions.jsonl")
            entry[phase] = {"summary": evaluation["summary"], "ledger": ledger}
        arms[arm] = entry

    for historical, new in zip(HISTORICAL_PAIR, NEW_PAIR):
        old, current = arms[historical], arms[new]
        assert old["base_metadata"]["dataloader_state_dict"] == current["base_metadata"]["dataloader_state_dict"]
        old_args = old["base_metadata"]["user_config"]
        new_args = current["base_metadata"]["user_config"]
        assert {k: v for k, v in old_args.items() if k != "mixture"} == {
            k: v for k, v in new_args.items() if k not in {"mixture", "init_seed"}
        }
        assert old["sft_metadata"]["user_config"] == current["sft_metadata"]["user_config"]

    rng = np.random.default_rng(SEED)
    effects = {}
    for phase, by_arm in predictions.items():
        keys = by_arm[HISTORICAL_PAIR[0]].keys()
        assert all(items.keys() == keys for items in by_arm.values())
        matrices = [np.array([[by_arm[arm][key] for arm in ARMS] for key in sorted(keys) if key[:2] == subset])
                    for subset in SUBSETS]
        official = [arm[phase]["summary"]["final_score"] for arm in arms.values()]
        assert np.allclose(official, np.stack([matrix.mean(axis=0) for matrix in matrices]).mean(axis=0),
                           rtol=0, atol=1e-12)
        effects[phase] = {label: estimate(matrices, contrast, rng) for label, contrast in CONTRASTS.items()}
    published = historical_comparison["score_effects"]["sft"]["FineMath at 0% CodeParrot"]
    assert math.isclose(effects["sft"]["Seed 42"]["estimate"], published["estimate"], abs_tol=1e-12)
    assert round(published["estimate"] * 100, 2) == 1.68
    bpb_differences = {f"Seed {arms[control]['initialization_seed']}":
                       arms[replacement]["fineweb_bpb"] - arms[control]["fineweb_bpb"]
                       for control, replacement in (HISTORICAL_PAIR, NEW_PAIR)}
    return {"arm_order": list(ARMS), "bootstrap": {"draws": DRAWS, "resample_seed": SEED},
            "initialization_audits": audits, "arms": arms, "effects": effects, "published_seed42_sft": published,
            "fineweb_bpb_differences": bpb_differences}


def write_report(root, result):
    job = (root / "train-job-id").read_text().strip()
    jobs = ("5184157_147 and 5221211_2", "5225114_0", f"{job}_0", f"{job}_1")
    lines = [
        "# FineMath substitution at two initialization seeds", "",
        "Each seed compares 100% FineWeb with 60% FineWeb and 40% FineMath. Each arm used d12, 2,457 "
        "pretraining steps (9.968570500739236e17 FLOPs), and an identical 147-step optimizer-warm-start "
        "SFT diagnostic (5.964102008989286e16 FLOPs). The pretraining batch was 512 sequences of "
        "1,024 tokens, distributed over four L40S GPUs. The official suite scored 638 problems with "
        "greedy decoding and equal weight per subset.", "",
        "| Initialization seed | FineWeb / FineMath / CodeParrot | Base | Fixed SFT | Shared FineWeb BPB | Slurm tasks |",
        "|---:|---|---:|---:|---:|---|",
    ]
    for arm, receipt in zip(result["arms"].values(), jobs):
        base = arm["base"]["summary"]["final_score"]
        sft = arm["sft"]["summary"]["final_score"]
        lines.append(f"| {arm['initialization_seed']} | {arm['mixture']} | {base:.4%} | {sft:.4%} | "
                     f"{arm['fineweb_bpb']:.6f} | {receipt} |")
    lines += ["", "| Paired contrast | Base pp (95% item CI) | Fixed SFT pp (95% item CI) | Shared FineWeb BPB difference |",
              "|---|---:|---:|---:|"]
    effects = result["effects"]
    for label in CONTRASTS:
        bpb = result["fineweb_bpb_differences"].get(label)
        bpb_cell = f"{bpb:+.6f}" if bpb is not None else "—"
        lines.append(f"| {label} | {format_interval(effects['base'][label])} | "
                     f"{format_interval(effects['sft'][label])} | {bpb_cell} |")

    new_sft = effects["sft"]["Seed 123"]
    next_effect = new_sft["estimate"]
    direction = ("was positive at both seeds" if next_effect > 0 else
                 "was zero at seed 123" if next_effect == 0 else "changed sign at seed 123")
    interval = "includes zero" if new_sft["ci95"][0] <= 0 <= new_sft["ci95"][1] else "excludes zero"
    audit = result["initialization_audits"][NEW_PAIR[0]][0]
    lines += [
        "", f"The observed fixed-SFT effect {direction}. The seed-123 fixed-SFT item interval {interval}. "
        "For comparison, the original seed-42 factorial report gave a fixed-SFT contrast of "
        f"{format_interval(result['published_seed42_sft'])} pp under the same resampling method. "
        "The table recalculates the intervals using 20,000 paired bootstrap "
        "draws within the four official subsets. The between-seed contrast resamples each item jointly "
        "across all four checkpoints. These intervals quantify item uncertainty conditional on the "
        "checkpoints. Two training-seed pairs cannot establish a population-level effect or reliably "
        "estimate training-seed variance. The shared FineWeb BPB contrasts are point estimates.", "",
        "The seed-123 parameter digest was identical across the two arms and all eight ranks. The "
        "same-device seed-42 reference digest was generated at startup by the original initialization "
        "code. Every rank checked the seed-123 digest immediately before the first training forward pass "
        "and recorded a changed digest after the first optimizer update.", "",
        f"- Seed 42 reference SHA-256 `{audit['seed42_parameters']}`",
        f"- Seed 123 SHA-256 `{audit['initial_parameters']}`", "",
        "The override restored the same CPU and rank-local CUDA RNG states that the original initializer "
        "left behind. SFT ran in its own process with the original seed 42, the same data and order, and "
        "the four optimizer shards from its own pretraining arm. The pretraining input streams use a "
        "deterministic source schedule and each arm matched its historical counterpart's saved "
        "dataloader state. The recipe keeps the existing GPU kernel determinism settings.", "",
        f"New artifacts are under `{root.parent}`. The runner preserves the ledgers, input fingerprints, "
        "per-item predictions, initialization audits, Slurm receipts, and checkpoint checksums.", "",
    ]
    (root / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    result = analyze(root)
    (root / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    write_report(root, result)
