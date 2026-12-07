"""Estimate factorial contrasts with paired, official-subset-stratified intervals."""

from collections import Counter
import json
import math
from pathlib import Path
import sys

import numpy as np


# The two factors replace 40 percentage points of FineWeb with one catalog source each.
ARMS = ("control", "60-40-0", "60-0-40", "20-40-40")
RATIOS = ("100/0/0", "60/40/0", "60/0/40", "20/40/40")
SUBSETS = {("math", "arithmetic"): 200, ("math", "gsm8k_easy"): 147,
           ("code", "python_math"): 200, ("code", "mbpp_easy"): 91}
CONTRASTS = {
    "FineMath at 0% CodeParrot": (-1, 1, 0, 0),
    "FineMath at 40% CodeParrot": (0, 0, -1, 1),
    "CodeParrot at 0% FineMath": (-1, 0, 1, 0),
    "CodeParrot at 40% FineMath": (0, -1, 0, 1),
    "FineMath × CodeParrot interaction": (1, -1, -1, 1),
}
DRAWS = 20_000
SEED = 42


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_predictions(path):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert all(type(row["correct"]) is bool for row in rows)
    items = {(row["family"], row["subset"], row["id"]): int(row["correct"]) for row in rows}
    assert len(items) == len(rows) == 638
    assert Counter(key[:2] for key in items) == SUBSETS
    return items


def estimate(subset_matrices, contrast, rng):
    samples = np.zeros(DRAWS)
    estimate = 0.0
    for matrix in subset_matrices:
        differences = matrix @ contrast
        values, counts = np.unique(differences, return_counts=True)
        n = len(differences)
        # Resample item contrasts jointly across arms, preserving the four-arm pairing.
        resampled_counts = rng.multinomial(n, counts / n, size=DRAWS)
        samples += (resampled_counts @ values) / (len(SUBSETS) * n)
        estimate += differences.mean() / len(SUBSETS)
    return {"estimate": float(estimate), "ci95": np.quantile(samples, [0.025, 0.975]).tolist()}


def summarize(root):
    rng = np.random.default_rng(SEED)
    reference = read_json(root / "control/sft.evaluation.json")
    inputs = read_json(root / "fingerprints.json")
    arms = {}
    predictions = {phase: {} for phase in ("base", "sft")}
    for arm, ratio in zip(ARMS, RATIOS):
        result = root / arm
        base = read_json(result / "base.metadata.json")
        bpb = read_json(result / "fineweb-bpb.json")
        assert bpb["fingerprint"] == inputs["pretrain"]["fineweb"]
        assert (bpb["world_size"], bpb["device_batch_size"], bpb["seq_len"], bpb["eval_steps"],
                bpb["eval_token_positions"]) == (4, 32, 1024, 80, 10_485_760)
        assert all(math.isfinite(bpb[key]) for key in ("fineweb_heldout_bpb", "training_mixture_heldout_bpb"))
        mixture = {name: float(value) / 100 for name, value in zip(("fineweb", "finemath", "codeparrot"), ratio.split("/")) if int(value)}
        assert base["mixture"] == mixture
        source_tokens = base["dataloader_state_dict"]["tokens"]
        sample = {name: count / sum(source_tokens.values()) for name, count in source_tokens.items()}
        entry = {"ratio": ratio, "bpbs": bpb, "rank0_source_tokens_prepacking": source_tokens,
                 "rank0_source_share_prepacking": sample, "rank0_source_states": base["dataloader_state_dict"]["sources"]}
        for phase in predictions:
            evaluation = read_json(result / f"{phase}.evaluation.json")
            ledger = read_json(result / f"{phase}.ledger.json")
            assert evaluation["config"] == reference["config"] and evaluation["suite"] == reference["suite"]
            assert evaluation["summary"]["num_problems"] == 638
            assert evaluation["budget"]["total_flops"] == ledger["train_flops"]
            stage0 = ledger["stages"][0]
            assert stage0["data"]["pretrain"] == {name: inputs["pretrain"][name] for name in mixture}
            assert stage0["step"] == 2457 and stage0["tokens"] == 1_288_175_616
            assert math.isclose(stage0["flops"], 9.968570500739236e17, rel_tol=1e-12)
            if phase == "sft":
                assert ledger["stages"][:1] == entry["base"]["ledger"]["stages"]
                sft = ledger["stages"][1]
                assert sft["step"] == 147 and sft["tokens"] == 77_070_336
                assert sft["data"]["sft"] == inputs["sft"]
                assert math.isclose(sft["flops"], 5.964102008989286e16, rel_tol=1e-12)
            predictions[phase][arm] = load_predictions(result / f"{phase}.predictions.jsonl")
            entry[phase] = {"summary": evaluation["summary"], "budget": evaluation["budget"], "ledger": ledger}
        arms[arm] = entry

    effects = {}
    for phase, by_arm in predictions.items():
        keys = by_arm[ARMS[0]].keys()
        assert all(items.keys() == keys for items in by_arm.values())
        subset_matrices = [np.asarray([[by_arm[a][key] for a in ARMS] for key in sorted(keys) if key[:2] == subset])
                           for subset in SUBSETS]
        scores = np.asarray([arms[arm][phase]["summary"]["final_score"] for arm in ARMS])
        score_from_items = np.stack([matrix.mean(axis=0) for matrix in subset_matrices]).mean(axis=0)
        assert np.allclose(scores, score_from_items, rtol=0, atol=1e-12)
        effects[phase] = {}
        for label, contrast in CONTRASTS.items():
            fit = estimate(subset_matrices, contrast, rng)
            assert math.isclose(fit["estimate"], scores @ contrast, rel_tol=0, abs_tol=1e-12)
            effects[phase][label] = fit

    fw_bpbs = np.asarray([arms[arm]["bpbs"]["fineweb_heldout_bpb"] for arm in ARMS])
    bpb_effects = {label: float(fw_bpbs @ contrast) for label, contrast in CONTRASTS.items()}
    return {"analysis": {"draws": DRAWS, "seed": SEED, "method": "paired percentile bootstrap within official subsets",
                         "arm_order": list(ARMS), "contrast_weights": CONTRASTS},
            "arms": arms, "score_effects": effects, "fineweb_bpb_point_effects": bpb_effects}


def format_interval(value):
    lo, hi = value["ci95"]
    return f"{value['estimate'] * 100:+.3f} [{lo * 100:+.3f}, {hi * 100:+.3f}]"


def write_report(root, result):
    arms = result["arms"]
    job = (root / "train-job-id").read_text().strip()
    jobs = ("5184157_147 and 5221211_2", f"{job}_0", f"{job}_1", "5221211_1")
    lines = ["# CS-433 pretraining substitution results", "",
             "Each factor replaces 40 percentage points of FineWeb with the named source. All arms use the same tokenizer, "
             "2,457-step d12 pretraining recipe, and frozen 147-step optimizer-warm-start SFT diagnostic.", "",
             "| FineWeb / FineMath / CodeParrot | Official base | Official fixed SFT | Shared FineWeb BPB | Own-mixture BPB | Slurm tasks |",
             "|---|---:|---:|---:|---:|---|"]
    for arm, job_ids in zip(ARMS, jobs):
        row = arms[arm]
        base, sft = (row[phase]["summary"]["final_score"] for phase in ("base", "sft"))
        bpb = row["bpbs"]
        lines.append(f"| {row['ratio']} | {base:.4%} | {sft:.4%} | {bpb['fineweb_heldout_bpb']:.6f} | "
                     f"{bpb['training_mixture_heldout_bpb']:.6f} | {job_ids} |")
    lines.extend(["", "| Contrast | Base score pp (95% CI) | Fixed-SFT score pp (95% CI) | Shared FineWeb BPB difference |",
                  "|---|---:|---:|---:|"])
    for label in CONTRASTS:
        base, sft = (format_interval(result["score_effects"][phase][label]) for phase in ("base", "sft"))
        lines.append(f"| {label} | {base} | {sft} | {result['fineweb_bpb_point_effects'][label]:+.6f} |")
    lines.extend(["",
                  "The interaction is the joint replacement's score minus the sum of the two single replacements' scores plus the FineWeb control. "
                  "Intervals resample the same validation item jointly across all four arms within each equally weighted official subset. "
                  "The 20,000 resamples quantify item uncertainty conditional on the four trained checkpoints. Training-seed variability remains unmeasured.",
                  "", "Own-mixture BPB uses a different distribution for each arm. Shared FineWeb BPB comes from the same held-out source, 80 batches "
                  "per rank, four ranks, and 10,485,760 token positions. BPB contrasts are point estimates.",
                  "", "The verified ledger per arm records `9.968570500739236e17` pretraining FLOPs and `5.964102008989286e16` SFT FLOPs, "
                  "for `1.0564980701638164e18` training FLOPs in total. Per-item predictions, split scores, stage ledgers, and sampling snapshots "
                  "are in the runner directory.", "",
                  f"The two new arms are under `{root.parent}/<arm>/`. For each arm, `base_checkpoints/d12/` preserves `model_002457.pt`, "
                  "`meta_002457.json`, and all four `optim_002457_rank*.pt` shards. The matching SFT model is in `chatsft_checkpoints/d12/`. "
                  "The runner records checksum verification and Slurm receipts."])
    report = "\n".join(lines) + "\n"
    (root / "RESULTS.md").write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    root = Path(sys.argv[1]).resolve()
    result = summarize(root)
    (root / "comparison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    write_report(root, result)
