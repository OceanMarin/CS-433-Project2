"""Validate official seed and checkpoint evaluations and measure score dispersion."""

import math
from pathlib import Path
from statistics import NormalDist, mean, stdev
import sys

import numpy as np


def main(root, original, marin):
    # Reuse the original experiment's receipt parser and paired bootstrap.
    sys.path.insert(0, str(original / "runner"))
    from report import interval_text, paired
    from verify import BUDGET, CAP, PER_TOKEN, POSITIONS, RECIPE, SUBSETS, predictions, read

    old_results = original / "nanochat/results"
    original_eval = read(old_results / "pre6977_sft417.json")
    original_outcome = predictions(old_results / "pre6977_sft417_outputs.jsonl")
    preflight = read(original / "budget-preflight.json")
    parent = read(root / "nanochat/base_checkpoints/pre6977_sft417/meta_006977.json")["compute_ledger"]["stages"][0]
    assert preflight["arms"]["pre6977_sft417"]["base_flops"] == parent["flops"]
    assert parent["flops"] + CAP * POSITIONS * PER_TOKEN <= BUDGET
    assert original_eval["config"] == read(marin / "repo/sl192.json")["config"]

    def verify(arm, model_tag, seed, expected_step=None):
        results = root / "nanochat/results"
        checkpoint = root / f"nanochat/chatsft_checkpoints/{model_tag}"
        meta_path = (checkpoint / f"meta_{expected_step:06d}.json" if expected_step is not None
                     else max(checkpoint.glob("meta_*.json")))
        meta = read(meta_path)
        step = meta["step"]
        config = meta["user_config"]
        assert (config["model_tag"], config["model_step"]) == ("pre6977_sft417", 6977)
        assert config["load_optimizer"] == 0 and config["num_iterations"] == CAP
        assert config["max_seq_len"] == meta["max_seq_len"] == 192 and config["mixture"] == RECIPE
        assert (meta["device_batch_size"], meta["batch_size"], meta["total_batch_size"]) == (32, 512, POSITIONS)
        if seed == 42:
            assert step == expected_step
        else:
            assert config["seed"] == seed and f"SFT seed: {seed}" in (root / f"{arm}.transcript.txt").read_text()
        base, sft = meta["compute_ledger"]["stages"]
        assert base == parent and sft["step"] == step and sft["stage"] == "sft"
        assert 0 < step <= CAP and sft["tokens"] == step * POSITIONS
        assert math.isclose(sft["flops"], step * POSITIONS * PER_TOKEN, rel_tol=1e-12)
        assert sft["data"]["sft"] == preflight["sft_fingerprints"]
        assert (checkpoint / f"model_{step:06d}.pt").stat().st_size > 0

        evaluation = read(results / f"{arm}.json")
        model_spec = f"sft:{model_tag}" if expected_step is None else f"sft:{model_tag}:{step}"
        assert evaluation["model"] == model_spec
        assert evaluation["suite"] == original_eval["suite"] == "data/val"
        assert evaluation["config"] == original_eval["config"]
        budget = evaluation["budget"]
        assert budget["within_budget"] and budget["rl_flops"] == 0
        assert budget["pretrain_flops"] == base["flops"] and budget["sft_flops"] == sft["flops"]
        assert budget["total_flops"] == meta["compute_ledger"]["train_flops"] <= BUDGET

        outcome = predictions(results / f"{arm}_outputs.jsonl")
        assert outcome.keys() == original_outcome.keys()
        summary = evaluation["summary"]
        counts = []
        for subset, size in SUBSETS.items():
            items = [correct for (_, name, _), correct in outcome.items() if name == subset]
            assert len(items) == size
            counts.append(sum(items))
            reported = next(value for key, value in summary["subsets"].items() if key.endswith(f"/{subset}"))
            assert reported["n"] == size and math.isclose(reported["accuracy"], counts[-1] / size)
        score = summary["final_score"]
        assert summary["num_problems"] == len(outcome)
        assert math.isclose(mean(count / size for count, size in zip(counts, SUBSETS.values())), score)
        analysis = (root / f"{arm}.analysis.txt").read_text(encoding="utf-8").split("\n\n", 1)[0].strip()
        assert all(name in analysis for name in SUBSETS)
        return step, score, counts, budget, outcome, analysis

    timeline = {step: verify(f"seed-42-step-{step}", "seed-42", 42, step) for step in (500, 600, 700, 800, 871)}
    seeds = {seed: verify(f"seed-{seed}", f"seed-{seed}", seed) for seed in (1, 2)}
    seeds[42] = timeline[871]
    mismatches = sum(original_outcome[key] != timeline[871][4][key] for key in original_outcome)
    levels = [score * 100 for _, score, *_ in seeds.values()]
    scores_by_step = [score * 100 for _, score, *_ in timeline.values()]
    pilot_sd = stdev(levels)
    delta_sd = math.sqrt(2) * pilot_sd
    normal = NormalDist()
    noise_95 = normal.inv_cdf(0.975) * delta_sd
    mde = (normal.inv_cdf(0.975) + normal.inv_cdf(0.8)) * delta_sd
    w1_secondary = read(old_results / "pre6857_sft537.json")["summary"]["final_score"]
    best_reference = max(read(marin / "ranking/ranking.json")["scores"].values())
    w1_gap = 100 * (seeds[42][1] - w1_secondary)
    reference_gap = 100 * (seeds[42][1] - best_reference)
    # With three observations, the normal-model variance interval uses chi-square with two degrees of freedom.
    sd_interval = [pilot_sd / math.sqrt(-math.log1p(-p)) for p in (0.975, 0.025)]
    rng = np.random.default_rng(42)
    job = (root / "job-id").read_text().strip()
    labels = ["Arithmetic", "GSM8K easy", "Python math", "MBPP easy"]
    counts_header = " | ".join(labels)
    lines = [
        "# sl192 SFT seed variation on the 6,977-update FineWeb base", "",
        f"The three final scores averaged **{mean(levels):.4f}%**, with sample SD **{pilot_sd:.3f} pp** "
        f"and a **{max(levels) - min(levels):.3f} pp** range. The five seed-42 checkpoints spanned "
        f"**{max(scores_by_step) - min(scores_by_step):.3f} pp**. "
        f"Under a normal approximation, this pilot implies about **{mde:.2f} pp** for 80% power with one independent run per condition.",
        "", "## Final SFT score by seed", "",
        f"| Seed | Slurm task | SFT updates | Official | {counts_header} | SFT FLOPs | Training total FLOPs |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seed, (step, score, counts, budget, _, _) in seeds.items():
        task = f"{job}_{seed - 1}" if seed != 42 else f"{job}_2 (W1 training 5229307_0)"
        accuracies = " | ".join(f"{count}/{size} ({count / size:.2%})" for count, size in zip(counts, SUBSETS.values()))
        lines.append(f"| {seed} | `{task}` | {step} | {score:.4%} | {accuracies} | {budget['sft_flops']:.16g} | {budget['total_flops']:.16g} |")
    lines += [
        "", f"The final score ranged from {min(levels):.4f}% to {max(levels):.4f}%. "
        "The two new seed arms train from the same base weights and inherited pretraining ledger of "
        f"{parent['flops']:.16g} FLOPs. Each checkpoint is within the 3.0e18 cap.",
        "", "## Seed-42 checkpoint trajectory", "",
        f"| SFT step | Official | {counts_header} | Change from previous saved step | Training total FLOPs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    previous = None
    for step, (_, score, counts, budget, _, _) in timeline.items():
        accuracies = " | ".join(f"{count}/{size} ({count / size:.2%})" for count, size in zip(counts, SUBSETS.values()))
        change = "—" if previous is None else f"{100 * (score - previous):+.3f} pp"
        lines.append(f"| {step} | {score:.4%} | {accuracies} | {change} | {budget['total_flops']:.16g} |")
        previous = score
    lines += [
        "", f"The five sampled checkpoints averaged {mean(scores_by_step):.4f}% and ranged from {min(scores_by_step):.4f}% "
        f"to {max(scores_by_step):.4f}%, with a descriptive SD of {stdev(scores_by_step):.3f} pp. "
        f"The final step gained {scores_by_step[-1] - scores_by_step[0]:+.3f} pp over step 500 and "
        f"{scores_by_step[-1] - scores_by_step[-2]:+.3f} pp over step 800. "
        "The points share one training trajectory and include changes in training duration and learning rate. "
        f"The 871-step rerun differed from the W1 evaluation on {mismatches}/638 correctness flags "
        f"and by {100 * (seeds[42][1] - original_eval['summary']['final_score']):+.3f} pp overall.",
        "", "## Subset spread and single-run sensitivity", "",
        "| Subset | Seed mean accuracy | Seed SD (pp) | Seed range (pp) | Checkpoint mean accuracy | Checkpoint range (pp) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for index, size in enumerate(SUBSETS.values()):
        values = [row[2][index] / size * 100 for row in seeds.values()]
        trajectory = [row[2][index] / size * 100 for row in timeline.values()]
        lines.append(f"| {labels[index]} | {mean(values):.2f}% | {stdev(values):.2f} | {max(values) - min(values):.2f} | "
                     f"{mean(trajectory):.2f}% | {max(trajectory) - min(trajectory):.2f} |")
    lines += [
        "", f"If two single runs have independent seed effects of equal SD, their difference has estimated SD **{delta_sd:.2f} pp**. "
        f"That gives a plug-in 95% noise scale of **±{noise_95:.2f} pp** and a two-sided 5% alpha, 80% power "
        f"minimum detectable effect of **{mde:.2f} pp**. The calculation uses three seeds on one base and a fixed validation suite. "
        f"Under the same normal model, the 95% interval for the seed SD is {sd_interval[0]:.2f} to {sd_interval[1]:.2f} pp. "
        "The estimate is specific to this base, recipe and validation suite.",
    ]
    if max(abs(w1_gap), abs(reference_gap)) < noise_95:
        lines += [
            "", f"The W1 gaps of {w1_gap:+.3f} pp against the 6,857 base and {reference_gap:+.3f} pp against the strongest "
            "~1e18 reference are both within that pilot noise scale. The lower-budget and 6,857 bases were each evaluated at a single "
            "SFT seed in these comparisons, so their seed-averaged differences remain unresolved.",
        ]
    lines += ["", "| Frozen-checkpoint comparison | Official change, pp [paired 95% interval] |", "|---|---:|"]
    for first, second in ((1, 42), (2, 42), (1, 2)):
        interval = interval_text(paired(seeds[first][4], seeds[second][4], rng))
        lines.append(f"| Seed {first} minus seed {second} | {interval} |")
    lines += [
        "", "These paired intervals resample problem IDs within the four subsets for fixed checkpoints. "
        "They measure item-level uncertainty separately from the training-seed spread.",
        "", "## Seed implementation and receipts", "",
        f"The fixed recipe uses `{RECIPE}`, a fresh optimizer, 192-token sequences, 32 sequences per microbatch, "
        "16 microbatches per update, and the 1,120-update cap. "
        "Marin’s `compute_init` sets the PyTorch and CUDA RNGs to 42, while `TaskMixture` uses a separate `random.Random(42)` shuffle. "
        "The private training entry point reseeds the torch RNGs before loading the base and uses the selected seed for the training mixture permutation. "
        "It preserves source membership, fractional slices, held-out order, original model weights and all other recipe settings. "
        "The loaded checkpoint replaces the model’s constructor weights. The changed training shuffle feeds the same deterministic best-fit packer. "
        "Seed 42 is the W1 run, evaluated again at the five explicit steps with the official evaluator and the same tokenizer. "
        "All evaluations cover the same 638 items, with four equally weighted subsets. "
        "All 23 protected source hashes matched the course baseline.",
        "", f"Kuma receipts are in `{root}`. Slurm tasks `{job}_0` and `{job}_1` train and evaluate one seed each. "
        f"Task `{job}_2` evaluates the five stored seed-42 checkpoints serially on one L40S. "
        "`job-receipts.psv` and `results.sha256` bind the outputs to the jobs and evidence files.",
        "", "## `analyze.py` output", "",
    ]
    for title, row in [(f"Final seed {seed}", row) for seed, row in seeds.items() if seed != 42] + [
        (f"Seed 42 at update {step}", row) for step, row in timeline.items()
    ]:
        lines += [f"### {title}", "", "```text", row[5], "```", ""]
    (root / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Final seeds: {levels}; seed SD={pilot_sd:.3f} pp; approximate MDE={mde:.2f} pp; seed-42 checkpoints={scores_by_step}")


if __name__ == "__main__":
    main(*(Path(arg) for arg in sys.argv[1:]))
