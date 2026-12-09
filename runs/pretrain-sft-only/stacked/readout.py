"""Verify the stacked W39 lineages and report matched SFT-only comparisons."""

from pathlib import Path
import sys

from combo_reference import SEEDS, SUBSETS, compare, read, run_stats
from report import LABELS, prediction, strict_settings
from verify import BUDGET, FINAL, PARENT, PARENT_CAP, SFT_POSITIONS, STEPS, TAIL, base, verify_sft


STACKED_SHAPE = (256, 24, 384)
TAIL_STEPS = (25, 50, 75, 100)


def preflight(root, mix, horizon, seq, micro, batch):
    expected = read(root / "preflight.json")
    assert (mix, int(horizon)) == (PARENT, PARENT_CAP)
    assert tuple(map(int, (seq, micro, batch))) == STACKED_SHAPE
    seq, micro, batch = STACKED_SHAPE
    assert seq * micro == 6144 and seq * batch == SFT_POSITIONS and batch % micro == 0
    assert expected["parent_stop_cap"] == PARENT_CAP
    for step in TAIL_STEPS:
        total = expected["pretrain_flops"] + (PARENT_CAP + step) * expected["sft_flops_per_update"]
        assert total <= BUDGET
        print(f"Stacked tail {step}: {total:,} projected training FLOPs")
    assert total == expected["training_flops_at_cap"]


def checkpoint(root, arm, tag, step):
    directory = root / arm / "nanochat/chatsft_checkpoints" / tag
    assert (directory / f"model_{step:06}.pt").stat().st_size > 0
    meta = read(directory / f"meta_{step:06}.json")
    assert meta["step"] == step
    assert meta["compute_ledger"]["stages"][-1]["model_tag"] == tag
    return meta


def stacked_parent(root, arm, seed):
    expected = read(root / "preflight.json")
    previous = read(root / arm / "base.json")["compute_ledger"]
    tag = f"stacked-parent-s{seed}"
    meta = checkpoint(root, arm, tag, PARENT_CAP)
    assert meta["model_config"] == expected["model_config"]
    assert (meta["max_seq_len"], meta["device_batch_size"], meta["batch_size"]) == STACKED_SHAPE
    assert meta["total_batch_size"] == SFT_POSITIONS
    args = meta["user_config"]
    assert (args["num_iterations"], args["stop_after"], args["load_optimizer"]) == (PARENT_CAP, PARENT_CAP, 0)
    assert (args["init_lr_frac"], args["warmdown_ratio"], args["final_lr_frac"]) == (0.8, 0.5, 0.0)
    ledger = meta["compute_ledger"]
    stage = ledger["stages"][-1]
    assert ledger["stages"][:-1] == previous["stages"]
    assert (stage["stage"], stage["step"], stage["tokens"]) == ("sft", PARENT_CAP, PARENT_CAP * SFT_POSITIONS)
    assert stage["parent"] == f"base:{arm}:{STEPS}"
    assert (stage["mixture"], stage["data"]["sft"]) == (PARENT, expected["sft"])
    assert stage["flops"] == PARENT_CAP * expected["sft_flops_per_update"]
    assert ledger["train_flops"] == previous["train_flops"] + stage["flops"]
    assert ledger["train_flops"] + 100 * expected["sft_flops_per_update"] <= BUDGET
    return ledger


def load(root, arm, config):
    expected = read(root / "preflight.json")
    stacked = root / "stacked"
    results = stacked / arm / "results"
    assert base(root, arm) == read(root / arm / "base.json")
    runs = {step: [] for step in TAIL_STEPS}
    settings = []
    for seed in SEEDS:
        settings.append(strict_settings(stacked, arm, seed))
        parent = stacked_parent(root, arm, seed)
        tail = f"stacked-tail-s{seed}"
        for step in TAIL_STEPS:
            meta = checkpoint(root, arm, tail, step)
            ledger = verify_sft(meta, parent, expected, TAIL, expected["tail_data"],
                                f"sft:stacked-parent-s{seed}:{PARENT_CAP}", 150, 100, 0.4)
            rates = meta["user_config"]
            assert [rates[key] for key in ("embedding_lr", "unembedding_lr", "matrix_lr")] == [0.3, 0.008, 0.02]
            result = prediction(results / f"{tail}-{step}", config, ledger)
            assert result[0]["model"] == f"sft:{tail}:{step}"
            assert result[0]["budget"]["data_flops"] == result[0]["budget"]["rl_flops"] == 0
            runs[step].append(result)
    return runs, settings


def report(root):
    config = read(FINAL / "results/t-s1-75.json")["config"]
    res = {}
    settings = {}
    print("Tail 25 is the submission-aligned endpoint. Tail 75 also preserves W39's prespecified comparison.\n")
    print("| Base | Tail update | SFT-1 / SFT-2 / SFT-42 | Mean | Arithmetic | GSM8K Easy | Python Math | MBPP Easy |")
    print("|---|---:|---|---:|---:|---:|---:|---:|")
    for arm, label in LABELS.items():
        out = root / "stacked" / arm
        if not (out / "sft-job-id").is_file():
            continue
        if not all((out / "results" / f"completed-{seed}").is_file() for seed in SEEDS):
            print(f"| {label} | — | Pending | — | — | — | — | — |")
            continue
        res[arm], settings[arm] = load(root, arm, config)
        for step, runs in res[arm].items():
            stats = run_stats(runs)
            scores = " / ".join(f"{score:.2f}%" for score in stats["seed_scores_pct"])
            subsets = " | ".join(f'{stats["means"][name]:.2f}%' for name in SUBSETS)
            print(f'| {label} | {step} | {scores} | {stats["mean_pct"]:.2f}% | {subsets} |')
    print("\n## Paired stacked scores by pretraining contrast\n")
    print("| Candidate | Comparator | Tail | Δ (pp) | Item 95% CI (pp) | SFT seed 95% CI (pp) | Arithmetic Δ | GSM8K Easy Δ | Python Math Δ | MBPP Easy Δ |")
    print("|---|---|---:|---:|---|---|---:|---:|---:|---:|")
    for seed in (42, 123):
        for candidate, reference in (("retain", "control"), ("targeted", "control"), ("targeted", "retain")):
            arm, control = f"{candidate}-s{seed}", f"{reference}-s{seed}"
            if arm not in res or control not in res:
                continue
            assert settings[arm] == settings[control]
            for step in TAIL_STEPS:
                result = compare(res[arm][step], res[control][step])
                intervals = " | ".join(f"[{low:+.2f}, {high:+.2f}]" for low, high in
                                       (result["item_ci_pp"], result["seed_ci_pp"]))
                left, right = (run_stats(res[tag][step])["means"] for tag in (arm, control))
                deltas = " | ".join(f"{left[name] - right[name]:+.2f}" for name in SUBSETS)
                print(f'| {LABELS[arm]} | {LABELS[control]} | {step} | {result["mean_pp"]:+.2f} | {intervals} | {deltas} |')
    print("\n## Validation-selected stacked peaks\n")
    for arm, checkpoints in res.items():
        score, step = max((run_stats(runs)["mean_pct"], step) for step, runs in checkpoints.items())
        print(f"- {LABELS[arm]} reached {score:.2f}% at tail {step}.")


if __name__ == "__main__":
    action, root_arg, *args = sys.argv[1:]
    root = Path(root_arg)
    {"preflight": preflight, "parent": stacked_parent, "report": report}[action](root, *args)
