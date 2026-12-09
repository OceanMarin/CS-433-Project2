"""Plan and collect the two Magicoder doses against the W38 control."""
import json
from pathlib import Path
import sys

from combo_reference import SUBSETS, compare, evaluation, read, run_stats
from nanochat.datapipe import fingerprints
from nanochat.tokenizer import get_tokenizer
from report import BASE_MIX, SEEDS, STEPS, TAIL_MIX, verify_base, verify_checkpoint, weights
from tasks import registry

DOSES = (("low", 0.05), ("high", 0.15))
CONTROL = "w2/stack512-short"
POSITIONS = 98_304


def preflight(root, control):
    plan = read(control / "preflight.json")
    settings = plan["arms"][CONTROL]
    assert (settings["sequence"], settings["micro"], settings["batch"]) == (512, 12, 192)
    assert (settings["parent"], settings["horizon"], settings["tail"], settings["mix"]) == (1416, 1416, 100, BASE_MIX)
    assert verify_base(root, plan, "w2") == verify_base(control, plan, "w2")
    assert (control / "w2.job-id").read_text().strip() == "5244026"
    assert fingerprints(list(weights(BASE_MIX)), "sft") == plan["sft"]
    assert {key: plan["sft"][key] for key in weights(TAIL_MIX)} == plan["tail_data"]

    manifest = read(root / "nanochat/data/sft/magicoder/manifest.json")
    assert manifest["spec"] == {"registry": "magicoder"}
    assert manifest["counts"]["train"] == 37784
    assert manifest["fingerprint"] == "bd343186f6f0b3fc79b635a5477bd30f25e3c72a57829f75343e7dfcc6eb301d"
    assert fingerprints(["magicoder"], "sft") == {"magicoder": manifest["fingerprint"]}

    existing = read(control / "selection/512.json")
    tokenizer = get_tokenizer()
    end = tokenizer.encode_special("<|assistant_end|>")
    bos = tokenizer.get_bos_token_id()
    source, _ = registry.build_task("magicoder")
    selected = []
    ids_total = targets = 0
    for index in range(len(source)):
        ids, mask = tokenizer.render_conversation(source[index], max_tokens=514)
        if len(ids) <= 513 and ids[-1] == end:
            assert ids[0] == bos and bos not in ids[1:] and mask[-1]
            selected.append(index)
            ids_total += len(ids)
            targets += sum(mask)
    assert selected and targets
    (root / "selection/512.json").write_text(json.dumps({**existing, "magicoder": selected}) + "\n")

    pool_targets = sum(int(epochs) * plan["source_census"][name]["by_sequence"]["512"]["targets"]
                       for name, epochs in weights(BASE_MIX).items())
    previous = 0
    arms = {}
    for label, fraction in DOSES:
        epochs = max(1, round(fraction * pool_targets / ((1 - fraction) * targets)))
        assert epochs > previous
        previous = epochs
        arms[label] = {
            **settings, "mix": f"{BASE_MIX},magicoder:{epochs}", "epochs": epochs,
            "pool_target_share": epochs * targets / (pool_targets + epochs * targets),
            "pool_ids": {**settings["rendered_parent_tokens_lower_bound"], "magicoder": epochs * ids_total},
        }
        assert sum(arms[label]["pool_ids"].values()) > (settings["parent"] * 192 + 12 + 100) * 513
    return {**plan, "dose_arms": arms, "magicoder": {
        "fingerprint": manifest["fingerprint"], "train_rows": len(source), "whole_rows": len(selected),
        "whole_ids": ids_total, "whole_targets": targets, "control_targets": pool_targets,
    }}


def collect(root, control):
    plan = read(root / "preflight.json")
    pretrain = verify_base(root, plan, "w2")
    control_spec = plan["arms"][CONTROL]
    groups = {}
    peaks = {}
    pending = []
    doses = plan["dose_arms"]
    for name in ("control", *doses):
        control_arm = name == "control"
        settings = control_spec if control_arm else doses[name]
        recipe = plan if control_arm else {
            **plan, "sft": {**plan["sft"], "magicoder": plan["magicoder"]["fingerprint"]},
        }
        for seed in SEEDS:
            directory = (control / "runs" / f"w2-stack512-short-s{seed}" if control_arm
                         else root / "runs" / f"{name}-s{seed}")
            if not (directory / "done").is_file():
                pending.append(f"{name}/s{seed}")
                continue
            parent = verify_checkpoint(directory, "parent", 1416, pretrain, "base:w2:4737", False, recipe, settings)
            parent_targets = parent["consumed_assistant_targets"]
            if not control_arm:
                assert parent_targets["magicoder"] > 0
                print(f"- {name}/s{seed} consumed Magicoder assistant targets "
                      f"{parent_targets['magicoder']:,} ({parent_targets['magicoder'] / sum(parent_targets.values()):.2%}).")
            for step in STEPS:
                meta = verify_checkpoint(directory, "tail", step, parent["compute_ledger"],
                                         "sft:parent:1416", True, recipe, settings)
                assert "magicoder" not in meta["consumed_assistant_targets"]
                stem = directory / f"tail-{step}"
                result = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                    plan["eval_config"], meta["compute_ledger"]["train_flops"])
                assert result[0]["model"] == f"sft:tail:{step}" and result[0]["budget"]["data_flops"] == 0
                groups.setdefault((name, step), []).append(result)
    print("\nPending — " + (", ".join(pending) if pending else "none") + "\n")
    print("| Arm | Tail | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | "
          "Δ overall | Paired item 95% CI | Paired seed 95% CI |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---|---|")
    for name in ("control", *doses):
        means = {}
        for step in STEPS:
            runs = groups.get((name, step), [])
            if len(runs) != len(SEEDS):
                continue
            stats = run_stats(runs)
            means[step] = stats["mean_pct"]
            subset = " | ".join(f"{stats['means'][key]:.2f}%" for key in SUBSETS)
            reference = groups.get(("control", step), [])
            comparison = ["—"] * 3
            if name != "control" and len(reference) == len(SEEDS):
                delta = compare(runs, reference)
                comparison = [f"{delta['mean_pp']:+.2f} pp"]
                for key in ("item_ci_pp", "seed_ci_pp"):
                    lo, hi = delta[key]
                    comparison.append(f"[{lo:+.2f}, {hi:+.2f}]")
            print(f"| {name} | {step} | {means[step]:.2f}% | {subset} | " + " | ".join(comparison) + " |")
        if len(means) == len(STEPS):
            peaks[name] = max(means, key=means.get), max(means.values())
    print("\n## Validation-selected fixed checkpoints\n")
    for arm, (step, score) in peaks.items():
        print(f"- {arm} peaked at tail {step} with {score:.2f}%.")


if __name__ == "__main__":
    action, directory, reference, *extra = sys.argv[1:]
    root, control = Path(directory), Path(reference)
    if action == "preflight":
        print(json.dumps(preflight(root, control), indent=2))
    elif action == "parameters":
        index, = map(int, extra)
        label = DOSES[index // len(SEEDS)][0]
        seed = SEEDS[index % len(SEEDS)]
        print(label, seed, read(root / "preflight.json")["dose_arms"][label]["mix"])
    elif action == "collect":
        collect(root, control)
    else:
        raise ValueError(action)
