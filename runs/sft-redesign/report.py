"""Preflight and collect W38 using official prediction pairs and checkpoint ledgers."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import statistics

from combo_reference import SEEDS, SUBSETS, compare, evaluation, read, run_stats


CAP = 3 * 10**18
POSITIONS = 98_304
PRETRAIN_POSITIONS = 524_288
STEPS = (50, 75, 100)
BASE_STEPS = {"w2": 4737, "s123": 4737, "full": 4737, "cut10": 4263, "cut20": 3789}
BASE_MIX = "gsm8k:8,mbpp:16,tinygsm:2,metamathqa:1"
RICH_MIX = "gsm8k:16,mbpp:48,tinygsm:12,metamathqa:6"
TAIL_MIX = "gsm8k:16,mbpp:8,tinygsm:0.125"
BATCH = {192: (32, 512), 256: (24, 384), 512: (12, 192), 1024: (6, 96)}
FIXED = ("control", "stack512", "stack1024", "rich512", "rich512-more")
SUPPLEMENT = ("stacked", "stack512-short")
FROZEN_BASES = ("w2", "s123")
NEW_BASES = ("full", "cut10", "cut20")
BLOCKS = {
    "fixed": [(base, arm) for base in FROZEN_BASES for arm in FIXED],
    "supplement": [(base, arm) for base in FROZEN_BASES for arm in SUPPLEMENT],
    "reallocation": [(base, arm) for base in NEW_BASES
                     for arm in ("control", "rich512", "reallocate") if (base, arm) != ("full", "reallocate")],
}


def weights(mix):
    return {piece.split(":")[0]: float(piece.split(":")[1]) for piece in mix.split(",")}


def parameters(base, arm, flops_per_position):
    base_flops = BASE_STEPS[base] * PRETRAIN_POSITIONS * flops_per_position
    seq = {"control": 192, "stacked": 256, "stack1024": 1024}.get(arm, 512)
    parent, horizon, tail = 1416, 2220, 100
    if arm in SUPPLEMENT:
        horizon = parent
    mix = RICH_MIX if arm.startswith("rich") or arm == "reallocate" else BASE_MIX
    if arm == "rich512-more":
        parent, tail = 1441, 75
    if arm == "reallocate":
        parent = (CAP - base_flops) // (POSITIONS * flops_per_position) - tail
        horizon = round(2220 * parent / 1416)
    micro, batch = BATCH[seq]
    assert seq * batch == POSITIONS and seq * micro == 6144
    ledger = {step: base_flops + (parent + step) * POSITIONS * flops_per_position
              for step in (0, *STEPS) if step <= tail}
    assert max(ledger.values()) <= CAP
    return {"base_step": BASE_STEPS[base], "base_flops": base_flops, "sequence": seq,
            "micro": micro, "batch": batch, "parent": parent, "horizon": horizon,
            "tail": tail, "mix": mix, "ledger": ledger}


def census(root):
    from nanochat.tokenizer import get_tokenizer
    from tasks import registry

    tokenizer = get_tokenizer()
    end = tokenizer.encode_special("<|assistant_end|>")
    bos = tokenizer.get_bos_token_id()
    selected = {seq: {} for seq in (512, 1024)}
    counts = {}
    for name in weights(BASE_MIX):
        train, _ = registry.build_task(name)
        source = {seq: Counter() for seq in (192, *selected)}
        tail_prefix = Counter()
        for seq in selected:
            selected[seq][name] = []
        for index in range(len(train)):
            ids, mask = tokenizer.render_conversation(train[index], max_tokens=1026)
            assert ids[0] == bos and bos not in ids[1:]
            clipped = min(len(ids), 193)
            source[192].update(rows=1, tokens=clipped, targets=sum(mask[:193]))
            if index < int(0.125 * len(train)):
                tail_prefix.update(rows=1, tokens=clipped, targets=sum(mask[:193]))
            for seq, members in selected.items():
                if len(ids) <= seq + 1 and ids[-1] == end:
                    assert any(mask)
                    members[name].append(index)
                    source[seq].update(rows=1, tokens=len(ids), targets=sum(mask))
        counts[name] = {"by_sequence": source, "tail_prefix": tail_prefix}
    for seq, members in selected.items():
        (root / "selection" / f"{seq}.json").write_text(json.dumps(members) + "\n", encoding="utf-8")
    return counts


def capacity(counts, mix, seq, updates):
    tokens = {}
    for name, epochs in weights(mix).items():
        whole = int(epochs)
        total = whole * counts[name]["by_sequence"][seq]["tokens"]
        if whole != epochs:
            assert name == "tinygsm" and epochs == 0.125 and seq == 192
            total += counts[name]["tail_prefix"]["tokens"]
        tokens[name] = total
    # loader looks 100 conversations ahead and prefetches one microbatch
    upper = (updates * BATCH[seq][1] + BATCH[seq][0] + 100) * (seq + 1)
    assert sum(tokens.values()) > upper, (seq, updates, mix, tokens, upper)
    return tokens


def preflight(root, w2_inputs, final):
    import torch

    from nanochat.datapipe import fingerprints
    from nanochat.gpt import GPT, GPTConfig
    from trainer import adapted_source

    adapted_source(Path("scripts/chat_sft.py"))
    frozen = read(final / "preflight.json")
    model = frozen["model_config"]
    with torch.device("meta"):
        position_flops = int(GPT(GPTConfig(**model)).estimate_flops())
    assert position_flops * POSITIONS == frozen["flops_per_update"]
    pretrain = read(w2_inputs)["pretrain"]
    for base in ("w2", "s123"):
        meta = read(root / "nanochat/base_checkpoints" / base / "meta_004737.json")
        assert meta["model_config"] == model and meta["step"] == BASE_STEPS[base]
        stage, = meta["compute_ledger"]["stages"]
        assert stage["data"]["pretrain"] == pretrain
        assert stage["tokens"] == BASE_STEPS[base] * PRETRAIN_POSITIONS
        assert int(meta["compute_ledger"]["train_flops"]) == stage["tokens"] * position_flops
    sft = fingerprints(list(weights(BASE_MIX)), "sft")
    assert sft == frozen["data"]["parent"]
    counts = census(root)
    arms = {}
    for base, arm in BLOCKS["fixed"] + BLOCKS["reallocation"]:
        plan = parameters(base, arm, position_flops)
        plan["rendered_parent_tokens"] = capacity(counts, plan["mix"], plan["sequence"], plan["parent"])
        arms[f"{base}/{arm}"] = plan
    tail_data = {source: sft[source] for source in weights(TAIL_MIX)}
    capacity(counts, TAIL_MIX, 192, 100)
    return {"model": model, "pretrain": pretrain, "sft": sft, "tail_data": tail_data, "arms": arms,
            "base_steps": BASE_STEPS, "flops_per_position": position_flops, "source_census": counts,
            "eval_config": read(final / "results/t-s1-75.json")["config"]}


def verify_base(root, plan, base):
    step = BASE_STEPS[base]
    meta = read(root / "nanochat/base_checkpoints" / base / f"meta_{step:06}.json")
    ledger = meta["compute_ledger"]
    stage, = ledger["stages"]
    assert meta["model_config"] == plan["model"] and meta["step"] == stage["step"] == step
    assert stage["stage"] == "base_train" and stage["init_from"] is None
    assert stage["data"]["pretrain"] == plan["pretrain"]
    assert stage["tokens"] == step * PRETRAIN_POSITIONS
    assert int(ledger["train_flops"]) == plan["flops_per_position"] * stage["tokens"]
    if base in NEW_BASES:
        w2 = read(root / "nanochat/base_checkpoints/w2/meta_004737.json")
        fields = ("model_tag", "num_iterations", "resume_from_step")
        config = {key: value for key, value in meta["user_config"].items() if key not in fields}
        reference = {key: value for key, value in w2["user_config"].items() if key not in fields}
        assert config == reference, (config, reference)
        assert stage["mixture"] == w2["compute_ledger"]["stages"][0]["mixture"]
        assert meta["user_config"]["num_iterations"] == step
    return ledger


def supplement(root, original):
    plan = read(original / "preflight.json")
    for base in FROZEN_BASES:
        assert verify_base(root, plan, base) == verify_base(original, plan, base)
        for arm in SUPPLEMENT:
            settings = parameters(base, arm, plan["flops_per_position"])
            if arm == "stacked":
                # Clipping at 257 cannot yield fewer IDs than clipping at 193.
                lower_bound = plan["arms"][f"{base}/control"]["rendered_parent_tokens"]
                rows = settings["parent"] * settings["batch"] + settings["micro"] + 100
                assert sum(lower_bound.values()) > rows * (settings["sequence"] + 1)
            else:
                lower_bound = plan["arms"][f"{base}/stack512"]["rendered_parent_tokens"]
            settings["rendered_parent_tokens_lower_bound"] = lower_bound
            assert settings["ledger"][75] == plan["arms"][f"{base}/control"]["ledger"]["75"]
            plan["arms"][f"{base}/{arm}"] = settings
    return plan


def verify_checkpoint(directory, tag, step, inherited, parent, tail, plan, arm):
    path = directory / "nanochat/chatsft_checkpoints" / tag / f"meta_{step:06}.json"
    checkpoint = read(path)
    ledger = checkpoint["compute_ledger"]
    stage = ledger["stages"][-1]
    assert checkpoint["model_config"] == plan["model"]
    assert ledger["stages"][:-1] == inherited["stages"]
    assert stage["step"] == checkpoint["step"] == step
    seq = 192 if tail else arm["sequence"]
    mix = TAIL_MIX if tail else arm["mix"]
    horizon = 150 if tail else arm["horizon"]
    cap = arm["tail"] if tail else arm["parent"]
    args = checkpoint["user_config"]
    assert (stage["stage"], stage["model_tag"], stage["parent"], stage["mixture"]) == ("sft", tag, parent, mix)
    assert stage["data"]["sft"] == (plan["tail_data"] if tail else plan["sft"])
    assert stage["tokens"] == step * POSITIONS
    assert stage["flops"] == float(step * POSITIONS * plan["flops_per_position"])
    assert (checkpoint["max_seq_len"], checkpoint["device_batch_size"], checkpoint["batch_size"]) == (seq, *BATCH[seq])
    assert (args["num_iterations"], args["load_optimizer"], args["stop_after"], args["warmdown_ratio"]) == (horizon, 0, cap, 0.5)
    assert args["init_lr_frac"] == (0.4 if tail else 0.8)
    if tail:
        assert [args[key] for key in ("embedding_lr", "unembedding_lr", "matrix_lr")] == [0.3, 0.008, 0.02]
    assert int(ledger["train_flops"]) == arm["ledger"][str(step if tail else 0)] <= CAP
    assert ledger["train_flops"] == inherited["train_flops"] + stage["flops"]
    mode = read(directory / ("tail" if tail else "parent") / "rank-0.json")
    assert mode["deterministic"] and not mode["deterministic_warn_only"] and mode["math_sdp"]
    assert not any(mode[key] for key in ("fa3", "flash_sdp", "efficient_sdp", "cudnn_sdp"))
    return checkpoint


def probe(root):
    rates = {}
    for seq in (192, 512, 1024):
        path = root / "runs" / f"probe-{seq}" / "parent.log"
        log = path.read_text(encoding="utf-8") if path.exists() else ""
        samples = [float(ms) / 1000 for step, ms in re.findall(r"step (\d+) .*?\| dt: ([\d.]+)ms", log)
                   if 8 <= int(step) < 24]
        if len(samples) == 16 and (path.parent / "probe.done").is_file():
            rates[seq] = statistics.median(samples)
    # Keep the optional shape only if its projected parent fits comfortably in the allocation.
    allowed = 1024 in rates and rates[1024] <= min(4.0, 2 * rates[512]) if 512 in rates else False
    return {"median_seconds_per_update": rates, "run_1024": allowed}


def collect(root, plan, supplement_root=None):
    print("# W38 official validation results\n")
    if (root / "probe.json").is_file():
        print("Strict SFT speed probe (seconds per update) —", read(root / "probe.json"), "\n")
    groups, pending = {}, []
    print("| Base | Recipe | Tail | Overall | Arithmetic | GSM8K Easy | Python Math | MBPP Easy | Δ vs same-base control (pp) | Paired item 95% CI | Paired seed 95% CI |")
    print("|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|")
    blocks = {name: arms for name, arms in BLOCKS.items() if name != "supplement" or supplement_root}
    for name, block in blocks.items():
        result_root = supplement_root if name == "supplement" else root
        for base, arm in block:
            config = plan["arms"][f"{base}/{arm}"]
            for seed in SEEDS:
                path = result_root / "runs" / f"{base}-{arm}-s{seed}"
                if not (path / "done").is_file():
                    label = f"{base}/{arm}/s{seed}"
                    pending.append(label + (" (speed gate)" if (path / "skipped").is_file() else ""))
                    continue
                inherited = verify_base(root, plan, base)
                parent_step = config["parent"]
                parent = verify_checkpoint(path, "parent", parent_step, inherited,
                                           f"base:{base}:{config['base_step']}", False, plan, config)
                for step in STEPS:
                    if step > config["tail"]:
                        continue
                    meta = verify_checkpoint(path, "tail", step, parent["compute_ledger"],
                                             f"sft:parent:{parent_step}", True, plan, config)
                    stem = path / f"tail-{step}"
                    result = evaluation(stem.with_suffix(".json"), stem.with_suffix(".predictions.jsonl"),
                                        plan["eval_config"], meta["compute_ledger"]["train_flops"])
                    assert result[0]["model"] == f"sft:tail:{step}"
                    assert result[0]["budget"]["data_flops"] == 0
                    groups.setdefault((base, arm, step), []).append(result)
    means = {}
    for (base, arm, step), runs in groups.items():
        if len(runs) != len(SEEDS):
            continue
        stats = run_stats(runs)
        means[base, arm, step] = stats["mean_pct"]
        control = groups.get((base, "control", step), [])
        delta = ["—", "—", "—"]
        if arm != "control" and len(control) == len(SEEDS):
            paired = compare(runs, control)
            delta = [f"{paired['mean_pp']:+.2f}",
                     *(f"[{lo:+.2f}, {hi:+.2f}]" for lo, hi in (paired["item_ci_pp"], paired["seed_ci_pp"]))]
        scores = [f"{stats['means'][key]:.2f}%" for key in SUBSETS]
        print(f"| {base} | {arm} | {step} | {stats['mean_pct']:.2f}% | " + " | ".join(scores + delta) + " |")
    print("\n## Primary tail-75 contrasts\n")
    print("| Candidate | Control | Mean difference (pp) | Paired item 95% CI | Paired seed 95% CI |")
    print("|---|---|---:|---|---|")
    contrasts = []
    for base in FROZEN_BASES:
        contrasts.extend([((base, "rich512"), (base, "stack512")),
                          ((base, "rich512-more"), (base, "rich512"))])
        if supplement_root:
            contrasts.extend([((base, arm), (base, "stacked"))
                              for arm in (*FIXED, "stack512-short")])
            contrasts.append(((base, "stack512-short"), (base, "stack512")))
    for base in ("cut10", "cut20"):
        contrasts.extend([((base, "control"), ("full", "control")),
                          ((base, "rich512"), ("full", "rich512")),
                          ((base, "reallocate"), ("full", "control")),
                          ((base, "reallocate"), ("full", "rich512")),
                          ((base, "reallocate"), (base, "rich512"))])
    for candidate, control in contrasts:
        left, right = (groups.get((*key, 75), []) for key in (candidate, control))
        if len(left) == len(right) == len(SEEDS):
            paired = compare(left, right)
            item_lo, item_hi = paired["item_ci_pp"]
            seed_lo, seed_hi = paired["seed_ci_pp"]
            print(f"| {'/'.join(candidate)} | {'/'.join(control)} | {paired['mean_pp']:+.2f} | "
                  f"[{item_lo:+.2f}, {item_hi:+.2f}] | [{seed_lo:+.2f}, {seed_hi:+.2f}] |")
    print("\n## Validation-selected peaks (secondary)\n")
    for base, arm in [pair for block in blocks.values() for pair in block]:
        eligible = [step for step in STEPS if step <= plan["arms"][f"{base}/{arm}"]["tail"]]
        if all((base, arm, step) in means for step in eligible):
            peak = max(eligible, key=lambda step: means[base, arm, step])
            print(f"- {base}/{arm}, tail {peak}, {means[base, arm, peak]:.2f}%.")
    print("\nPending or skipped — " + (", ".join(pending) if pending else "none") + ".")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action")
    parser.add_argument("root", type=Path)
    parser.add_argument("args", nargs="*")
    options = parser.parse_args()
    root = options.root
    if options.action == "preflight":
        w2_inputs, final = map(Path, options.args)
        print(json.dumps(preflight(root, w2_inputs, final), indent=2))
    elif options.action == "supplement":
        print(json.dumps(supplement(root, Path(options.args[0])), indent=2))
    elif options.action == "probe":
        print(json.dumps(probe(root), indent=2))
    else:
        plan = read(root / "preflight.json")
        if options.action == "parameters":
            block, value = options.args
            index = int(value)
            base, arm = BLOCKS[block][index // len(SEEDS)]
            settings = plan["arms"][f"{base}/{arm}"]
            fields = ("base_step", "sequence", "micro", "batch", "parent", "horizon", "tail", "mix")
            print(base, arm, SEEDS[index % len(SEEDS)], *(settings[key] for key in fields))
        elif options.action == "base":
            print(json.dumps(verify_base(root, plan, *options.args), indent=2))
        elif options.action == "run1024":
            raise SystemExit(0 if read(root / "probe.json")["run_1024"] else 1)
        elif options.action == "collect":
            if options.args:
                original = Path(options.args[0])
                collect(original, plan, root)
            else:
                collect(root, plan)
        else:
            parser.error("unknown action")
