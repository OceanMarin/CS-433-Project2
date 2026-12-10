"""Audit official Python Math receipts and screen pre-averaging signals."""

import argparse
import ast
from collections import Counter
import csv
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import re
from statistics import mean

import numpy as np

SCRATCH = Path("/scratch/bche")
W41 = SCRATCH / "cs433-weight-averaging-6a85a28-w41"
W52 = SCRATCH / "cs433-weight-averaging-0d48585-w52"
ROOTS = {
    "W41": W41, "W41b": W41.with_name(W41.name + "b"),
    "W51": W41.with_name(W41.name[:-2] + "51"),
    "W51b": W41.with_name(W41.name[:-2] + "51b"),
    "W50": SCRATCH / "cs433-s123-push-d88fbf3-w50",
    "W50b": SCRATCH / "cs433-s123-push-3cd6f2e-w50b",
    "W52": W52, "W52b": W52.with_name(W52.name + "b"),
    "W56": SCRATCH / "cs433-soup-hetero-9796ab9-w56",
    "W57": SCRATCH / "cs433-soup-tail-hparams-3cd6f2e-w57",
    "W58": SCRATCH / "cs433-soup-parent-recipe-9796ab9",
}
ARCHIVE = SCRATCH / "results/checkpoints/sft"
EXAMPLES = (
    ("W51b", "w51-s123-split2-r05"),
    ("W51", "w51-s123-split2-r02"),
    ("W41b", "scouting-w34-k2-r03"),
    ("W52", "split2x2-r02"),
    ("W52", "split2x2-r01"),
    ("W52", "parentsoup-r02-pre-tail"),
    ("W52", "parentsoup-r02"),
)


def read(path):
    return json.loads(path.read_text())


@lru_cache(maxsize=None)
def predictions(path):
    result = {}
    for line in path.read_text().splitlines():
        row = json.loads(line)
        if row["subset"] == "python_math":
            assert row["id"] not in result and row["family"] == "code"
            result[row["id"]] = row
    assert len(result) == 200, path
    return result


def predictions_path(stem):
    return Path(str(stem) + ".predictions.jsonl")


def add_prediction(mapping, checkpoint, stem):
    path = predictions_path(stem)
    if path.is_file():
        mapping[Path(checkpoint).resolve()] = path


def ingredient_predictions(output):
    mapping = {}
    w41 = read(W41 / "plan.json")
    for seed, lineage in w41["seeds"].items():
        add_prediction(mapping, lineage["snapshots"]["25"]["path"], lineage["snapshot_eval"][0])
        add_prediction(mapping, lineage["original25"]["path"], lineage["original_eval"][0])
        snapshot_25 = Path(lineage["snapshot_eval"][0])
        for step in (50, 75, 100):
            stem = (SCRATCH / "cs433-sft-parent-d14b-w28b/results" / f"stacked-s{seed}-{step}"
                    if seed in ("1", "2", "42") else snapshot_25.with_name(f"stacked-s{seed}-{step}"))
            add_prediction(mapping, lineage["snapshots"][str(step)]["path"], stem)
        strict = W41 / "nanochat/chatsft_checkpoints" / f"strict-s{seed}-0/model_000025.pt"
        add_prediction(mapping, strict, W41 / "results" / f"strict-s{seed}-0")
    for family in ("W41b", "W51", "W51b"):
        root = ROOTS[family]
        folder = "branches"
        for branch in (root / folder).glob("*"):
            add_prediction(mapping, branch / "nanochat/chatsft_checkpoints/tail/model_000025.pt", branch / "tail-25")
    curve = read(ROOTS["W41b"] / "curve.json")
    for seed_info in curve["control"].values():
        for item in seed_info.values():
            add_prediction(mapping, item["path"], item["official"][0])
    for result in output.glob("w52-ingredient-*.predictions.jsonl"):
        name = result.name.removesuffix(".predictions.jsonl")
        tag, tail = name.removeprefix("w52-ingredient-").rsplit("-", 1)
        add_prediction(mapping, W52 / "runs" / tag / f"nanochat/chatsft_checkpoints/{tail}/model_000025.pt",
                       output / name)
    return mapping


def inventory():
    for family, root in ROOTS.items():
        # The native study receipts identify scored soup weights by an explicit ingredient record.
        for path in sorted(root.glob("**/meta_000000.json")):
            meta = read(path)
            info = meta.get("weight_average")
            if not info or not info.get("ingredients"):
                continue
            tag = path.parent.name
            receipt = predictions_path(root / "results" / tag)
            if family == "W56":
                run = path.parents[3]
                receipt = predictions_path(run / tag)
                tag = run.name
            elif not receipt.is_file():
                receipt = predictions_path(path.parents[3] / tag)
                if family in ("W50", "W50b"):
                    tag = f"{path.parents[3].name}/{tag}"
            if not receipt.is_file():
                continue
            yield family, tag, receipt, info


def repetition(text):
    lines = [line.strip() for line in text.splitlines() if len(line.strip()) > 12]
    for width in (1, 2, 3):
        for start in range(len(lines) - width * 4 + 1):
            block = lines[start:start + width]
            if block * 4 == lines[start:start + width * 4]:
                return True
    return bool(re.search(r"(.{12,60}?)\1{5}", text))


@lru_cache(maxsize=100000)
def shape(code):
    if not code.strip():
        return "empty"
    if repetition(code):
        return "repetitive text/code"
    if "```" in code:
        return "residual fence markup"
    try:
        tree = ast.parse(code)
        compile(tree, "<archived output>", "exec")
    except (SyntaxError, ValueError):
        return "syntax/indentation"
    public = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "solution"]
    if not public:
        return "missing solution()"
    function = public[-1]
    args = function.args
    if len(args.posonlyargs + args.args) > len(args.defaults) or any(v is None for v in args.kw_defaults):
        return "solution requires arguments"
    for node in ast.walk(function):
        if isinstance(node, ast.While) and isinstance(node.test, ast.Constant) and node.test.value is True:
            return "possible nontermination (static)"
    if not any(isinstance(node, ast.Return) and node.value is not None for node in ast.walk(function)):
        if any(isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print" for n in ast.walk(function)):
            return "prints without returning"
        return "no value return"
    return "valid shape, failed official test"


def verdict(row):
    return "pass" if row["correct"] else shape(row["extracted"] or "")


def syntax_detail(code):
    try:
        compile(code, "<archived output>", "exec")
    except SyntaxError as error:
        line = (error.text or "").strip()
        return f"{type(error).__name__}: {error.msg}" + (" (return line)" if line.startswith("return ") else "")
    return ""


def replay_failures(groups):
    from nanochat.execution import execute_code
    from tasks.eval_suite import CODE_MEMORY_BYTES, CODE_TIMEOUT_SECONDS, build_program, load_suite

    items = {item["id"]: item for item in load_suite("data/val", families=("code",))
             if item["subset"] == "python_math"}

    def replay(key):
        item, code = key
        result = execute_code(build_program(items[item], code, items[item]["test"]),
                              timeout=CODE_TIMEOUT_SECONDS, maximum_memory_bytes=CODE_MEMORY_BYTES)
        if result.success:
            return "passes on replay (archived failure)"
        if result.timeout:
            return "execution timed out"
        if result.error and result.error.startswith("AssertionError"):
            return "wrong result (test assertion)"
        name = (result.error or "").split(":", 1)[0]
        return f"execution error ({name})" if name.isidentifier() else "execution error"

    keys = sorted({(row["id"], row["extracted"]) for group in groups for row in group.values()
                   if verdict(row) == "valid shape, failed official test"})
    with ThreadPoolExecutor(max_workers=4) as pool:
        return dict(zip(keys, pool.map(replay, keys), strict=True))


def write_audit(output, family, tag, predictions_file, sources):
    soup = predictions(predictions_file)
    constituents = [predictions(path) for path in sources if path is not None]
    assert all(soup.keys() == rows.keys() for rows in constituents)
    names = ["soup", *[f"ingredient{i}" for i, p in enumerate(sources, 1) if p is not None]]
    groups = [soup, *constituents]
    replay = replay_failures(groups)
    counts = {}
    with (output / f"{family}-{tag}-items.jsonl").open("w") as handle:
        for item, row in soup.items():
            bundle = {}
            for name, group in zip(names, groups, strict=True):
                value = group[item]
                bundle[name] = {key: value[key] for key in ("correct", "tokens", "output", "extracted")}
                category = verdict(value)
                bundle[name]["category"] = replay.get((item, value["extracted"]), category) if not value["correct"] else category
                if bundle[name]["category"] == "syntax/indentation":
                    bundle[name]["syntax_detail"] = syntax_detail(value["extracted"])
            print(json.dumps({"id": item, **bundle}), file=handle)
    for name, group in zip(names, groups, strict=True):
        counts[name] = dict(Counter(replay.get((r["id"], r["extracted"]), verdict(r)) if not r["correct"] else "pass"
                                   for r in group.values()))
    counts["soup_syntax_detail"] = dict(Counter(syntax_detail(row["extracted"]) for row in soup.values()
                                                 if verdict(row) == "syntax/indentation"))
    if constituents and len(constituents) == len(sources):
        transitions = Counter((sum(rows[item]["correct"] for rows in constituents), row["correct"])
                              for item, row in soup.items())
        counts["ingredient_passes_to_soup"] = {f"{n}/{len(sources)} -> {int(ok)}": total
                                               for (n, ok), total in sorted(transitions.items())}
        counts["all_ingredients_pass_soup_fails"] = dict(Counter(
            replay.get((item, row["extracted"]), verdict(row))
            for item, row in soup.items() if not row["correct"] and all(g[item]["correct"] for g in constituents)
        ))
    return counts


@lru_cache(maxsize=512)
def weight_sample(path):
    import torch

    state = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    vectors = []
    for name, tensor in sorted(state.items()):
        if not tensor.is_floating_point():
            continue
        values = tensor.flatten()
        blocks = 4
        width = 128
        if len(values) <= blocks * width:
            sample = values.double().numpy()
        else:
            digest = sha256(name.encode()).digest()
            starts = [i * len(values) // blocks for i in range(blocks + 1)]
            sample = []
            for i in range(blocks):
                offset = starts[i] + int.from_bytes(digest[4 * i:4 * i + 4], "big") % (starts[i + 1] - starts[i] - width + 1)
                sample.append(values[offset:offset + width].double().numpy())
            sample = np.concatenate(sample)
        # Scale each layer's sampled sum of squares to its actual parameter count.
        vectors.append(sample * np.sqrt(len(values) / len(sample)))
    return np.concatenate(vectors)


@lru_cache(maxsize=None)
def pair_weight(a, b):
    x, y = weight_sample(a), weight_sample(b)
    norm_x, norm_y = np.linalg.norm(x), np.linalg.norm(y)
    return (100 * np.linalg.norm(x - y) / np.sqrt((norm_x ** 2 + norm_y ** 2) / 2),
            1 - np.dot(x, y) / (norm_x * norm_y))


def measure(output, with_weights):
    indexed = ingredient_predictions(output)
    results, examples = [], {}
    cached_distances = {}
    columns = ("mean_relative_l2", "max_relative_l2", "mean_cosine_distance")
    table = output / "signals.csv"
    if table.exists():
        with table.open(newline="") as handle:
            cached_distances = {(r["study"], r["soup"]): {k: r[k] for k in columns}
                                for r in csv.DictReader(handle) if all(r.get(k) for k in columns)}
    for family, tag, receipt, info in inventory():
        ingredients = [Path(i["path"]).resolve() for i in info["ingredients"]]
        sources = [indexed.get(path) for path in ingredients]
        soup = predictions(receipt)
        python_score = 100 * mean(row["correct"] for row in soup.values())
        ordered = sorted(soup, key=lambda item: sha256(item.encode()).digest())
        canary, holdout = ordered[:24], ordered[24:]
        values = {"study": family, "soup": tag, "status": info.get("status", ""),
                  "ingredients": len(ingredients), "ingredient_receipts": sum(s is not None for s in sources),
                  "python_math": python_score,
                  "canary_syntax": sum(bool(syntax_detail(soup[item]["extracted"] or "")) for item in canary),
                  "heldout_python_math": 100 * mean(soup[item]["correct"] for item in holdout)}
        if (family, tag) in cached_distances:
            values.update(cached_distances[family, tag])
        elif with_weights and len(ingredients) >= 2 and all(p.is_file() for p in ingredients):
            pairs = [pair_weight(*sorted((a, b))) for a, b in combinations(ingredients, 2)]
            values.update(mean_relative_l2=mean(p[0] for p in pairs), max_relative_l2=max(p[0] for p in pairs),
                          mean_cosine_distance=mean(p[1] for p in pairs))
        if all(s is not None for s in sources):
            items = list(soup)
            rows = [predictions(s) for s in sources]
            data = [np.array([group[item]["correct"] for item in items]) for group in rows]
            values["ingredient_mean"] = 100 * np.mean(data)
            values["soup_minus_ingredients"] = python_score - values["ingredient_mean"]
            if len(ingredients) >= 2:
                pairs = list(combinations(range(len(ingredients)), 2))
                values["correct_disagree"] = 100 * mean(np.mean(data[a] != data[b]) for a, b in pairs)
                values["text_disagree"] = 100 * mean(mean(rows[a][item]["extracted"] != rows[b][item]["extracted"]
                                                           for item in items) for a, b in pairs)
        if (family, tag) in EXAMPLES:
            examples[f"{family}/{tag}"] = write_audit(output, family, tag, receipt, sources)
        results.append(values)
    assert len({(r["study"], r["soup"]) for r in results}) == len(results)
    columns = list(dict.fromkeys(key for row in results for key in row))
    temp = table.with_suffix(".tmp")
    with temp.open("w", newline="") as handle:
        csv_out = csv.DictWriter(handle, fieldnames=columns)
        csv_out.writeheader()
        csv_out.writerows(results)
    temp.replace(table)
    (output / "autopsy.json").write_text(json.dumps(examples, indent=2) + "\n")
    print("Inventoried", dict(Counter(row["study"] for row in results)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--weights", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    measure(args.output, args.weights)
