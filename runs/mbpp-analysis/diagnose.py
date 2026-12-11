"""Diagnose MBPP catalog train-split failures for the submitted split2-t50 soup and comparators."""

import ast
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import sys

from nanochat.checkpoint_manager import load_model_spec
from nanochat.common import autodetect_device_type, compute_cleanup, compute_init
from nanochat.execution import execute_code
from nanochat.inference import MeteredLM, load_solver_class
from scripts.evaluate import OFFICIAL_CONFIG, SOLVER
from tasks.common import load_hub_dataset
from tasks.eval_suite import (
    CODE_MEMORY_BYTES,
    CODE_TIMEOUT_SECONDS,
    build_program,
    extract_program,
    load_suite,
    public_view,
    render_mbpp_question,
)


MODELS = (
    ("soup", "W60_SUB_SOUP", 0, "76b6c0d543090114a824473a2f3e85a8810d88480299d53972486e324e1a1fd6",
     "Submitted split2-t50 soup (w59-split2-t50-r01, 52.49% val)"),
    ("tail1", "W60_TAIL1", 50, "faaf3f37d38b68954074157054cfdf0ba3cf3832a3a6f8755b0cfeb98d6a3fc1",
     "Soup ingredient 1 (parent 52131 + tail 52133)"),
    ("tail2", "W60_TAIL2", 50, "455b3b6926993aa6f462869e5126d084954748b5176f8a4fffa4f336dc1e086c",
     "Soup ingredient 2 (parent 52132 + tail 52134)"),
    ("best_single", "W60_BEST_SINGLE", 100, "efc58a61446bab9ae5d5f4cb5cfc4866c0730c30b38665ac8b1c8a5b6b5a832b",
     "Best single checkpoint (w38-stack512-short s42 t100, 48.60% val)"),
)

CATEGORIES = (
    ("truncation", "Truncation at the token limit"),
    ("formatting", "Formatting the harness rejects"),
    ("syntax_indent", "Syntax or indentation error"),
    ("wrong_name_sig", "Wrong function name or signature"),
    ("missing_return", "Missing return"),
    ("runtime_exception", "Runtime exception"),
    ("wrong_logic", "Wrong logic"),
)
CAT_KEYS = [k for k, _ in CATEGORIES]
CAT_LABEL = dict(CATEGORIES)

PROSE_RE = re.compile(
    r"^(?:Here(?: is|'s)|The (?:code|function)|To (?:find|solve)|"
    r"This (?:function|code)|Explanation\b|Note:|Output:|###|//|---)",
    re.I,
)
SIG_RE = re.compile(
    r"\btakes\b.*\barguments?\b|missing .*required .*argument|"
    r"unexpected keyword argument|got multiple values for argument",
    re.I,
)


def sha(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def infer_entry_point(row):
    calls = []
    for test_stmt in row["test_list"]:
        try:
            tree = ast.parse(test_stmt)
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                    calls.append(node.func.id)
        except SyntaxError:
            pass
    defs = [
        node.name
        for node in ast.parse(row["code"]).body
        if isinstance(node, ast.FunctionDef)
    ]
    return next((c for c in calls if c in defs), defs[-1] if defs else None)


def prepare(root):
    # 1. Verify all 4 checkpoints
    model_info = {}
    for key, env_var, step, expected_sha, desc in MODELS:
        directory = Path(os.environ[env_var])
        weight = directory / f"model_{step:06}.pt"
        assert weight.is_file(), weight
        digest = sha(weight)
        assert digest == expected_sha, (key, digest, expected_sha)
        model_info[key] = {
            "dir": str(directory),
            "step": step,
            "sha256": digest,
            "desc": desc,
        }

    # 2. Verify zero overlap with data/val/code_val.jsonl (never used for diagnosis)
    val_items = load_suite("data/val", ("code",))
    val_prompts = {r["prompt"].strip() for r in val_items if "prompt" in r}
    val_ids = {r["id"] for r in val_items}

    # Track membership in built SFT mbpp train.jsonl vs held-out val.jsonl
    sft_mbpp_train_prompts = set()
    sft_train_path = Path(os.environ["NANOCHAT_BASE_DIR"]) / "data/sft/mbpp/train.jsonl"
    if sft_train_path.is_file():
        for line in sft_train_path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            sft_mbpp_train_prompts.add(row["messages"][0]["content"])

    ds = load_hub_dataset("google-research-datasets/mbpp", subset="full", split="train")
    items = []
    ref_pass = 0
    in_sft_train = 0
    for idx in range(len(ds)):
        row = ds[idx]
        item_id = f"mbpp_train/{row['task_id']}"
        assert item_id not in val_ids
        assert row["text"].strip() not in val_prompts
        question = render_mbpp_question(row["text"], row["test_list"][:1])
        ep = infer_entry_point(row)
        assert ep, row["task_id"]
        in_train = question in sft_mbpp_train_prompts
        in_sft_train += int(in_train)
        imports = row.get("test_setup_code") or ""
        tests = "\n".join(row["test_list"])
        prog = build_program({"imports": imports}, row["code"], tests)
        res = execute_code(prog, timeout=CODE_TIMEOUT_SECONDS, maximum_memory_bytes=CODE_MEMORY_BYTES)
        ref_pass += int(res.success)
        items.append({
            "id": item_id,
            "family": "code",
            "subset": "mbpp_train",
            "task_id": int(row["task_id"]),
            "question": question,
            "prompt": row["text"],
            "entry_point": ep,
            "visible_tests": list(row["test_list"][:1]),
            "test": tests,
            "imports": imports,
            "in_sft_train": in_train,
            "ref_pass": bool(res.success),
            "ref_error": res.error,
        })

    out_path = root / "mbpp_train.jsonl"
    with out_path.open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(item) + "\n")

    return {
        "models": model_info,
        "dataset": {
            "source": "google-research-datasets/mbpp",
            "subset": "full",
            "split": "train",
            "count": len(items),
            "task_id_range": [min(i["task_id"] for i in items), max(i["task_id"] for i in items)],
            "val_overlap": 0,
            "in_sft_mbpp_train_jsonl": in_sft_train,
            "reference_pass": ref_pass,
        },
        "eval_config": OFFICIAL_CONFIG,
    }


def eval_one_item(args):
    item, extracted = args
    if not extracted.strip():
        return {
            "success": False,
            "visible_success": False,
            "error": "EmptyExtractedProgram",
            "stderr": "",
            "timeout": False,
            "memory_exceeded": False,
        }
    full = execute_code(
        build_program(item, extracted, item["test"]),
        timeout=CODE_TIMEOUT_SECONDS,
        maximum_memory_bytes=CODE_MEMORY_BYTES,
    )
    vis = execute_code(
        build_program(item, extracted, "\n".join(item["visible_tests"])),
        timeout=CODE_TIMEOUT_SECONDS,
        maximum_memory_bytes=CODE_MEMORY_BYTES,
    )
    return {
        "success": bool(full.success),
        "visible_success": bool(vis.success),
        "error": full.error,
        "stderr": (full.stderr or "")[-600:],
        "timeout": bool(full.timeout),
        "memory_exceeded": bool(full.memory_exceeded),
    }


def generate(root):
    import torch

    items = [json.loads(line) for line in (root / "mbpp_train.jsonl").read_text(encoding="utf-8").splitlines()]
    plan = json.loads((root / "preflight.json").read_text(encoding="utf-8"))
    device_type = autodetect_device_type()
    _, _, _, _, device = compute_init(device_type)

    try:
        for key, _, step, _, _ in MODELS:
            out_file = root / "results" / f"{key}.jsonl"
            if out_file.is_file():
                continue
            spec = f"{plan['models'][key]['dir']}:{step}"
            model, tokenizer, _ = load_model_spec(spec, device, phase="eval")
            raw_meta = {}

            class DiagnosticLM(MeteredLM):
                def generate_many(self, prompts, keys, **kwargs):
                    results = super().generate_many(prompts, keys, **kwargs)
                    max_tokens = int(kwargs.get("max_tokens", 512))
                    for p, k, (tokens,) in zip(prompts, keys, results, strict=True):
                        limit = min(max_tokens, self.max_seq_len - len(p))
                        raw_meta[k] = {
                            "prompt_tokens": len(p),
                            "generated_tokens": len(tokens),
                            "max_tokens_limit": limit,
                            "hit_cap": len(tokens) >= limit,
                            "raw_output": self.decode(tokens),
                        }
                    return results

            lm = DiagnosticLM(model, tokenizer)
            solver = load_solver_class(SOLVER)({"policy": lm}, OFFICIAL_CONFIG)
            with torch.inference_mode():
                outputs = solver.solve_batch([public_view(item) for item in items])
            outputs = ["" if o is None else str(o) for o in outputs]

            with ThreadPoolExecutor(max_workers=8) as pool:
                exec_results = list(pool.map(eval_one_item, zip(items, outputs)))

            records = []
            for item, extracted, exec_res in zip(items, outputs, exec_results, strict=True):
                meta = raw_meta[item["id"]]
                records.append({
                    "id": item["id"],
                    "task_id": item["task_id"],
                    "entry_point": item["entry_point"],
                    "in_sft_train": item["in_sft_train"],
                    "ref_pass": item["ref_pass"],
                    "extracted": extracted,
                    **meta,
                    **exec_res,
                })

            tmp = out_file.with_suffix(".jsonl.tmp")
            with tmp.open("w", encoding="utf-8") as f:
                for rec in records:
                    f.write(json.dumps(rec) + "\n")
            tmp.replace(out_file)
            passed = sum(r["success"] for r in records)
            print(f"[{key}] passed {passed}/{len(records)} ({100 * passed / len(records):.2f}%)", flush=True)
            del model, lm, solver
            if device_type == "cuda":
                torch.cuda.empty_cache()
    finally:
        compute_cleanup()


def has_value_return(func_node):
    for node in ast.walk(func_node):
        if isinstance(node, ast.Return) and node.value is not None:
            if isinstance(node.value, ast.Constant) and node.value.value is None:
                continue
            return True
    return False


def classify_failure(rec, item):
    if rec["success"]:
        return "pass", "pass"

    raw = rec["raw_output"]
    extracted = rec["extracted"]
    ep = item["entry_point"]
    err = rec.get("error") or ""

    # 1. Truncation at the token limit
    if rec["hit_cap"]:
        return "truncation", f"generated {rec['generated_tokens']}/{rec['max_tokens_limit']} tokens; error={err or 'none'}"

    # 2. Formatting rejected by harness
    if not extracted.strip():
        return "formatting", "empty extracted program"
    if "```" in extracted:
        return "formatting", "stray markdown fence inside extracted code"

    # Try AST parse and compile
    try:
        parsed = ast.parse(extracted)
        compile(build_program(item, extracted, item["test"]), "<mbpp-diag>", "exec")
    except SyntaxError as exc:
        line = (exc.text or "").strip()
        has_fence = "```" in raw
        if not has_fence and (PROSE_RE.search(line) or not re.search(r"\bdef\b|\bclass\b|\bimport\b", extracted)):
            return "formatting", f"non-code/prose rejected ({type(exc).__name__}: {exc.msg})"
        if PROSE_RE.search(line):
            return "formatting", f"prose leaked into code block ({type(exc).__name__}: {exc.msg})"
        return "syntax_indent", f"{type(exc).__name__}: {exc.msg} (line {exc.lineno})"

    # 4. Wrong function name or signature
    func_defs = {
        node.name: node
        for node in parsed.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    if ep not in func_defs:
        # Check if defined anywhere or missing entirely
        all_defs = {
            node.name
            for node in ast.walk(parsed)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        if ep not in all_defs:
            other = sorted(func_defs) or sorted(all_defs)
            return "wrong_name_sig", f"missing entry_point '{ep}' (defined: {other[:3]})"
    if err.startswith(f"NameError: name {ep!r} is not defined"):
        return "wrong_name_sig", err
    if err.startswith("TypeError:") and (
        f"{ep}()" in err or SIG_RE.search(err)
    ):
        return "wrong_name_sig", err

    # 5. Runtime exception (non-AssertionError, timeout, memory)
    if rec["timeout"]:
        return "runtime_exception", "Timeout (>20s)"
    if rec["memory_exceeded"]:
        return "runtime_exception", "MemoryError (>2GiB)"
    if err and not err.startswith("AssertionError"):
        return "runtime_exception", err

    # 6. Missing return (returns None / prints instead of returning)
    target_node = func_defs.get(ep)
    if target_node is not None and not has_value_return(target_node):
        uses_print = any(
            isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print"
            for n in ast.walk(target_node)
        )
        detail = "uses print() without return" if uses_print else "no non-None return statement"
        return "missing_return", f"{detail}; {err or 'AssertionError'}"

    # 7. Wrong logic
    return "wrong_logic", err or "AssertionError"


def short_snippet(text, max_len=140):
    flat = " | ".join(line.rstrip() for line in text.strip().splitlines()[:4])
    flat = flat.replace("`", "'")
    if len(flat) > max_len:
        flat = flat[: max_len - 3] + "..."
    return flat


def analyze(root):
    items = {
        rec["id"]: rec
        for rec in (json.loads(line) for line in (root / "mbpp_train.jsonl").read_text(encoding="utf-8").splitlines())
    }
    results = {}
    classified = {}
    for key, _, _, _, desc in MODELS:
        path = root / "results" / f"{key}.jsonl"
        if not path.is_file():
            continue
        recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
        results[key] = {r["id"]: r for r in recs}
        classified[key] = {r["id"]: classify_failure(r, items[r["id"]]) for r in recs}

    print("# W60 MBPP catalog train-split failure analysis\n")
    if len(results) < len(MODELS):
        missing = [k for k, *_ in MODELS if k not in results]
        print(f"Pending generation for: {', '.join(missing)}\n")
        return

    n = len(items)
    print(f"Catalog MBPP `train` split: **{n}** problems (`task_id` 601–974; 0 validation overlap; "
          f"{sum(i['ref_pass'] for i in items.values())}/{n} reference solutions pass `build_program` — "
          f"task 927 fails upstream because `test_setup_code` references `class Node` defined inside `code`).\n")

    print("## Overall pass rate and failure breakdown across models\n")
    headers = ["Model", "Pass", "Pass (in sft train)", "Total Fail"] + [CAT_LABEL[k] for k in CAT_KEYS]
    print("| " + " | ".join(headers) + " |")
    print("|---|---:|---:|---:|" + "---:|" * len(CAT_KEYS))
    for key, _, _, _, _ in MODELS:
        recs = list(results[key].values())
        cats = Counter(cat for cat, _ in classified[key].values())
        passed = cats["pass"]
        failed = n - passed
        in_tr = [r for r in recs if r["in_sft_train"]]
        pass_in_tr = sum(r["success"] for r in in_tr)
        row = [
            f"`{key}`",
            f"{passed}/{n} ({100*passed/n:.2f}%)",
            f"{pass_in_tr}/{len(in_tr)} ({100*pass_in_tr/len(in_tr):.2f}%)",
            str(failed),
        ] + [f"{cats[k]} ({100*cats[k]/max(failed,1):.1f}%)" for k in CAT_KEYS]
        print("| " + " | ".join(row) + " |")

    # Visible test pass rate & secondary diagnostics
    print("\n## Secondary diagnostics (visible test, truncation overlap, runtime exception types)\n")
    for key, _, _, _, _ in MODELS:
        recs = list(results[key].values())
        vis_ok = sum(r["visible_success"] for r in recs)
        vis_only = sum(r["visible_success"] and not r["success"] for r in recs)
        cap_hits = sum(r["hit_cap"] for r in recs)
        rt_types = Counter(
            (r.get("error") or "Unknown").split(":", 1)[0]
            for r in recs
            if classified[key][r["id"]][0] == "runtime_exception"
        )
        print(f"- **`{key}`**: passes shown `visible_tests[0]` on {vis_ok}/{n} ({vis_ok - vis_only} full pass, {vis_only} fail hidden tests); "
              f"token-cap hits {cap_hits}/{n}; runtime exception breakdown: {dict(rt_types.most_common(6))}.")

    # Examples per category for the submitted soup
    print("\n## Failure categories and examples for submitted soup (`w59-split2-t50-r01`)\n")
    soup_cls = classified["soup"]
    soup_res = results["soup"]
    for cat_key, cat_label in CATEGORIES:
        matches = [
            (item_id, reason, soup_res[item_id])
            for item_id, (c, reason) in soup_cls.items()
            if c == cat_key
        ]
        print(f"### {cat_label} ({len(matches)}/{n})\n")
        if not matches:
            print("- None observed (0 cases).\n")
            continue
        for item_id, reason, rec in matches[:3]:
            snip = short_snippet(rec["extracted"] or rec["raw_output"])
            print(f"- **`{item_id}`** (`{rec['entry_point']}`): {reason}. Code: `{snip}`")
        print()

    # Soup vs ingredients transition analysis
    print("## Souping effect: `(tail1, tail2)` vs `soup` item transitions\n")
    t1_c, t2_c, s_c = classified["tail1"], classified["tail2"], classified["soup"]
    buckets = Counter()
    for item_id in items:
        p1 = t1_c[item_id][0] == "pass"
        p2 = t2_c[item_id][0] == "pass"
        ps = s_c[item_id][0] == "pass"
        buckets[(p1, p2, ps)] += 1
    print(f"- Both ingredients pass -> soup passes: **{buckets[(True, True, True)]}**, soup fails: **{buckets[(True, True, False)]}**")
    print(f"- Exactly one ingredient passes -> soup passes: **{buckets[(True, False, True)] + buckets[(False, True, True)]}**, "
          f"soup fails: **{buckets[(True, False, False)] + buckets[(False, True, False)]}**")
    print(f"- Both ingredients fail -> soup passes: **{buckets[(False, False, True)]}**, soup fails: **{buckets[(False, False, False)]}**\n")

    print("| Category | `tail1` | `tail2` | Mean(`tail1`,`tail2`) | `soup` | Δ (`soup` − mean) | `best_single` |")
    print("|---|---:|---:|---:|---:|---:|---:|")
    c_t1 = Counter(c for c, _ in t1_c.values())
    c_t2 = Counter(c for c, _ in t2_c.values())
    c_s = Counter(c for c, _ in s_c.values())
    c_bs = Counter(c for c, _ in classified["best_single"].values())
    for k, label in [("pass", "Pass"), *CATEGORIES]:
        m = 0.5 * (c_t1[k] + c_t2[k])
        print(f"| {label} | {c_t1[k]} | {c_t2[k]} | {m:.1f} | {c_s[k]} | {c_s[k] - m:+.1f} | {c_bs[k]} |")


def main():
    action, root_arg = sys.argv[1], sys.argv[2]
    root = Path(root_arg)
    if action == "prepare":
        print(json.dumps(prepare(root), indent=2))
    elif action == "generate":
        generate(root)
    elif action == "analyze":
        analyze(root)
    else:
        raise ValueError(action)


if __name__ == "__main__":
    main()
