#!/usr/bin/env python3
"""
Consolidate decontamination scan JSONs and recompute model scores with contaminated
validation items excluded.
"""

import argparse
import json
from collections import defaultdict

FAMILY_WEIGHTS = {"math": 0.5, "code": 0.5}

SOURCE_ORDER = [
    "fineweb",
    "finemath_fullbudget",
    "codeparrot_fullbudget",
    "gsm8k",
    "mbpp",
    "tinygsm",
    "metamathqa",
    "magicoder",
    "rl_gsm8k",
    "rl_mbpp",
    "rl_tinygsm",
]

SUBMISSION_SOURCES = [
    "fineweb",
    "finemath_fullbudget",
    "codeparrot_fullbudget",
    "gsm8k",
    "mbpp",
    "tinygsm",
    "metamathqa",
]


def load_records(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def aggregate(records, excluded_ids=frozenset()):
    kept = [r for r in records if r["id"] not in excluded_ids]
    subsets = defaultdict(lambda: [0, 0])
    for r in kept:
        key = (r["family"], r["subset"])
        subsets[key][0] += 1
        subsets[key][1] += int(bool(r["correct"]))

    out_subsets = {}
    families = defaultdict(list)
    for (fam, sub), (n, c) in sorted(subsets.items()):
        acc = c / n if n else 0.0
        out_subsets[f"{fam}/{sub}"] = {"n": n, "correct": c, "accuracy": acc}
        families[fam].append(acc)

    out_families = {fam: sum(accs) / len(accs) for fam, accs in sorted(families.items())}
    tw = sum(FAMILY_WEIGHTS.get(f, 0.0) for f in out_families)
    final_score = sum(FAMILY_WEIGHTS.get(f, 0.0) * acc for f, acc in out_families.items()) / tw if tw > 0 else 0.0
    return {
        "n_total": len(kept),
        "n_excluded": len(records) - len(kept),
        "subsets": out_subsets,
        "families": out_families,
        "final_score": final_score,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scan", nargs="+", required=True)
    parser.add_argument("--w38-s42", required=True)
    parser.add_argument("--w38-s1", default=None)
    parser.add_argument("--w38-s2", default=None)
    parser.add_argument("--soup-preds", nargs="+", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    sources = {}
    for p in args.scan:
        d = json.load(open(p, "r", encoding="utf-8"))
        sources.update(d["sources"])

    print("=== 1. Source Residual Overlap Summary ===")
    header = (
        f"{'Source':<22} {'TrainDocs':>10} {'Removed':>8} {'Pipe':>5} {'Exact':>6} "
        f"{'NG13_P':>6} {'NG13_Q':>6} {'MBPP_EP+A':>9} {'ArithClean':>15} {'Arith+Ans':>13}"
    )
    print(header)
    print("-" * len(header))
    for name in SOURCE_ORDER:
        if name not in sources:
            continue
        s = sources[name]
        dc = s["doc_counts"]
        uv = s["unique_val_items_hit"]
        removed = s["manifest_decontamination"]["removed"]
        exact_n = max(dc["exact_alnum_sub"], dc["exact_ws_sub"], dc["exact_user_turn"])
        mbpp_a = f"{dc['mbpp_ep_plus_assert']} ({len(uv['mbpp_ep_plus_assert'])}/91)"
        arith_c = f"{dc['arith_verbatim_clean']} ({len(uv['arith_verbatim_clean'])}/200)"
        arith_ans = f"{dc['arith_verbatim_with_ans']} ({len(uv['arith_verbatim_with_ans'])}/200)"
        print(
            f"{name:<22} {s['train_docs']:>10,} {removed:>8} {dc['pipeline_repro']:>5} {exact_n:>6} "
            f"{dc['ngram13_prob']:>6} {dc['ngram13_question']:>6} {mbpp_a:>9} {arith_c:>15} {arith_ans:>13}"
        )

    def union_items(src_list, metrics):
        out = set()
        for src in src_list:
            if src not in sources:
                continue
            for mt in metrics:
                out.update(sources[src]["unique_val_items_hit"].get(mt, []))
        return sorted(out)

    sets = {
        "none": [],
        "sub_pipeline_exact_ng13prob": union_items(
            SUBMISSION_SOURCES, ["pipeline_repro", "exact_alnum_sub", "exact_ws_sub", "exact_user_turn", "ngram13_prob"]
        ),
        "sub_mbpp_ep_plus_assert": union_items(SUBMISSION_SOURCES, ["mbpp_ep_plus_assert", "mbpp_ep_plus_call_cmp"]),
        "sub_arith_verbatim_clean": union_items(SUBMISSION_SOURCES, ["arith_verbatim_clean"]),
        "sub_arith_with_ans": union_items(SUBMISSION_SOURCES, ["arith_verbatim_with_ans"]),
        "sft_arith_verbatim_clean": union_items(["gsm8k", "mbpp", "tinygsm", "metamathqa"], ["arith_verbatim_clean"]),
        "sub_all_extended_clean": union_items(
            SUBMISSION_SOURCES,
            [
                "pipeline_repro",
                "exact_alnum_sub",
                "exact_ws_sub",
                "exact_user_turn",
                "ngram13_prob",
                "mbpp_ep_plus_assert",
                "mbpp_ep_plus_call_cmp",
                "arith_verbatim_clean",
            ],
        ),
        "all_sources_extended_clean": union_items(
            SOURCE_ORDER,
            [
                "pipeline_repro",
                "exact_alnum_sub",
                "exact_ws_sub",
                "exact_user_turn",
                "ngram13_prob",
                "mbpp_ep_plus_assert",
                "mbpp_ep_plus_call_cmp",
                "arith_verbatim_clean",
            ],
        ),
    }

    models = [("w38-s42-48.60%", load_records(args.w38_s42))]
    if args.w38_s1:
        models.append(("w38-s1", load_records(args.w38_s1)))
    if args.w38_s2:
        models.append(("w38-s2", load_records(args.w38_s2)))
    for spec in args.soup_preds:
        mname, path = spec.split("=", 1)
        models.append((mname, load_records(path)))

    print("\n=== 2. Score Recomputation Under Contamination Exclusions ===")
    report_models = {}
    for ex_name, ex_list in sets.items():
        ex_set = set(ex_list)
        print(f"\n[{ex_name}] excluded={len(ex_set)}")
        report_models[ex_name] = {}
        soup_scores = []
        w38_scores = []
        for mname, recs in models:
            res = aggregate(recs, ex_set)
            report_models[ex_name][mname] = res
            subs = res["subsets"]
            print(
                f"  {mname:<15s}: final={100*res['final_score']:6.2f}% | "
                f"arith={100*subs['math/arithmetic']['accuracy']:5.2f}% ({subs['math/arithmetic']['correct']}/{subs['math/arithmetic']['n']}) "
                f"gsm8k={100*subs['math/gsm8k_easy']['accuracy']:5.2f}% ({subs['math/gsm8k_easy']['correct']}/{subs['math/gsm8k_easy']['n']}) "
                f"pymath={100*subs['code/python_math']['accuracy']:5.2f}% ({subs['code/python_math']['correct']}/{subs['code/python_math']['n']}) "
                f"mbpp={100*subs['code/mbpp_easy']['accuracy']:5.2f}% ({subs['code/mbpp_easy']['correct']}/{subs['code/mbpp_easy']['n']})"
            )
            if mname.startswith("split2-"):
                soup_scores.append(res["final_score"])
            if mname.startswith("w38-"):
                w38_scores.append(res["final_score"])
        if len(w38_scores) > 1:
            w38_mean = sum(w38_scores) / len(w38_scores)
            report_models[ex_name]["w38-3seed-mean"] = {"final_score": w38_mean}
            print(f"  {'w38-3seed-mean':<15s}: final={100*w38_mean:6.2f}%")
        if soup_scores:
            soup_mean = sum(soup_scores) / len(soup_scores)
            report_models[ex_name]["split2-mean"] = {"final_score": soup_mean}
            print(f"  {'split2-mean':<15s}: final={100*soup_mean:6.2f}%")

    if args.out:
        out_obj = {
            "sources_present": [k for k in SOURCE_ORDER if k in sources],
            "exclusion_sets": {k: {"count": len(v), "items": v} for k, v in sets.items()},
            "models": report_models,
        }
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(out_obj, f, indent=2)
        print(f"\nWrote {args.out}")


if __name__ == "__main__":
    main()
