#!/usr/bin/env python
"""
Aggregate + plot all SFT eval results (the evaluate --output JSONs).

Usage (from repo root, venv active):
  python plot_results.py                      # all *.json in $NANOCHAT_BASE_DIR/results
  python plot_results.py results/mm*.json     # an explicit subset of files

Prints a sorted table to stdout and, if matplotlib is available, writes two PNGs
next to the results:
  - plot_subsets.png : grouped bars per subset + final-score line, all experiments
  - plot_dose.png    : metamath dose-response (experiments named mm<tenths>, e.g. mm05=0.5, mm10=1.0)

matplotlib not installed?  ->  uv pip install matplotlib   (table still prints without it)
"""
import glob
import json
import os
import re
import sys

SUBSETS = [("math/arithmetic", "arith"), ("math/gsm8k_easy", "gsm8k"),
           ("code/python_math", "pymath"), ("code/mbpp_easy", "mbpp")]
# experiments whose name doesn't encode the dose but belongs on the dose curve:
DOSE_OVERRIDE = {"ns_metamath_lo": 0.2, "drop_smoltalk": 0.0}


def collect(paths):
    rows = []
    for p in sorted(paths):
        try:
            d = json.load(open(p))
        except Exception:
            continue
        s = d.get("summary", {})
        subs = s.get("subsets", {})
        if "final_score" not in s:
            continue
        name = os.path.basename(p)[:-5]
        r = {"exp": name, "final": round(100 * s["final_score"], 2)}
        for key, short in SUBSETS:
            r[short] = round(100 * subs.get(key, {}).get("accuracy", float("nan")), 2)
        rows.append(r)
    return rows


def dose_of(name):
    if name in DOSE_OVERRIDE:
        return DOSE_OVERRIDE[name]
    m = re.fullmatch(r"mm(\d+)", name)
    return int(m.group(1)) / 10.0 if m else None


def main():
    base = os.environ.get("NANOCHAT_BASE_DIR", ".")
    args = sys.argv[1:]
    paths = args if args else sorted(glob.glob(os.path.join(base, "results", "*.json")))
    rows = collect(paths)
    if not rows:
        print("No result JSONs found. Point me at them or set NANOCHAT_BASE_DIR.")
        return

    cols = ["arith", "gsm8k", "pymath", "mbpp", "final"]
    w = max(len(r["exp"]) for r in rows) + 2
    print(f"{'exp':<{w}}" + "".join(f"{c:>9}" for c in cols))
    print("-" * (w + 9 * len(cols)))
    for r in sorted(rows, key=lambda x: x["final"]):
        print(f"{r['exp']:<{w}}" + "".join(f"{r[c]:>9.2f}" for c in cols))

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import numpy as np
    except ImportError:
        print("\n(matplotlib not installed -> table only. `uv pip install matplotlib` for the PNGs.)")
        return

    outdir = os.path.join(base, "results")

    # --- 1) grouped bars per subset + final line, sorted by final ---
    rs = sorted(rows, key=lambda x: x["final"])
    exps = [r["exp"] for r in rs]
    x = np.arange(len(exps))
    bw = 0.2
    fig, ax = plt.subplots(figsize=(max(8, len(exps) * 0.95), 5.5))
    for i, s in enumerate(["arith", "gsm8k", "pymath", "mbpp"]):
        ax.bar(x + (i - 1.5) * bw, [r[s] for r in rs], bw, label=s)
    ax.plot(x, [r["final"] for r in rs], "k-o", lw=2, label="final")
    ax.set_xticks(x)
    ax.set_xticklabels(exps, rotation=45, ha="right")
    ax.set_ylabel("accuracy %")
    ax.set_title("SFT ablations — per-subset accuracy + final score")
    ax.legend(ncol=5, fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    f1 = os.path.join(outdir, "plot_subsets.png")
    fig.savefig(f1, dpi=130)
    print(f"\nwrote {f1}")

    # --- 2) metamath dose-response, if any dose-tagged runs exist ---
    drows = sorted([(dose_of(r["exp"]), r) for r in rows if dose_of(r["exp"]) is not None])
    if len(drows) >= 3:
        xs = [d for d, _ in drows]
        fig2, ax2 = plt.subplots(figsize=(7, 5))
        for s, lbl in [("arith", "arithmetic"), ("gsm8k", "gsm8k_easy"),
                       ("pymath", "python_math"), ("final", "final")]:
            ax2.plot(xs, [r[s] for _, r in drows], "-o",
                     lw=(2.5 if s == "final" else 1.5), label=lbl)
        ax2.set_xlabel("MetaMathQA mixture weight (dose)")
        ax2.set_ylabel("accuracy %")
        ax2.set_title("MetaMathQA dose-response")
        ax2.legend()
        ax2.grid(alpha=0.3)
        fig2.tight_layout()
        f2 = os.path.join(outdir, "plot_dose.png")
        fig2.savefig(f2, dpi=130)
        print(f"wrote {f2}")


if __name__ == "__main__":
    main()