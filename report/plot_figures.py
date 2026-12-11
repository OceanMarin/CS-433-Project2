"""Render the report plots from fixed, committed RESULTS tables."""
from pathlib import Path
import re
import subprocess

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "figures"
REVISION = "f45778632b80707f13151a87133b20203a76b678"


def study(path):
    return subprocess.check_output(
        ["git", "show", f"{REVISION}:runs/{path}/RESULTS.md"], cwd=ROOT, encoding="utf-8"
    )


def row(document, *prefix):
    for line in document.splitlines():
        if line.startswith("|"):
            cells = [cell.strip().replace("**", "").replace("\x60", "") for cell in line.split("|")[1:-1]]
            if cells[:len(prefix)] == list(prefix):
                return cells
    raise ValueError(f"No source table row for {prefix}")


def number(cell):
    return float(re.match(r"[+-]?\d+(?:\.\d+)?", cell)[0])


def save(fig, filename):
    fig.savefig(OUT / filename, bbox_inches="tight", pad_inches=0.03,
                metadata={"CreationDate": None, "ModDate": None})
    plt.close(fig)


def interpolation():
    source = study("soup-interp")
    x = [0, 0.20, 0.35, 0.50, 0.65, 0.80, 1]
    fig, ax = plt.subplots(figsize=(3.35, 1.86), layout="constrained")
    for label, marker, color in (
        ("W41b split2 (3)", "o", "#174a71"),
        ("W51 s123-split2 (3)", "^", "#8f463c"),
        ("W52 split2-t50 (2)", "s", "#34715f"),
    ):
        values = row(source, label, "Overall")[2:9]
        ax.plot(x, [number(cell) for cell in values], marker=marker, color=color,
                label=f"{label.split()[0]} (n={label[-2]})")
    ax.axvline(0.5, color="0.55", ls=":", lw=0.8)
    ax.set(xlabel="Weight on second lineage", ylabel="Overall accuracy (%)",
           xticks=[0, 0.2, 0.5, 0.8, 1])
    ax.legend(loc="lower center", ncol=3, handlelength=1.2, columnspacing=0.8, frameon=False)
    save(fig, "interpolation.pdf")


def tail_lengths():
    screen = study("soup-tail-length")
    followup = study("weight-averaging/w52/w52b")
    confirmation = study("weight-averaging/w41b/extension")
    fig, ax = plt.subplots(figsize=(3.35, 1.86), layout="constrained")
    six_steps = [25, 50]
    six_scores = [number(row(confirmation, "Combined tail-25")[2]),
                  number(row(followup, "w2-split2-t50", "6")[2])]
    other_steps = [35, 75, 100, 150]
    other_scores = [number(row(screen, "t35", "2", "Overall")[3]),
                    number(row(followup, "w2-split2-t75", "3")[2]),
                    number(row(screen, "t100", "2", "Overall")[3]),
                    number(row(screen, "t150", "2", "Overall")[3])]
    ax.scatter(six_steps, six_scores, s=22, color="#174a71", label="Six soups")
    ax.scatter(other_steps, other_scores, s=23, marker="s", edgecolor="#8f463c",
               facecolor="white", label="Two or three soups")
    ax.set(xlabel="Tail updates per lineage", ylabel="Overall accuracy (%)",
           xticks=[25, 50, 75, 100, 150], ylim=(42.4, 49.1))
    ax.legend(loc="lower left", frameon=False, handletextpad=0.2)
    save(fig, "tail-length.pdf")


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    plt.rcParams.update({
        "font.size": 8, "legend.fontsize": 6.8, "lines.linewidth": 1.25,
        "lines.markersize": 3.5, "axes.spines.top": False, "axes.spines.right": False,
        "axes.grid": True, "grid.alpha": 0.22, "axes.axisbelow": True, "pdf.fonttype": 42,
    })
    interpolation()
    tail_lengths()
