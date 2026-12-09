"""Verify and compare the W17 and W18 base receipts against the frozen W2 receipt."""

import json
import math
from pathlib import Path
import sys


METRICS = (
    ("Two-shot macro %", "fewshot_macro_pct"),
    ("Answer BPB", "answer_macro_bpb"),
    ("Targeted BPB", "target_macro_bpb"),
    ("General BPB", "general_macro_bpb"),
    ("Arithmetic two-shot / 200", None),
    ("MBPP two-shot / 91", None),
    ("Arithmetic-target BPB", "target_arithmetic_bpb"),
    ("Python-target BPB", "target_python_bpb"),
)


def verify_reference(row, reference):
    assert row["probe_sha256"] == reference["probe_sha256"]
    assert row["depth"] == reference["depth"] == 14
    assert row["step"] == reference["step"] == 4737
    assert math.isclose(row["pretrain_flops"], reference["pretrain_flops"], rel_tol=1e-12)
    assert len(row["weights_sha256"]) == 64
    assert len(row["fewshot_items"]) == len(reference["fewshot_items"]) == 638
    fields = ("id", "subset")
    assert {tuple(item[key] for key in fields) for item in row["fewshot_items"]} == {
        tuple(item[key] for key in fields) for item in reference["fewshot_items"]
    }


def show(row):
    counts = {
        subset: sum(item["correct"] for item in row["fewshot_items"] if item["subset"] == subset)
        for subset in ("arithmetic", "mbpp_easy")
    }
    categorical = iter(str(value) for value in counts.values())
    cells = [f"{row['metrics'][key]:.5f}" if key else next(categorical) for _, key in METRICS]
    print("| " + " | ".join([row["base_id"], *cells]) + " |")


def main(root):
    reference = json.loads((root / "scores/0-000.json").read_text(encoding="utf-8"))
    assert reference["base_id"] == "fullbudget-mixture/d14-20-40-40-s42"
    print("| Base | " + " | ".join(label for label, _ in METRICS) + " |")
    print("| --- | " + " | ".join("---:" for _ in METRICS) + " |")
    show({**reference, "base_id": "W2 reference"})
    for filename in ("w17-a.json", "w17-b.json", "w18-A-s42.json", "w18-B-s42.json"):
        row = json.loads((root / "followup" / filename).read_text(encoding="utf-8"))
        verify_reference(row, reference)
        show(row)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
