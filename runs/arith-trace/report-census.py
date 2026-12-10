"""Render a receipt for the exact loader-visible target census."""

from collections import Counter
import json
from pathlib import Path
import sys

from report import header, line


FIELDS = ("rows", "assistant_targets", "complete", "short_16", "short_32", "short_48",
          "direct_48", "tool_rows", "attempts", "subtraction_calls", "negative_subtraction",
          "numeric_operand_calls", "operand_order", "reverse_order", "marked_final_with_return",
          "last_return_copied", "tool_rows_short48", "negative_subtraction_short48",
          "metamath_text", "metamath_text_short48", "tinygsm_code", "tinygsm_code_short48")


def render(root):
    print("\n## Consumed SFT targets\n")
    for phase in ("parent", "tail"):
        path = root / "census" / f"{phase}.json"
        if not path.exists():
            print(f"{phase} census is pending.\n")
            continue
        receipt = json.loads(path.read_text())
        print(f"### {phase.title()}, {receipt['positions']} positions, {receipt['steps']} updates\n")
        print(f"Six seeded passes through the recorded training schedule. Mixture {receipt['description']}.\n")
        header(["Seed", "Source", *FIELDS])
        totals = {}
        for seed, sources in receipt["seeds"].items():
            for source, counts in sorted(sources.items()):
                totals.setdefault(source, Counter()).update(counts)
                line([seed, source, *(counts.get(field, 0) for field in FIELDS)])
        for source, counts in sorted(totals.items()):
            line(["Pooled", source, *(counts.get(field, 0) for field in FIELDS)])
        print()


if __name__ == "__main__":
    render(Path(sys.argv[1]))
