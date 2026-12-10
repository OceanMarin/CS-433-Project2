"""Select checkpoint steps near 25%, 50%, 75% and the terminal RL dose."""

import json
from pathlib import Path
import sys


def main(directory, math_budget, code_budget):
    checkpoints = []
    for path in sorted(directory.glob("meta_*.json")):
        stage = json.loads(path.read_text())["compute_ledger"]["stages"][-1]
        assert stage["stage"] == "rl"
        checkpoints.append(stage)
    *intermediates, final = checkpoints
    assert final["math_tokens"] >= math_budget and final["code_tokens"] >= code_budget
    assert len(intermediates) >= 3, "Expected at least three intermediate RL checkpoints"

    candidates = intermediates.copy()
    chosen = []
    for fraction in (0.25, 0.50, 0.75):
        target = fraction * (math_budget + code_budget)
        closest = min(candidates, key=lambda row: abs(row["math_tokens"] + row["code_tokens"] - target))
        candidates.remove(closest)
        chosen.append(closest["step"])
    print(*sorted(chosen), final["step"])


if __name__ == "__main__":
    main(Path(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]))
