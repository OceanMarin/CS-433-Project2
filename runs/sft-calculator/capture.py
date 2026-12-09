"""Count calculator output spans during the official evaluator's existing generation."""

import argparse
import json
from pathlib import Path
import re
import sys

from scripts import evaluate


CALL = re.compile(r"<\|python_start\|>(?:(?!<\|).)*<\|python_end\|>", re.S)
RETURNED = re.compile(CALL.pattern + r"<\|output_start\|>(?:(?!<\|).)*<\|output_end\|>", re.S)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--diagnostics", type=Path, required=True)
    options, args = parser.parse_known_args()
    diagnostic = {}
    metered_lm = evaluate.MeteredLM

    class CaptureLM(metered_lm):
        def generate_many(self, prompts, keys, **kwargs):
            results = super().generate_many(prompts, keys, **kwargs)
            for key, (tokens,) in zip(keys, results, strict=True):
                if not key.startswith(("arithmetic/", "gsm8k_easy/")):
                    continue
                raw = self.decode(tokens)
                diagnostic[key] = {
                    "markers": "<|python_start|>" in raw or "<|python_end|>" in raw,
                    "calls": len(CALL.findall(raw)),
                    "returned": len(RETURNED.findall(raw)),
                }
            return results

    evaluate.MeteredLM = CaptureLM
    sys.argv[:] = ["scripts.evaluate", *args]
    evaluate.main()
    assert len(diagnostic) == 347
    options.diagnostics.write_text(json.dumps(diagnostic, indent=2) + "\n")


if __name__ == "__main__":
    main()
