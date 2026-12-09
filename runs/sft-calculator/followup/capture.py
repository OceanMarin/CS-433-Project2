"""Record calculator spans from the official evaluation and retain math output for diagnosis."""

import argparse
import json
from pathlib import Path
import re
import sys

from scripts import evaluate


SPAN = r"(?:(?!<\|).)*"
CALL = re.compile(r"<\|python_start\|>" + SPAN + r"<\|python_end\|>", re.S)
RETURN = re.compile(r"<\|output_start\|>(" + SPAN + r")<\|output_end\|>", re.S)


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--diagnostics", type=Path, required=True)
    options, args = parser.parse_known_args()
    diagnostic = {}

    class CaptureLM(evaluate.MeteredLM):
        def generate_many(self, prompts, keys, **kwargs):
            results = super().generate_many(prompts, keys, **kwargs)
            for prompt, key, (tokens,) in zip(prompts, keys, results, strict=True):
                if not key.startswith(("arithmetic/", "gsm8k_easy/")):
                    continue
                raw = self.decode(tokens)
                calls = list(CALL.finditer(raw))
                returns = [RETURN.match(raw, call.end()) for call in calls]
                diagnostic[key] = {
                    "calls": len(calls),
                    "returns": [span[1] for span in returns if span],
                    "truncated": len(tokens) == min(evaluate.OFFICIAL_CONFIG["max_new_tokens"],
                                                     self.max_seq_len - len(prompt)),
                }
            return results

    evaluate.MeteredLM = CaptureLM
    sys.argv[:] = ["scripts.evaluate", *args]
    evaluate.main()
    assert len(diagnostic) == 347
    options.diagnostics.write_text(json.dumps(diagnostic, indent=2) + "\n")


if __name__ == "__main__":
    main()
