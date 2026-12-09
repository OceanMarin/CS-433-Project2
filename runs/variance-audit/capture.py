"""Record the official solver's raw Arithmetic generations without changing its outputs."""

import argparse
import json
from pathlib import Path
import sys

from scripts import evaluate


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--trace", type=Path, required=True)
    options, args = parser.parse_known_args()
    traces = {}

    class CaptureLM(evaluate.MeteredLM):
        def generate_many(self, prompts, keys, **kwargs):
            generations = super().generate_many(prompts, keys, **kwargs)
            for key, (tokens,) in zip(keys, generations, strict=True):
                if key.startswith("arithmetic/"):
                    traces[key] = self.decode(tokens)
            return generations

    evaluate.MeteredLM = CaptureLM
    sys.argv[:] = ["scripts.evaluate", *args]
    evaluate.main()
    if len(traces) != 200:
        raise ValueError("Expected complete official Arithmetic validation")
    options.trace.write_text(json.dumps(traces) + "\n")


if __name__ == "__main__":
    main()
