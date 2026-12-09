"""Capture raw text during the ordinary full-suite, single-GPU evaluation."""

import argparse
import json
from pathlib import Path

import torch

from nanochat.checkpoint_manager import load_model_spec
from nanochat.common import compute_cleanup, compute_init
from nanochat.inference import MeteredLM, load_solver_class
from scripts.evaluate import OFFICIAL_CONFIG, SOLVER, run_suite, summarize
from tasks.eval_suite import load_suite


class CaptureLM(MeteredLM):
    def __init__(self, model, tokenizer):
        super().__init__(model, tokenizer)
        self.raw = {}

    def generate_many(self, prompts, keys, **kwargs):
        results = super().generate_many(prompts, keys, **kwargs)
        for prompt, key, (tokens,) in zip(prompts, keys, results):
            cap = min(OFFICIAL_CONFIG["max_new_tokens"], self.max_seq_len - len(prompt))
            self.raw[key] = {
                "raw": self.decode(tokens), "completion_tokens": len(tokens),
                "prompt_tokens": len(prompt), "generation_limit": cap, "truncated": len(tokens) == cap,
            }
        return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--model", default="sft:cd25:871")
    args = parser.parse_args()
    *_, device = compute_init("cuda")
    model, tokenizer, _ = load_model_spec(args.model, device, phase="eval")
    lm = CaptureLM(model, tokenizer)
    lms = {"policy": lm}
    solver = load_solver_class(SOLVER)(lms, OFFICIAL_CONFIG)
    items = load_suite("data/val")
    reference = {r["id"]: r for r in map(json.loads, args.reference.read_text().splitlines())}
    assert len(items) == len(reference) == 638
    with torch.inference_mode():
        records = run_suite(lms, solver, items)
    assert not any(row["over_allowance"] for row in records)
    differences = [r["id"] for r in records if r["output"] != reference[r["id"]]["output"]]
    print(json.dumps({"summary": summarize(records), "output_disagreements_vs_archive": differences}))
    with args.output.open("w", encoding="utf-8") as out:
        for row in records:
            if row["subset"] != "python_math":
                out.write(json.dumps({**row, **lm.raw[row["id"]]}) + "\n")
    compute_cleanup()


if __name__ == "__main__":
    main()
