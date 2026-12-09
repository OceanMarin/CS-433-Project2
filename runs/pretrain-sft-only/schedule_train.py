"""Run the W2 trainer with W39's stable and warmdown source weights."""

import hashlib
import inspect
import json
import os
from pathlib import Path

from initialize import InitializationAudit, instrument

STEPS = 4737
WARM_DOWN = 0.25
SWITCH = STEPS - round(STEPS * WARM_DOWN)
LANES = 4
BATCH, CONTEXT = 32, 1024
MICROBATCHES = 4  # per rank per update
INITIAL = {"fineweb": 0.2, "finemath_fullbudget": 0.4, "codeparrot_fullbudget": 0.4}
RETAIN_WEB = dict(zip(INITIAL, (0.10, 0.50, 0.40)))
TARGETED = dict(zip(INITIAL, (0.10, 0.45, 0.45)))
ARMS = {"control": (INITIAL, INITIAL), "retain": (INITIAL, RETAIN_WEB),
        "targeted": (TARGETED, RETAIN_WEB)}


def recipe(arm):
    return ARMS[arm.rsplit("-s", 1)[0]]


def phases(arm, end):
    initial, final = recipe(arm)
    if initial == final or end <= SWITCH:
        return [{"updates": end, "source_weights": initial}]
    return [{"updates": SWITCH, "source_weights": initial},
            {"updates": end - SWITCH, "source_weights": final}]


class Annealing:
    def __init__(self, switch_batch, final_batch, initial, final, audit):
        self.switch_batch = switch_batch
        self.final_batch = final_batch
        self.audit = audit
        self.initial = initial
        self.final = final
        self.batch = 0
        self.offsets = None

    def begin_batch(self, tokens, sources, buffered_docs):
        if self.batch == self.switch_batch:
            if self.final != self.initial:
                self.offsets = dict(tokens)
            self.audit("boundary", tokens, sources, buffered_docs)
        self.batch += 1

    def end_batch(self, tokens, sources, buffered_docs):
        if self.batch == self.final_batch:
            self.audit("final", tokens, sources, buffered_docs)

    def choose_source(self, mixture, tokens):
        if self.offsets is not None:
            # Start the quota accounting for the new phase. Keep the iterators
            # and the packer's existing document buffer across the transition.
            mixture = self.final.items()
            tokens = {name: tokens[name] - self.offsets[name] for name in self.final}
        total = sum(tokens.values())
        return max(mixture, key=lambda entry: entry[1] * (total + 1) - tokens[entry[0]])[0]


def scheduled_loader(native):
    source = inspect.getsource(native)
    substitutions = {
        "    buffer_size=1000": "    buffer_size=1000, schedule=None",
        "        total_tokens = sum(source_tokens.values())\n"
        "        name = max(mixture, key=lambda nw: nw[1] * (total_tokens + 1) - source_tokens[nw[0]])[0]":
            "        name = schedule.choose_source(mixture, source_tokens)",
        "    while True:\n        for row_idx in range(B):":
            "    while True:\n"
            "        schedule.begin_batch(source_tokens, source_states, doc_buffer)\n"
            "        for row_idx in range(B):",
        "        yield inputs, targets, state_dict":
            "        schedule.end_batch(source_tokens, source_states, doc_buffer)\n"
            "        yield inputs, targets, state_dict",
    }
    for old, new in substitutions.items():
        if source.count(old) != 1:
            raise ValueError(f"Expected exactly one loader anchor {old!r}")
        source = source.replace(old, new)
    namespace = dict(native.__globals__)
    exec(compile(source, inspect.getsourcefile(native), "exec"), namespace)
    return namespace[native.__name__]


def main():
    from nanochat import compute, dataloader
    from nanochat.common import get_dist_info

    distributed, rank, _, world = get_dist_info()
    assert distributed and world == LANES
    native = dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit
    adapted = scheduled_loader(native)
    path = Path(os.environ["NANOCHAT_BASE_DIR"]).parent
    arm = os.environ["W39_ARM"]
    initial, final = recipe(arm)

    def audit(label, tokens, sources, buffer):
        record = {"fetched_tokens": tokens, "source_state": sources, "buffer_docs": len(buffer),
                  "buffer_sha256": hashlib.sha256(json.dumps(buffer).encode()).hexdigest()}
        (path / f"{label}-rank{rank}.json").write_text(json.dumps(record, indent=2) + "\n")

    def load(tokenizer, B, T, split, mixture, device, **kwargs):
        if split != "train":
            return native(tokenizer, B, T, split, mixture, device=device, **kwargs)
        assert (B, T) == (BATCH, CONTEXT)
        assert dict(mixture) == initial
        assert kwargs.get("resume_state_dict") is None, "This run starts at step zero"
        schedule = Annealing(SWITCH * MICROBATCHES, STEPS * MICROBATCHES, initial, final, audit)
        return adapted(tokenizer, B, T, split, mixture, device=device, schedule=schedule, **kwargs)

    add_stage = compute.ledger_add_stage

    def add_schedule(ledger, stage, flops, **info):
        if stage == "base_train":
            info["mixture_schedule"] = phases(arm, info["step"])
        return add_stage(ledger, stage, flops, **info)

    dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit = load
    compute.ledger_add_stage = add_schedule
    trainer = Path("scripts/base_train.py").resolve()
    code = compile(instrument(trainer.read_text(encoding="utf-8")), str(trainer), "exec")
    exec(code, {"__name__": "__main__", "__file__": str(trainer), "InitializationAudit": InitializationAudit})


if __name__ == "__main__":
    main()
