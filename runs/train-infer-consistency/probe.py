"""Measure frozen-weight decode parity and the cost of isolated attention."""

from collections import defaultdict
import json
from pathlib import Path
import statistics
import sys

import torch
from torch.nn.utils.rnn import pad_sequence

from boundaries import install
from nanochat.checkpoint_manager import load_model_spec
from nanochat.common import COMPUTE_DTYPE, compute_init
from nanochat.engine import Engine
from nanochat.flash_attention import USE_FA3
from nanochat.inference import MeteredLM
from tasks.eval_suite import load_suite, public_view


class ObservedPolicy:
    """Observe actual engine logits or substitute full forwards on the same prefixes."""

    def __init__(self, model, prompts, bos, *, full=False, padded=False):
        self.model = model
        self.config = model.config
        self.prompts = [torch.tensor(p, device=model.get_device()) for p in prompts]
        self.prefixes = list(self.prompts)
        self.bos = bos
        self.full = full
        self.padded = padded
        self.prefill = 0
        self.metrics = []

    def get_device(self):
        return self.model.get_device()

    def full_logits(self, prefixes):
        if not self.padded:
            return torch.stack([self.model(p[None])[:, -1, :][0] for p in prefixes])
        batch = pad_sequence(prefixes, batch_first=True, padding_value=self.bos)
        ends = torch.tensor([len(p) - 1 for p in prefixes], device=batch.device)
        return self.model(batch)[torch.arange(len(prefixes), device=batch.device), ends, :]

    def forward(self, ids, kv_cache):
        positions = kv_cache.cache_seqlens.tolist()
        if positions[0] == 0:
            assert torch.equal(ids[0], self.prompts[self.prefill])
            prefixes = [self.prompts[self.prefill]]
            rows = [self.prefill]
            self.prefill += 1
        else:
            assert positions == [len(p) for p in self.prefixes]
            self.prefixes = [torch.cat((p, column)) for p, column in zip(self.prefixes, ids, strict=True)]
            prefixes = self.prefixes
            rows = list(range(len(prefixes)))
        if self.full:
            kv_cache.advance(ids.size(1))
            return self.full_logits(prefixes)[:, None, :]
        actual = self.model.forward(ids, kv_cache=kv_cache)
        self.metrics.append((prefixes.copy(), actual[:, -1, :], rows))
        return actual


def describe(trace, padded, unpadded, limits, completions, terminal_count):
    summary = defaultdict(list)
    first_ties = []
    for prefixes, actual, row_ids in trace:
        cache_positions = [len(p) for p in prefixes]
        padded_logits = padded.full_logits(prefixes)
        full_logits = unpadded.full_logits(prefixes)
        for row, index in enumerate(row_ids):
            generated = cache_positions[row] - len(padded.prompts[index])
            # The engine also computes logits after the final token of each row while peers finish.
            if generated >= min(limits[index], len(completions[index][0]) + terminal_count):
                continue
            reference = full_logits[row]
            for label, candidate in (("kv_vs_full", actual[row]), ("padded_vs_full", padded_logits[row]),
                                     ("kv_vs_padded", actual[row])):
                baseline = padded_logits[row] if label == "kv_vs_padded" else reference
                error = (candidate - baseline).abs()
                top = baseline.topk(2).values
                flip = candidate.argmax() != baseline.argmax()
                group = "prefill" if generated == 0 else "decode"
                summary[f"{group}/{label}"].append((float(error.max()), float(error.mean()), bool(flip)))
                if flip and label == "kv_vs_full":
                    first_ties.append({"row": index, "offset": generated,
                                       "full_margin": float(top[0] - top[1]), "max_error": float(error.max())})
    return {"logits": {key: {"compared": len(values), "max_abs": max(x[0] for x in values),
                              "mean_abs": statistics.mean(x[1] for x in values),
                              "argmax_flips": sum(x[2] for x in values)}
                       for key, values in summary.items()}, "kv_flip_examples": first_ties[:10]}


@torch.inference_mode()
def decode(model, tokenizer):
    bos = tokenizer.get_bos_token_id()
    lm = MeteredLM(model, tokenizer)
    choices = defaultdict(list)
    for item in load_suite("data/val"):
        choices[item["subset"]].append((item["id"], lm.render_chat(public_view(item)["question"])))
    sample = []
    for subset in sorted(choices):
        by_length = sorted(choices[subset], key=lambda item: (len(item[1]), item[0]))
        sample.extend([by_length[0], by_length[-1]])
    prompts = [prompt for _, prompt in sample]
    limits = [8, 32, 16, 32, 12, 32, 20, 32]
    modes = {"kv_ragged": {}, "full_padded": {"full": True, "padded": True},
             "full_unpadded": {"full": True}}
    policies = {key: ObservedPolicy(model, prompts, bos, **args) for key, args in modes.items()}
    generated = {key: Engine(policy, tokenizer).generate_multi(prompts, max_tokens=limits, temperature=0)[0]
                 for key, policy in policies.items()}
    single, single_metrics = [], []
    for index, (prompt, limit) in enumerate(zip(prompts, limits, strict=True)):
        policy = ObservedPolicy(model, [prompt], bos)
        outputs, _ = Engine(policy, tokenizer).generate_batch(prompt, max_tokens=limit, temperature=0)
        completion = [outputs[0][len(prompt):]]
        single.append(completion)
        # Uniform-cache logits from the identical prefix, including tool-forced tokens.
        single_metrics.append(
            describe(policy.metrics, policy, policy, [limit], [completion], 1)
        )
    generated["kv_single"] = single
    report = describe(policies["kv_ragged"].metrics, policies["full_padded"], policies["full_unpadded"],
                      limits, generated["kv_ragged"], 1)
    report["single"] = single_metrics
    report["prompts"] = [{"id": name, "prompt": len(prompt), "limit": limit}
                         for (name, prompt), limit in zip(sample, limits, strict=True)]
    report["first_token_difference"] = {
        key: [next((i for i, (a, b) in enumerate(zip(ref[0], actual[0])) if a != b),
                   min(len(ref[0]), len(actual[0])) if ref != actual else None)
              for ref, actual in zip(generated["full_unpadded"], group, strict=True)]
        for key, group in generated.items() if key != "full_unpadded"
    }
    return report


def boundary_check(model, bos, device):
    model.eval()
    first = [bos, 1, 2, 3, 4, 5, 6, 7]
    second = [bos, 8, 9, 10, 11, 12, 13, 14]
    pack = torch.tensor([first + second], device=device)
    altered = pack.clone()
    altered[:, 1:8] += 17
    isolated = torch.tensor([second], device=device)
    with torch.no_grad():
        baseline = model(pack)[:, 8:]
        before = float((baseline - model(altered)[:, 8:]).abs().max())
        ref = model(isolated)
        install(bos)
        packed = model(pack)[:, 8:]
        after = float((packed - model(altered)[:, 8:]).abs().max())
        isolated_error = float((packed - ref).abs().max())
    assert before > 0 and after == 0
    # Shape-specific bf16 kernels can differ slightly from the native causal kernel.
    torch.testing.assert_close(packed, ref, atol=0.15 if device.type == "cuda" else 1e-4, rtol=0.02)
    return {"cross_boundary_max_abs_before": before, "cross_boundary_max_abs_after": after,
            "standalone_max_abs": isolated_error}


def speed(model, tokenizer):
    bos = tokenizer.get_bos_token_id()
    device = model.get_device()
    rng = torch.Generator(device=device).manual_seed(36)
    ids = torch.randint(0, 256, (32, 192), generator=rng, device=device)
    ids[:, 0] = bos
    ids[::2, 106] = bos
    targets = ids.roll(-1, dims=1)
    targets[targets == bos] = -1
    model.train()

    def time():
        compiled = torch.compile(model, dynamic=False)
        times = []
        for _ in range(15):
            model.zero_grad(set_to_none=True)
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            compiled(ids, targets).backward()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
        return {"median_ms": statistics.median(times[5:]), "timings_ms": times[5:]}

    control = time()
    check = boundary_check(model, bos, device)
    model.train()
    torch._dynamo.reset()
    masked = time()
    return {"control": control, "masked": masked, "boundary_check": check,
            "ratio": masked["median_ms"] / control["median_ms"]}


if __name__ == "__main__":
    action, output = sys.argv[1:]
    _, _, _, _, device = compute_init("cpu" if action == "cpu" else "cuda")
    phase = "train" if action == "speed" else "eval"
    model, tokenizer, _ = load_model_spec("sft:t-s1:75", device, phase=phase)
    if action == "cpu":
        result = boundary_check(model, tokenizer.get_bos_token_id(), device)
    elif action == "speed":
        assert not USE_FA3, "The benchmark requires the SDPA backend"
        result = speed(model, tokenizer)
    else:
        if COMPUTE_DTYPE == torch.float32:
            torch.set_float32_matmul_precision("highest")
        result = decode(model, tokenizer)
    receipt = {"dtype": str(COMPUTE_DTYPE), "fa3": USE_FA3, "mode": action, **result}
    Path(output).write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")
