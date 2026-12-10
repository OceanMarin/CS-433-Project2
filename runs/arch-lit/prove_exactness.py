"""Prove token-for-token exactness of MeteredLM.generate_many (ragged, batched) vs no-cache full-sequence forward."""

import argparse
from collections import deque
import json
from pathlib import Path

import torch

from model_variant import ARMS, install


def no_cache_decode_trace(model, tokenizer, prompt, max_tokens):
    """Step-by-step full-sequence no-cache greedy decode matching Engine's calculator state machine."""
    get_special = lambda s: tokenizer.encode_special(s)
    python_start = get_special("<|python_start|>")
    python_end = get_special("<|python_end|>")
    output_start = get_special("<|output_start|>")
    output_end = get_special("<|output_end|>")
    assistant_end = get_special("<|assistant_end|>")
    bos = tokenizer.get_bos_token_id()

    from nanochat.engine import use_calculator

    device = model.get_device()
    ids = list(prompt)
    generated = []
    logits_trace = []
    forced = deque()
    in_py = False
    py_tokens = []
    for _ in range(max_tokens):
        x = torch.tensor([ids], dtype=torch.long, device=device)
        with torch.inference_mode():
            step_logits = model(x)[:, -1, :].float()
        logits_trace.append(step_logits[0].cpu())
        sampled = int(torch.argmax(step_logits, dim=-1).item())
        next_tok = forced.popleft() if forced else sampled
        if next_tok == assistant_end or next_tok == bos:
            break
        generated.append(next_tok)
        ids.append(next_tok)
        if next_tok == python_start:
            in_py = True
            py_tokens = []
        elif next_tok == python_end and in_py:
            in_py = False
            if py_tokens:
                res = use_calculator(tokenizer.decode(py_tokens))
                if res is not None:
                    forced.append(output_start)
                    forced.extend(tokenizer.encode(str(res)))
                    forced.append(output_end)
            py_tokens = []
        elif in_py:
            py_tokens.append(next_tok)
    return generated, logits_trace


def build_test_model(arm, device, tokenizer):
    from nanochat.gpt import GPT, GPTConfig

    torch.manual_seed(1234)
    cfg = GPTConfig(sequence_len=512, vocab_size=tokenizer.get_vocab_size(),
                    n_layer=3, n_head=2, n_kv_head=2, n_embd=128, window_pattern="L", architecture=arm)
    model = GPT(cfg).to(device)
    model.init_weights()
    # Non-zero projections & smear so all paths (smear, gated-attn, Canon-A/B/C/D, bigram-hash) contribute.
    with torch.no_grad():
        model.smear_lambda.fill_(0.35)
        torch.nn.init.normal_(model.lm_head.weight, mean=0.0, std=0.1)
        for block in model.transformer.h:
            torch.nn.init.normal_(block.attn.c_proj.weight, mean=0.0, std=0.05)
            torch.nn.init.normal_(block.mlp.c_proj.weight, mean=0.0, std=0.05)
    model.eval()
    return model


def sample_val_prompts(lm, tokenizer, max_per_subset=3):
    from tasks.eval_suite import load_suite

    items = load_suite("data/val")
    by_subset = {}
    for item in items:
        s = item["subset"]
        by_subset.setdefault(s, [])
        if len(by_subset[s]) < max_per_subset:
            by_subset[s].append(item)
    picked = [item for sub in sorted(by_subset) for item in by_subset[sub]]
    prompts = [lm.render_chat(item["question"]) for item in picked]
    keys = [item["id"] for item in picked]
    # Add two extra edge-case prompts: very short 2-token prompt and calculator-like prompt
    bos = tokenizer.get_bos_token_id()
    prompts.append([bos, 42])
    keys.append("edge/short_2tok")
    prompts.append(lm.render_chat("What is 17 * 23?"))
    keys.append("edge/calc_probe")
    return prompts, keys


def verify_arm(arm, device_str="cpu", model_spec=None, max_tokens=24):
    install(arm)
    from nanochat.checkpoint_manager import load_model_spec
    from nanochat.inference import MeteredLM
    from nanochat.tokenizer import get_tokenizer

    device = torch.device(device_str)
    if model_spec is not None:
        model, tokenizer, _ = load_model_spec(model_spec, device, phase="eval")
    else:
        tokenizer = get_tokenizer()
        model = build_test_model(arm, device, tokenizer)

    lm = MeteredLM(model, tokenizer)
    prompts, keys = sample_val_prompts(lm, tokenizer)
    prompt_lens = [len(p) for p in prompts]
    assert len(set(prompt_lens)) > 3, "Need ragged prompt lengths"

    # Batched ragged official solver path
    batched_out = lm.generate_many(prompts, keys, num_samples=1, max_tokens=max_tokens, temperature=0.0)
    batched_seqs = [comps[0] for comps in batched_out]

    # Single-prompt Engine.generate_batch path (exercises KVCache.prefill)
    single_seqs = []
    for p in prompts:
        rows, _ = lm._engine.generate_batch(p, num_samples=2, max_tokens=max_tokens, temperature=0.0, seed=0)
        assert rows[0] == rows[1], f"{arm}: num_samples=2 greedy mismatch"
        single_seqs.append(rows[0][len(p):])

    # No-cache full-sequence reference
    ref_seqs = []
    max_prefill_diff = 0.0
    for p in prompts:
        gen, trace = no_cache_decode_trace(model, tokenizer, p, max_tokens)
        ref_seqs.append(gen)
        # Also verify exact logit agreement on a single-cache forward pass
        from nanochat.engine import KVCache
        from nanochat.common import COMPUTE_DTYPE
        m = model.config
        kv = KVCache(batch_size=1, num_heads=m.n_kv_head, seq_len=len(p) + max_tokens,
                     head_dim=m.n_embd // m.n_head, num_layers=m.n_layer, device=device, dtype=COMPUTE_DTYPE)
        with torch.inference_mode():
            l0 = model(torch.tensor([p], dtype=torch.long, device=device), kv_cache=kv)[:, -1, :].float()[0].cpu()
        diff = float((l0 - trace[0]).abs().max().item())
        max_prefill_diff = max(max_prefill_diff, diff)

    mismatches_batched = [(k, b, r) for k, b, r in zip(keys, batched_seqs, ref_seqs) if b != r]
    mismatches_single = [(k, s, r) for k, s, r in zip(keys, single_seqs, ref_seqs) if s != r]

    report = {
        "arm": arm,
        "device": device_str,
        "num_prompts": len(prompts),
        "prompt_lengths": prompt_lens,
        "max_tokens": max_tokens,
        "batched_exact_matches": len(prompts) - len(mismatches_batched),
        "single_exact_matches": len(prompts) - len(mismatches_single),
        "max_prefill_logit_diff": max_prefill_diff,
        "all_exact": not mismatches_batched and not mismatches_single,
    }
    if not report["all_exact"]:
        report["mismatches_batched"] = [(k, len(b), len(r)) for k, b, r in mismatches_batched[:3]]
        report["mismatches_single"] = [(k, len(s), len(r)) for k, s, r in mismatches_single[:3]]
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--model", default=None)
    parser.add_argument("--max-tokens", type=int, default=24)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    result = verify_arm(args.arm, device_str=args.device, model_spec=args.model, max_tokens=args.max_tokens)
    print(json.dumps(result, indent=2))
    if not result["all_exact"] and not args.report_only:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
