"""Use document-local attention for supervised base forwards in the frozen W2 trainer."""

from pathlib import Path
import runpy

import torch


def document_mask(tokens, boundary):
    positions = torch.arange(tokens.size(1), device=tokens.device)
    starts = torch.where(boundary, positions, 0).cummax(dim=1).values
    # SDPA boolean masks mark allowed keys. Every query can attend at least to itself.
    return ((positions >= starts.unsqueeze(-1)) &
            (positions <= positions.view(-1, 1))).unsqueeze(1)


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise RuntimeError(f"Frozen W2 GPT source changed near {old!r}")
    return source.replace(old, new)


def install(bos_token):
    from nanochat import gpt

    path = Path(gpt.__file__)
    original = path.read_text()
    source = original
    source = replace_once(source, "class CausalSelfAttention(nn.Module):", """
from document_train import document_mask


class CausalSelfAttention(nn.Module):""")
    signature = "def forward(self, x, ve, cos_sin, window_size, kv_cache):"
    if source.count(signature) != 2:
        raise RuntimeError("Frozen W2 attention/block signatures changed")
    source = source.replace(signature, signature.replace("kv_cache)", "kv_cache, doc_mask=None)"))
    source = replace_once(
        source,
        "if kv_cache is None:\n            # Training: causal",
        """if doc_mask is not None:
            assert kv_cache is None and window_size[0] >= T
            assert self.n_head == self.n_kv_head
            y = F.scaled_dot_product_attention(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=doc_mask,
            ).transpose(1, 2)
        elif kv_cache is None:
            # Training: causal""",
    )
    source = replace_once(source, "self.attn(norm(x), ve, cos_sin, window_size, kv_cache)",
                           "self.attn(norm(x), ve, cos_sin, window_size, kv_cache, doc_mask)")
    source = replace_once(
        source, "        # Embed the tokens\n",
        f"""        boundary = idx.eq({bos_token}) if targets is not None and kv_cache is None else None
        doc_mask = document_mask(idx, boundary) if boundary is not None else None

        # Embed the tokens
""",
    )
    source = replace_once(
        source,
        "            x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)\n        else:",
        """            if boundary is not None:
                gate = gate.masked_fill(boundary[:, 1:].unsqueeze(-1), 0)
            x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)
        else:""",
    )
    source = replace_once(source, "block(x, ve, cos_sin, self.window_sizes[i], kv_cache)",
                           "block(x, ve, cos_sin, self.window_sizes[i], kv_cache, doc_mask)")
    # This file is pinned by SHA-256 in prepare.sh. Check the accounting source as
    # well, so the isolation adapter cannot silently change the charged budget.
    flops_body = original.split("    def estimate_flops(", 1)[1].split("\n    def ", 1)[0]
    assert flops_body == source.split("    def estimate_flops(", 1)[1].split("\n    def ", 1)[0]
    exec(compile(source, str(path), "exec"), vars(gpt))


if __name__ == "__main__":
    from nanochat.tokenizer import get_tokenizer

    install(get_tokenizer().get_bos_token_id())
    if torch.cuda.is_available():
        # Prevent a fallback that materializes all attention weights at B=32, T=1024.
        torch.backends.cuda.enable_math_sdp(False)
    runpy.run_module("scripts.base_train", run_name="__main__")
