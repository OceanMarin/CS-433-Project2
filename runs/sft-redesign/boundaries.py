"""Training-only isolated conversation attention on the pinned SFT model."""

import inspect
from textwrap import dedent

import torch

from nanochat import gpt


def patch_forward(cls, replacements, **extra):
    source = dedent(inspect.getsource(cls.forward))
    for old, new in replacements:
        if source.count(old) != 1:
            raise ValueError(f"{cls.__name__}: expected one anchor {old!r}")
        source = source.replace(old, new)
    # Dynamo resolves globals through the function's original module.
    vars(gpt).update(extra)
    methods = {}
    exec(compile(source, cls.forward.__code__.co_filename, "exec"), vars(gpt), methods)
    cls.forward = methods["forward"]


def masked_attention(q, k, v, segment_mask, window_size):
    if window_size[0] >= 0 and window_size[0] < q.shape[1] - 1:
        position = torch.arange(q.shape[1], device=q.device)
        segment_mask = segment_mask & (position[:, None] - position[None, :] <= window_size[0])
    q, k, v = (tensor.transpose(1, 2) for tensor in (q, k, v))
    output = torch.nn.functional.scaled_dot_product_attention(
        q, k, v, attn_mask=segment_mask, enable_gqa=q.size(1) != k.size(1),
    )
    return output.transpose(1, 2)


def install(bos):
    patch_forward(gpt.CausalSelfAttention, [
        ("window_size, kv_cache):", "window_size, kv_cache, segment_mask):"),
        ("if kv_cache is None:", "if segment_mask is not None:\n"
                                 "        y = masked_attention(q, k, v, segment_mask, window_size)\n"
                                 "    elif kv_cache is None:"),
    ], masked_attention=masked_attention)
    patch_forward(gpt.Block, [
        ("window_size, kv_cache):", "window_size, kv_cache, segment_mask):"),
        ("window_size, kv_cache)", "window_size, kv_cache, segment_mask)"),
    ])
    patch_forward(gpt.GPT, [
        ("    # Embed the tokens", """    segment_mask = None
    if kv_cache is None:
        # Every packed conversation begins with BOS. Padding uses BOS in each
        # position and has no supervised targets, so it can attend only to itself.
        position = torch.arange(T, device=idx.device)
        starts = idx == bos
        segment = torch.cummax(torch.where(starts, position, 0), dim=1).values
        local = position - segment
        cos_sin = self.cos[0, local], self.sin[0, local]
        same_conversation = segment[:, :, None] == segment[:, None, :]
        causal = position[:, None] >= position[None, :]
        segment_mask = (same_conversation & causal).unsqueeze(1)

    # Embed the tokens"""),
        ("        x = torch.cat([x[:, :1], x[:, 1:] + gate * x[:, :-1]], dim=1)\n    else:",
         "        # Smear must respect the same boundary as attention.\n"
         "        previous = gate * x[:, :-1]\n"
         "        previous = torch.where(starts[:, 1:, None], 0, previous)\n"
         "        x = torch.cat([x[:, :1], x[:, 1:] + previous], dim=1)\n    else:"),
        ("self.window_sizes[i], kv_cache)", "self.window_sizes[i], kv_cache, segment_mask)"),
    ], bos=bos)
