"""Exercise the actual d14 patch and check compiled CUDA SDPA before training."""

import sys

import torch
from torch.nn import functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

from document_train import document_mask, install
from nanochat import gpt
from nanochat.tokenizer import get_tokenizer


def cpu():
    bos = get_tokenizer().get_bos_token_id()
    torch.manual_seed(42)
    config = gpt.GPTConfig(sequence_len=1024, vocab_size=32768, n_layer=14, n_head=7,
                           n_kv_head=7, n_embd=896, window_pattern="L")
    model = gpt.GPT(config)
    model.init_weights()
    with torch.no_grad():
        model.smear_lambda.fill_(0.2)
        for block in model.transformer.h:
            block.attn.c_proj.weight.normal_(std=0.001)
    charge = model.estimate_flops()
    install(bos)
    isolated = gpt.GPT(config)
    isolated.load_state_dict(model.state_dict(), strict=True)
    tokens = torch.tensor([[bos, 10, 11, 12, bos, 13, 14, 15],
                           [bos, 20, 21, 22, bos, 13, 14, 15]])
    targets = torch.full_like(tokens, 16)
    mask = document_mask(tokens, tokens.eq(bos))
    assert mask.shape == (2, 1, 8, 8)
    assert not mask[:, :, 4:, :4].any() and mask[:, :, 4:, 4:].sum() == 20
    with torch.no_grad():
        original = model(tokens)
        torch.testing.assert_close(original, isolated(tokens), atol=0, rtol=0)
        assert not torch.allclose(original[0, 5:], original[1, 5:])
        losses = isolated(tokens, targets, loss_reduction="none").view_as(tokens)
        torch.testing.assert_close(losses[0, 4:], losses[1, 4:], atol=1e-6, rtol=0)
        first = tokens[:, :4].contiguous()
        first_y = targets[:, :4].contiguous()
        torch.testing.assert_close(model(first, first_y), isolated(first, first_y), atol=1e-6, rtol=0)
    assert isolated.estimate_flops() == charge
    print(f"CPU d14 isolation, single-document loss, inference, and charge verified ({charge} FLOPs/position)")


def cuda():
    from nanochat.common import COMPUTE_DTYPE

    def attention(x, tokens):
        mask = document_mask(tokens, tokens.eq(0))
        return F.scaled_dot_product_attention(x, x, x, attn_mask=mask)

    batch, heads, length, head_dim = 32, 7, 1024, 128
    x = torch.randn(batch, length, heads, head_dim, device="cuda", dtype=COMPUTE_DTYPE)
    x = x.transpose(1, 2).requires_grad_()
    tokens = torch.ones(batch, length, dtype=torch.long, device="cuda")
    tokens[:, ::301] = 0
    with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):
        y = torch.compile(attention, dynamic=False, fullgraph=True)(x, tokens)
        y.float().square().mean().backward()
        assert torch.isfinite(y).all() and torch.isfinite(x.grad).all()
    print(f"Compiled masked efficient SDPA forward/backward verified at {batch} × {heads} × {length} × {head_dim}")


if __name__ == "__main__":
    (cuda if sys.argv[1:] == ["cuda"] else cpu)()
