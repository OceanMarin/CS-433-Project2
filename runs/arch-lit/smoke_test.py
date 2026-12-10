"""Build tiny CPU smoke checkpoints and verify scripts.evaluate + setup_optimizer for an arm."""

import argparse
import os
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
from pathlib import Path
import sys
import torch

from model_variant import ARMS, install


def build_smoke_checkpoint(arm, out_dir):
    install(arm)
    from nanochat.checkpoint_manager import save_checkpoint
    from nanochat.gpt import GPT, GPTConfig
    from nanochat.tokenizer import get_tokenizer

    tokenizer = get_tokenizer()
    cfg = GPTConfig(sequence_len=1024, n_layer=2, n_head=1, n_kv_head=1, n_embd=32,
                    window_pattern="L", architecture=arm)
    model = GPT(cfg)
    model.init_weights()
    # Exercise optimizer parameter grouping + backward step
    model.train()
    opt = model.setup_optimizer()
    x = torch.randint(0, tokenizer.get_vocab_size(), (2, 16))
    loss = model(x, x)
    loss.backward()
    opt.step()
    model.zero_grad(set_to_none=True)
    model.eval()
    # Emit BOS immediately so CPU official evaluation over all 638 items completes in seconds
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
        model.transformer.wte.weight.fill_(1)
        model.resid_lambdas.fill_(1)
        model.lm_head.weight[tokenizer.get_bos_token_id()].fill_(1)
    save_checkpoint(Path(out_dir), 0, model.state_dict(), None, {"model_config": vars(model.config)})


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("out_dir")
    args = parser.parse_args()
    build_smoke_checkpoint(args.arm, args.out_dir)


if __name__ == "__main__":
    main()
