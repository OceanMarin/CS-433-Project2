"""Run the W2 trainer with whole-document packing on its training stream."""

import runpy

from nanochat import dataloader
from whole_pack import train_loader


def main():
    original = dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit

    def load(tokenizer, B, T, split, mixture, **kwargs):
        if split == "train":
            return train_loader(tokenizer, B, T, split, mixture, **kwargs)
        return original(tokenizer, B, T, split, mixture, **kwargs)

    dataloader.tokenizing_distributed_data_loader_with_state_bos_bestfit = load
    runpy.run_module("scripts.base_train", run_name="__main__")


if __name__ == "__main__":
    main()
