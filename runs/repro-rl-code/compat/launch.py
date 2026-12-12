"""Run the historical SFT adapter while keeping the checkout as the cwd."""

import importlib.util
from pathlib import Path

HERE = Path(__file__).resolve().parent
adapter_path = HERE.parents[1] / "sft-combo/trainer.py"
spec = importlib.util.spec_from_file_location("historical_combo_wrapper", adapter_path)
wrapper = importlib.util.module_from_spec(spec)
spec.loader.exec_module(wrapper)
adapt_source = wrapper.adapted_source


def frozen_source(_path):
    return adapt_source(HERE / "scripts/chat_sft.py")


if __name__ == "__main__":
    wrapper.adapted_source = frozen_source
    wrapper.main()
