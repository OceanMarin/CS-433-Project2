"""Apply both W36 interventions before the trainer compiles the model."""

from pathlib import Path
import runpy

from boundaries import install
from nanochat.tokenizer import get_tokenizer


if __name__ == "__main__":
    install(get_tokenizer().get_bos_token_id())
    runpy.run_path(str(Path(__file__).with_name("parity_trainer.py")), run_name="__main__")
