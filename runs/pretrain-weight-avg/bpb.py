"""Evaluate the W23 checkpoints on finite W2 held-out windows."""

import json
from pathlib import Path
import sys

import heldout_bpb

from average_train import STEPS, VARIANTS


def main(destination):
    tags = ("raw", *VARIANTS, "w2")
    heldout_bpb.MODELS = tags
    temporary = destination.with_suffix(".tmp")
    heldout_bpb.main(temporary, *(f"base:{tag}:{STEPS}" for tag in tags))
    json.loads(temporary.read_text())
    temporary.replace(destination)


if __name__ == "__main__":
    main(Path(sys.argv[1]))
