"""Extend the archived seeded trainer to an exact update without changing its LR horizon."""

from pathlib import Path
import sys


def adapt(source):
    anchor = "        if 0 < args.num_iterations * grad_accum_steps <= it and split == \"train\":"
    stop = "            if consumed >= dataset_size:"
    for line in (anchor, stop, "args = parser.parse_args()"):
        assert source.count(line) == 1, line
    source = source.replace("args = parser.parse_args()", (
        'parser.add_argument("--fixed-steps", type=int, required=True)\n'
        "args = parser.parse_args()\n"
        "assert 0 < args.fixed_steps <= args.num_iterations"
    ))
    source = source.replace(anchor, '        if split == "train" and it >= args.fixed_steps * grad_accum_steps:')
    # The existing packer wraps the cursor as before. In fixed-step mode only the horizon ends training.
    source = source.replace(stop + "\n                last_step = True\n", "")
    compile(source, "fixed_sft.py", "exec")
    return source


if __name__ == "__main__":
    src, dst = map(Path, sys.argv[1:])
    dst.write_text(adapt(src.read_text(encoding="utf-8")), encoding="utf-8")
