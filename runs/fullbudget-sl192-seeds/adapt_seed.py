"""Add a seed argument to a private copy of Marin's SFT entry point."""

from pathlib import Path
import sys


def adapt(source):
    changes = {
        'ddp, ddp_rank, ddp_local_rank, ddp_world_size, device = compute_init(device_type)': (
            '\ntorch.manual_seed(args.seed)\n'
            'if device_type == "cuda":\n'
            '    torch.cuda.manual_seed(args.seed)'
        ),
        'train_dataset, val_dataset, mixture_desc = build_sft_mixture(args.mixture)': (
            '\n# Keep source membership and held-out order fixed while reordering the training mixture.\n'
            'if args.seed != 42:\n'
            '    order = list(range(len(train_dataset)))\n'
            '    random.Random(args.seed).shuffle(order)\n'
            '    train_dataset.order[:] = order\n'
            'print0(f"SFT seed: {args.seed}")'
        ),
    }
    changes['args = parser.parse_args()'] = ''
    for anchor, suffix in changes.items():
        if source.count(anchor) != 1:
            raise ValueError(f"Expected one occurrence of {anchor!r}")
        replacement = anchor + suffix
        if anchor == 'args = parser.parse_args()':
            replacement = 'parser.add_argument("--seed", type=int, default=42)\n' + anchor
        source = source.replace(anchor, replacement)
    compile(source, 'seeded_sft.py', 'exec')
    return source


if __name__ == '__main__':
    source, target = map(Path, sys.argv[1:])
    target.write_text(adapt(source.read_text(encoding='utf-8')), encoding='utf-8')
