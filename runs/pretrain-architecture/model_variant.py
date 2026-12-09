"""Render the study GPT from the frozen model source for experiments and submission."""

import argparse
import importlib.util
from pathlib import Path
import sys

ARMS = ("w2", "swiglu", "shared-ve", "soft-qk")


def render(source, default):
    if default not in ARMS:
        raise ValueError(default)
    replacements = {
        '    window_pattern: str = "SSSL"':
            f'    window_pattern: str = "SSSL"\n    architecture: str = {default!r}',
        "        self.layer_idx = layer_idx":
            "        self.layer_idx = layer_idx\n"
            "        self.qk_scale = 1.0 if config.architecture == 'soft-qk' else 1.2",
        "q = q * 1.2": "q = q * self.qk_scale",
        "k = k * 1.2": "k = k * self.qk_scale",
        "        self.c_fc = Linear(config.n_embd, 4 * config.n_embd, bias=False)\n"
        "        self.c_proj = Linear(4 * config.n_embd, config.n_embd, bias=False)":
            "        self.gated = config.architecture == 'swiglu'\n"
            "        inner = max(64, (8 * config.n_embd // 3) // 64 * 64) if self.gated else 4 * config.n_embd\n"
            "        self.c_fc = Linear(config.n_embd, 2 * inner if self.gated else inner, bias=False)\n"
            "        self.c_proj = Linear(inner, config.n_embd, bias=False)",
        "        x = F.relu(x).square()":
            "        if self.gated:\n"
            "            gate, value = x.chunk(2, dim=-1)\n"
            "            x = F.silu(gate) * value\n"
            "        else:\n"
            "            x = F.relu(x).square()",
        "        self.config = config":
            "        self.config = config\n"
            f"        if config.architecture not in {ARMS!r}:\n"
            "            raise ValueError(config.architecture)",
        "        self.value_embeds = nn.ModuleDict({str(i): nn.Embedding(padded_vocab_size, kv_dim) for i in range(config.n_layer) if has_ve(i, config.n_layer)})":
            "        if config.architecture == 'shared-ve':\n"
            "            self.value_embeds = nn.ModuleDict({'shared': nn.Embedding(padded_vocab_size, kv_dim)})\n"
            "        else:\n"
            "            self.value_embeds = nn.ModuleDict({str(i): nn.Embedding(padded_vocab_size, kv_dim) for i in range(config.n_layer) if has_ve(i, config.n_layer)})",
        "        for i, block in enumerate(self.transformer.h):\n"
        "            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0\n"
        "            ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None":
            "        shared_ve = self.value_embeds['shared'](idx).to(x.dtype) if 'shared' in self.value_embeds else None\n"
            "        for i, block in enumerate(self.transformer.h):\n"
            "            x = self.resid_lambdas[i] * x + self.x0_lambdas[i] * x0\n"
            "            if shared_ve is not None:\n"
            "                ve = shared_ve if block.attn.ve_gate is not None else None\n"
            "            else:\n"
            "                ve = self.value_embeds[str(i)](idx).to(x.dtype) if str(i) in self.value_embeds else None",
    }
    for old, new in replacements.items():
        if source.count(old) != 1:
            raise ValueError(f"Expected one frozen GPT source anchor for {old!r}")
        source = source.replace(old, new)
    return source


def install(default):
    """Install before the stock trainer or checkpoint loader imports nanochat.gpt."""
    name = "nanochat.gpt"
    if name in sys.modules:
        raise RuntimeError("Install the architecture before importing GPT")
    spec = importlib.util.find_spec(name)
    module = importlib.util.module_from_spec(spec)
    source = render(Path(spec.origin).read_text(encoding="utf-8"), default)
    sys.modules[name] = module
    exec(compile(source, spec.origin, "exec"), module.__dict__)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("variant", choices=ARMS)
    parser.add_argument("source", type=Path)
    args = parser.parse_args()
    print(render(args.source.read_text(encoding="utf-8"), args.variant), end="")
