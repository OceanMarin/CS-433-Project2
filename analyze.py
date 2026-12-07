#!/usr/bin/env python
"""
A0 error analysis for CS-433 P2. Reads an `evaluate --save-outputs` JSONL and prints
per-subset diagnostics. Pure stdlib — run it anywhere (laptop, login node):

    python analyze.py results/base_outputs.jsonl

Each saved record has: id, family, subset, correct, tokens, over_allowance, flops, extracted, output.

Columns:
  acc%    final accuracy (matches the official summary)
  calc%   fraction of outputs that emit a <|python_start|> calculator tool call
  fence%  fraction that emit a ```python code block
          -> for arithmetic / gsm8k_easy this is FORMAT LEAK (code where a bare answer was wanted)
  ####%   fraction that emit the GSM8K '####' answer marker
  tok     mean inference tokens per problem
  trunc%  fraction that hit the inference token allowance (answer likely cut off)
  noextr% fraction where no answer/code could be extracted at all
"""
import json
import re
import sys
from collections import defaultdict

ORDER = ["arithmetic", "gsm8k_easy", "python_math", "mbpp_easy"]


def main(path):
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    by = defaultdict(list)
    for r in rows:
        by[r["subset"]].append(r)

    subsets = ORDER + [s for s in by if s not in ORDER]
    hdr = (f"{'subset':<13}{'n':>5}{'acc%':>7}{'calc%':>7}{'fence%':>7}"
           f"{'####%':>7}{'tok':>6}{'trunc%':>8}{'noextr%':>9}")
    print(hdr)
    print("-" * len(hdr))

    fence_re = re.compile(r"```(?:python|py)?\b")
    for s in subsets:
        rs = by.get(s, [])
        if not rs:
            continue
        n = len(rs)
        out = lambda r: (r.get("output") or "")
        acc = 100 * sum(r["correct"] for r in rs) / n
        calc = 100 * sum("python_start" in out(r) for r in rs) / n
        fence = 100 * sum(bool(fence_re.search(out(r))) for r in rs) / n
        hashes = 100 * sum("####" in out(r) for r in rs) / n
        tok = sum(r["tokens"] for r in rs) / n
        trunc = 100 * sum(bool(r.get("over_allowance")) for r in rs) / n
        noextr = 100 * sum(1 for r in rs if str(r.get("extracted")) in ("", "None")) / n
        print(f"{s:<13}{n:>5}{acc:>7.1f}{calc:>7.1f}{fence:>7.1f}"
              f"{hashes:>7.1f}{tok:>6.0f}{trunc:>8.1f}{noextr:>9.1f}")

    print("\nFor math-family failures, also worth eyeballing a few by hand:")
    print("  python -c \"import json;[print(r['subset'],'|',repr(r['extracted']),'|',r['output'][:200])"
          " for r in map(json.loads,open('%s')) if not r['correct'] and r['family']=='math'][:20]\"" % path)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/base_outputs.jsonl")