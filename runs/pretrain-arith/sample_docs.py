"""Print the audited 20-document sample with its verified equations and an excerpt around the first one."""

import json
from pathlib import Path
import sys

import pyarrow.parquet as pq

from arith_selection import EQUATION, OPS, arithmetic, key
from fractions import Fraction


def verified(document):
    for match in EQUATION.finditer(document):
        left, symbol, right, result = match.groups()
        a, b, c = (Fraction(value.replace("−", "-")) for value in (left, right, result))
        operation = OPS[symbol]
        if operation.__name__ == "truediv" and b == 0:
            continue
        if operation(a, b) == c:
            yield match


def main(corpus, audit_path):
    audit = json.loads(Path(audit_path).read_text(encoding="utf-8"))
    for name in ("fineweb_arith", "finemath_arith"):
        wanted = {row["sha256"]: row for row in audit["sources"][name]["sample"]}
        found = {}
        for path in sorted((Path(corpus) / "data" / name / "train").glob("*.parquet")):
            for batch in pq.ParquetFile(path).iter_batches(batch_size=4096, columns=["text"]):
                for document in batch.column(0).to_pylist():
                    digest = key(document).hex()
                    if digest in wanted:
                        found[digest] = document
        for digest, row in wanted.items():
            document = found[digest]
            score, evidence = arithmetic(document)
            matches = list(verified(document))
            first = matches[0].start() if matches else 0
            excerpt = document[max(0, first - 250):first + 250].replace("\n", " / ")
            print(json.dumps({
                "source": name, "sha256": digest[:16], "chars": len(document), "bpe_tokens": row["bpe_tokens"],
                "density_per_kchar": round(1000 * score, 3),
                "evidence": {k: v for k, v in evidence.items() if v},
                "equations": [m.group(0) for m in matches[:6]],
                "title": document[:120].replace("\n", " / "),
                "excerpt": excerpt,
            }, ensure_ascii=False))


if __name__ == "__main__":
    main(*sys.argv[1:])
