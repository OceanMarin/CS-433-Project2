"""Count tokenizer output over both course builds and sample selected training files."""

from collections import defaultdict
import json
import os
from pathlib import Path
import sys

import pyarrow.parquet as pq

from code_selection import digest, membership, normalized_holdouts, score
from nanochat.datapipe import doc_key
from nanochat.tokenizer import get_tokenizer


def main(output, threads):
    tokenizer = get_tokenizer()
    results = {}
    samples = []
    blocked = membership("excluded")
    selected = membership("selected")
    holdouts = normalized_holdouts()
    for arm in ("selected", "unfiltered"):
        corpus = Path(os.environ["NANOCHAT_BASE_DIR"]) / "data" / f"codeparrot_w18_{arm}"
        manifest = json.loads((corpus / "manifest.json").read_text())
        splits = {}
        for split in ("train", "val"):
            totals = defaultdict(int)
            for shard in sorted((corpus / split).glob("*.parquet")):
                for batch in pq.ParquetFile(shard).iter_batches(batch_size=512, columns=["text"]):
                    texts = batch.column(0).to_pylist()
                    sizes = [len(ids) + 1 for ids in tokenizer.encode(texts, num_threads=threads)]
                    for text, size in zip(texts, sizes):
                        key = digest(text)
                        if key in blocked or doc_key(text) in holdouts:
                            raise ValueError(f"Excluded document in {arm}/{split}: {key.hex()}")
                        if arm == "selected":
                            assert key in selected
                            if split == "train":
                                # Digest prefixes make sampling independent of source iteration order.
                                if len(samples) < 20 or key.hex() < samples[-1]["sha256"]:
                                    samples.append({"sha256": key.hex(), "score": score(text),
                                                    "tokens_with_bos": size, "lines": len(text.splitlines()),
                                                    "excerpt": "\n".join(text.splitlines()[:14])})
                                    samples.sort(key=lambda item: item["sha256"])
                                    del samples[20:]
                        totals["documents"] += 1
                        totals["bpe_tokens"] += size - 1
                        totals["bpe_tokens_with_bos"] += size
                        totals["capped_positions_at_1025"] += min(size, 1025)
            assert totals["documents"] == manifest["counts"][split]
            splits[split] = dict(totals)
        results[arm] = {"counts": manifest["counts"], "fingerprint": manifest["fingerprint"],
                        "data_flops": manifest["data_flops"], "splits": splits, "excluded_matches": 0,
                        "normalized_holdouts": len(holdouts),
                        "inputs": manifest["inputs"]}
    assert len(samples) == 20
    for filename, data in (("capacity.json", results), ("samples.json", samples)):
        (output / filename).write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main(Path(sys.argv[1]), int(sys.argv[2]))
