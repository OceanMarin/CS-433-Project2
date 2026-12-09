"""Audit retained corpus volumes with the fixed tokenizer and check held-out identities."""

import json
from pathlib import Path
import sys

import pyarrow.parquet as pq

from nanochat.tokenizer import get_tokenizer
from selection_filters import document_key


def main(corpus, protected_path):
    protected = {bytes.fromhex(key) for keys in json.loads(protected_path.read_text()).values() for key in keys}
    tokenizer = get_tokenizer()
    results = {}
    for arm in ("rule", "model"):
        path = corpus / "data" / f"fineweb_selection_{arm}"
        manifest = json.loads((path / "manifest.json").read_text())
        documents = tokens = capped = 0
        for shard in sorted((path / "train").glob("*.parquet")):
            for batch in pq.ParquetFile(shard).iter_batches(batch_size=512, columns=["text"]):
                texts = batch.column(0).to_pylist()
                if any(document_key(doc) in protected for doc in texts):
                    raise ValueError(f"Protected held-out document found in {arm} training data")
                sizes = [len(ids) + 1 for ids in tokenizer.encode(texts, num_threads=8)]
                documents += len(sizes)
                tokens += sum(sizes)
                capped += sum(min(1025, size) for size in sizes)
        if documents != manifest["counts"]["train"]:
            raise ValueError(f"Training count mismatch in {arm}")
        results[arm] = {"counts": manifest["counts"], "fingerprint": manifest["fingerprint"],
                        "bpe_tokens_with_bos": tokens, "capped_positions_at_1025": capped,
                        "data_flops": manifest["data_flops"], "protected_matches": 0}
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
