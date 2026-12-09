# Reproduce the W10 rule-selected FineWeb membership

Run from the repository root on Linux with the project’s Python environment. The command starts with an empty raw-data cache and obtains the first ten FineWeb parquet shards through the course catalog. It checks their URLs in catalog order and their SHA-256 digests before scoring. The frozen `protected.json` fixture contains only the document digests of the three W10 BPB holdouts. The scorer never reads their text.

```bash
export NANOCHAT_BASE_DIR=$(mktemp -d)
export PYTHONPATH="$PWD"
.venv/bin/python runs/pretrain-selection-d14/rule_replay.py \
  --selector runs/pretrain-selection/select.py \
  --config configs/data/pretrain-selection.json \
  --protected runs/pretrain-selection-d14/protected.json \
  --w10-receipt runs/pretrain-selection/evidence/selection/selection.json \
  --catalog-lock runs/pretrain-selection-d14/evidence/audit/catalog-lock.json \
  --output "$NANOCHAT_BASE_DIR/selection" --workers 10
sha256sum "$NANOCHAT_BASE_DIR/selection/rule.keys"
```

The accepted SHA-256 is `0cac50f3388a4d11dfad8762a1a22fedd72ab435c61dd687e0bdeb2d50a524fe`. The result contains 2,602,198 concatenated, lexicographically sorted, 32-byte SHA-256 document keys. Jed job `42587855` reranked the cached catalog parquet files independently and produced a byte-for-byte match to the original W10 key file. The catalog lock records the hashes of those ten files, so a cold download must supply the same bytes before reranking. [Replay evidence](evidence/audit/rule-replay.json)

For identical catalog files and holdout digests, the first eligible row for each text digest determines its score. The selector ranks by descending score and then ascending digest, keeps the first quarter of unique eligible texts, and sorts their digests for serialization. The replay processes returned shards in catalog order even when they finish scoring out of order. The protected digest fixture has SHA-256 `b9bd0c641c21cd8ad16a11c52c9b33fd173a91af27c5048a214abe38e13cfab6`.

To rebuild the training Parquet files with the original course pipeline, supply the replay’s output directory to the existing W10 membership filter.

```bash
export W10_SELECTION_DIR="$NANOCHAT_BASE_DIR/selection"
PYTHONPATH="$PWD:$PWD/runs/pretrain-selection" .venv/bin/python -m scripts.prepare_data \
  --config configs/data/pretrain-selection.json --only fineweb_selection_rule --num-workers 12
```

The expected source fingerprint is `8a8bf3e246f7e8d4997b7937df36b57c2e32dbcf76eefe683d873e4579ea1193`. W10b used this verified W10 build. Its separate 13-gram audit reads the built train and held-out splits and records only counts and matching item IDs. The audit is outside the selection and training code paths.

```bash
.venv/bin/python runs/pretrain-selection-d14/audit_overlap.py \
  "$NANOCHAT_BASE_DIR/data/fineweb_selection_rule" data/val \
  "$NANOCHAT_BASE_DIR/selection/contamination.json" 12
```
