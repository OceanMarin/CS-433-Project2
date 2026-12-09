"""Enumerate the catalog rows and tokenizer masks used by the historical recipe."""

from collections import Counter
import json
from pathlib import Path
import sys

from nanochat.datapipe import fingerprints
from nanochat.tokenizer import get_tokenizer
from tasks.registry import build_task


MIXTURE = {"gsm8k": 4, "mbpp": 8, "tinygsm": 1, "metamathqa": 0.5}
CONTEXTS = (192, 384, 512)


def audit_source(source, epochs, tokenizer):
    rows, _ = build_task(source)
    repeats, fraction = divmod(epochs, 1)
    selected = len(rows) if repeats else max(1, int(fraction * len(rows)))
    tool_start = tokenizer.encode_special("<|python_start|>")
    tool_end = tokenizer.encode_special("<|python_end|>")
    all_rows = Counter()
    for capacity in CONTEXTS:
        for metric in ("truncated", "no_supervision", "kept_targets", "tool_cut_or_removed"):
            all_rows[f"{metric}_{capacity}"] = 0
    example = None
    for i in range(selected):
        conversation = rows[i]
        # The training loader asks for L+1 rendered tokens and shifts the
        # mask to targets. Using a very high cap here exposes the original mask.
        ids, mask = tokenizer.render_conversation(conversation, max_tokens=sys.maxsize)
        end_count = ids.count(tool_end)
        all_rows["rows"] += 1
        all_rows["original_targets"] += sum(mask[1:])
        all_rows["tool_rows"] += tool_start in ids
        all_rows["tool_calls"] += end_count
        for capacity in CONTEXTS:
            limit = capacity + 1
            targets = sum(mask[1:limit])
            all_rows[f"truncated_{capacity}"] += len(ids) > limit
            all_rows[f"no_supervision_{capacity}"] += targets == 0
            all_rows[f"kept_targets_{capacity}"] += targets
            all_rows[f"tool_cut_or_removed_{capacity}"] += ids[:limit].count(tool_end) < end_count
        if example is None and (source == "mbpp" or (source == "gsm8k" and len(ids) > 193)):
            example = {
                "row_index": i, "full_tokens": len(ids),
                "prompt": conversation["messages"][0]["content"],
                "full_reply": tokenizer.decode(ids[ids.index(tokenizer.encode_special("<|assistant_start|>")) + 1:]),
                "rendered_tail_at_192": tokenizer.decode(ids[max(0, min(len(ids), 193) - 45):193]),
            }
    return {"records_in_source": len(rows), "repeats": int(max(1, repeats)),
            "counts": dict(all_rows), "example": example}


if __name__ == "__main__":
    tokenizer = get_tokenizer()
    result = {"sources": {}, "fingerprints": fingerprints(list(MIXTURE), "sft")}
    for name, epochs in MIXTURE.items():
        result["sources"][name] = audit_source(name, epochs, tokenizer)
        print(name, result["sources"][name]["counts"], flush=True)
    Path(sys.argv[1]).write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
