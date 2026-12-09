"""BOS best-fit packing with exact W2 packed target quotas and no lost suffixes."""

from bisect import bisect_left, bisect_right, insort
from collections import Counter, deque
import json
import os
from pathlib import Path

import torch

from nanochat.common import get_dist_info
from nanochat.dataloader import _source_batches


REFERENCE = Path(__file__).with_name("audit.json")
WIDTH = 1024


def reference_quotas(rank):
    reference = json.loads(REFERENCE.read_text())
    return {name: row["packed_targets"] for name, row in reference["per_rank"][rank]["sources"].items()}


def row_plan(quotas):
    # Interleave homogeneous rows by cumulative quota. Reserve every source's
    # integer remainder for the final mixed rows to hit the original exact totals.
    full = {name: count // WIDTH for name, count in quotas.items()}
    used = dict.fromkeys(quotas, 0)
    n_full = sum(full.values())
    for row in range(n_full):
        name = max((key for key in full if used[key] < full[key]),
                   key=lambda key: full[key] * (row + 1) - used[key] * n_full)
        used[name] += 1
        yield [(name, WIDTH)]
    tail = []
    remaining = WIDTH
    for name, quota in quotas.items():
        count = quota - used[name] * WIDTH
        while count:
            size = min(count, remaining)
            tail.append((name, size))
            remaining -= size
            count -= size
            if remaining == 0:
                yield tail
                tail, remaining = [], WIDTH
    assert not tail


class Source:
    def __init__(self, name, tokenizer, batch_size, threads, capacity, token_bytes):
        self.name = name
        self.batches = _source_batches(name, "train", None, batch_size)
        self.tokenizer = tokenizer
        self.threads = threads
        self.capacity = capacity
        self.bytes = token_bytes
        self.pending = deque()
        self.whole = []
        self.long = deque()
        self.sequence = 0
        self.stats = Counter()
        self.state = {"pq_idx": 0, "rg_idx": 0, "epoch": 1}

    def enqueue(self):
        if not self.pending:
            texts, self.state = next(self.batches)
            ids = self.tokenizer.encode(texts, num_threads=self.threads)
            self.pending.extend(ids)
            self.stats["fetched_documents"] += len(ids)
            self.stats["fetched_with_bos"] += sum(len(doc) + 1 for doc in ids)
        doc = self.pending.popleft()
        if len(doc) > self.capacity - 1:
            self.long.append((doc, 0))
        else:
            insort(self.whole, (len(doc) + 1, self.sequence, doc))
            self.sequence += 1

    def whole_fit(self, space):
        limit = bisect_right(self.whole, space, key=lambda item: item[0])
        if not limit:
            return None
        length = self.whole[limit - 1][0]
        if space - length == 1:
            limit = bisect_left(self.whole, length, key=lambda item: item[0])
            if not limit:
                return None
            length = self.whole[limit - 1][0]
        return bisect_left(self.whole, length, key=lambda item: item[0])

    def natural_cut(self, doc, start, space):
        max_body = min(space - 1, len(doc) - start - 1)
        newline = None
        code = self.name == "codeparrot_fullbudget"
        for cut in range(start + max_body, start + max(0, max_body // 2), -1):
            if cut - start == space - 2:
                continue
            if not self.bytes[doc[cut - 1]].endswith(b"\n"):
                continue
            if not code:
                return cut - start, "line"
            if newline is None:
                newline = cut
            first = self.bytes[doc[cut]]
            if first.startswith((b"def", b"async", b"class", b"@")):
                prefix = b"".join(self.bytes[token] for token in doc[cut:cut + 7])
                if prefix.startswith((b"def ", b"async def ", b"class ", b"@")):
                    return cut - start, "code_top_level"
        if newline is not None:
            return newline - start, "line"
        return None

    def piece(self, space):
        while len(self.whole) + len(self.long) < 64:
            self.enqueue()
        whole = self.whole_fit(space)
        if whole is not None and self.whole[whole][0] == space:
            self.stats["whole_short_documents"] += 1
            return self.whole.pop(whole)[2]

        if self.long:
            doc, start = self.long[0]
            width = len(doc) - start + 1
            if width <= space and width != space - 1:
                self.long.popleft()
                self.stats["long_files_finished"] += 1
                self.stats["split_body_targets"] += width - 1
                return doc[start:]
            cut = self.natural_cut(doc, start, space)
            if cut is not None:
                length, kind = cut
                if whole is None or length + 1 >= self.whole[whole][0]:
                    self.long[0] = (doc, start + length)
                    self.stats[f"cuts_{kind}"] += 1
                    self.stats["split_body_targets"] += length
                    return doc[start:start + length]
        if whole is not None:
            self.stats["whole_short_documents"] += 1
            return self.whole.pop(whole)[2]

        # An exact-sized interval from an oversize file can fill any remaining
        # gap while keeping its continuation queued and all short files whole.
        while True:
            for index, (doc, start) in enumerate(self.long):
                end = start + space - 1
                if end > len(doc):
                    continue
                if end == len(doc):
                    del self.long[index]
                    self.stats["long_files_finished"] += 1
                else:
                    self.long[index] = (doc, end)
                    kind = "line" if self.bytes[doc[end - 1]].endswith(b"\n") else "token"
                    self.stats[f"cuts_{kind}"] += 1
                self.stats["split_body_targets"] += end - start
                return doc[start:end]
            self.enqueue()

    def verify_conservation(self):
        buffered = sum(map(len, self.pending)) + sum(len(doc) for _, _, doc in self.whole)
        buffered += sum(len(doc) - start for doc, start in self.long)
        fetched = self.stats["fetched_with_bos"] - self.stats["fetched_documents"]
        self.stats["buffered_body"] = buffered
        self.stats["discarded_body"] = fetched - self.stats["body_targets"] - buffered
        assert self.stats["discarded_body"] == 0, (self.name, self.stats)


def packed_batches(tokenizer, B, T, mixture, quotas, device, tokenizer_batch_size=128, tokenizer_threads=4):
    assert T == WIDTH and sum(quotas.values()) % (B * T) == 0
    assert list(quotas) == [name for name, _ in mixture]
    shapes = (B, T)
    bos = tokenizer.get_bos_token_id()
    token_bytes = [tokenizer.decode_single_token_bytes(index) for index in range(tokenizer.get_vocab_size())]
    sources = {name: Source(name, tokenizer, tokenizer_batch_size, tokenizer_threads, T + 1, token_bytes)
               for name in quotas}
    cpu = torch.empty(2 * B * T, dtype=torch.long, pin_memory=device == "cuda")
    dest = torch.empty_like(cpu, device=device, pin_memory=False)
    inputs, targets = (matrix.view(shapes) for matrix in dest.chunk(2))
    cpu_x, cpu_y = (matrix.view(shapes) for matrix in cpu.chunk(2))
    rows = row_plan(quotas)
    batches = sum(quotas.values()) // (B * T)
    for batch in range(1, batches + 1):
        for row_idx in range(B):
            row = []
            for name, target_count in next(rows):
                source = sources[name]
                space = target_count + (not row)
                assert space >= 2, (name, space)
                while space:
                    ids = source.piece(space)
                    length = len(ids) + 1
                    assert 1 <= length <= space and space - length != 1
                    source.stats["bos_targets"] += bool(row)
                    source.stats["body_targets"] += len(ids)
                    row.append(bos)
                    row.extend(ids)
                    space -= length
                source.stats["packed_targets"] += target_count
            assert len(row) == T + 1
            values = torch.tensor(row, dtype=torch.long)
            cpu_x[row_idx].copy_(values[:-1])
            cpu_y[row_idx].copy_(values[1:])
        dest.copy_(cpu, non_blocking=device == "cuda")
        if batch == batches:
            for source in sources.values():
                source.verify_conservation()
            assert {name: source.stats["packed_targets"] for name, source in sources.items()} == quotas
        state = {
            "sources": {name: dict(source.state) for name, source in sources.items()},
            "tokens": {name: source.stats["fetched_with_bos"] for name, source in sources.items()},
            "packing": {name: dict(source.stats) for name, source in sources.items()},
            "trained_batches": batch,
        }
        yield inputs, targets, state
    # The original trainer prefetches once after the last backward pass and
    # saves the state returned at that prefetch. Preserve the actual final counts.
    yield inputs, targets, state


def train_loader(tokenizer, B, T, split, mixture, device="cuda", resume_state_dict=None):
    assert split == "train" and resume_state_dict is None
    _, rank, _, world_size = get_dist_info()
    assert world_size == 4
    quotas = reference_quotas(rank)
    total = sum(quotas.values()) // (B * T)
    for index, (inputs, targets, state) in enumerate(packed_batches(tokenizer, B, T, mixture, quotas, device), 1):
        if index == total:
            receipt = Path(os.environ["NANOCHAT_BASE_DIR"]).parent / f"packing-rank-{rank}.json"
            receipt.write_text(json.dumps(state, indent=2) + "\n")
        yield inputs, targets, state
