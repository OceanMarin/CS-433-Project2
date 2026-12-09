"""Build from one catalog stream using the unchanged course pipeline."""

import argparse
import json
from pathlib import Path

import pyarrow.parquet as pq

from code_selection import digest
from nanochat.datapipe import build_source, doc_key
from scripts.prepare_data import check_catalog, pretrain_parts


PROXY_SOURCES = ("fineweb", "finemath_fullbudget", "codeparrot_fullbudget")


def freeze_holdouts(reference, fineweb_val, fixture, output):
    exact = json.loads(fixture.read_text())
    normalized = set()
    for source in PROXY_SOURCES:
        directory = fineweb_val if source == "fineweb" else reference / source / "val"
        paths = sorted(directory.glob("*.parquet"))
        if not paths:
            raise ValueError(f"No held-out parquet files in {directory}")
        texts = [text for path in paths for text in pq.read_table(path, columns=["text"]).column("text").to_pylist()]
        assert {digest(text).hex() for text in texts} == set(exact[source]), source
        normalized.update(map(doc_key, texts))
    output.write_text("".join(f"{key}\n" for key in sorted(normalized)), encoding="ascii")


def combined_part(parts):
    # The course spill reuses a buffered reader across part boundaries. One logical
    # part keeps its original reader lifetime and the exact catalog documents.
    def read():
        for _, rows in parts:
            yield from rows()

    return ({"catalog_parts": [info for info, _ in parts]}, read)


def main(args):
    freeze_holdouts(args.reference, args.fineweb_val, args.fixture, args.output / "normalized-holdouts.keys")
    config = json.loads(args.config.read_text())
    for name, spec in config["pretrain"].items():
        check_catalog("pretrain", name, spec)
        parts, to_doc = pretrain_parts(name, spec, args.workers)
        expected = json.loads((args.reference / "codeparrot_fullbudget/manifest.json").read_text())["inputs"]
        assert [part["url"] for part, _ in parts] == [part["url"] for part in expected]
        build_source(name, "pretrain", spec, [combined_part(parts)], to_doc, ["data/val"],
                     num_workers=args.workers)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for argument in ("reference", "fineweb-val", "fixture", "config", "output"):
        parser.add_argument(f"--{argument}", type=Path, required=True)
    parser.add_argument("--workers", type=int, required=True)
    main(parser.parse_args())
