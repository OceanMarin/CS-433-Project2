"""Run the unchanged course pipeline with one logical catalog part per source."""

import json
from pathlib import Path
import sys

from nanochat.datapipe import build_source
from scripts.prepare_data import check_catalog, pretrain_parts


def combine(parts):
    # The course spill truncates its writer between parts while its buffered reader
    # may retain bytes from the previous part. One catalog stream avoids that reuse.
    def read():
        for _, rows in parts:
            yield from rows()

    return {"catalog_parts": [info for info, _ in parts]}, read


def build(selection, workers):
    config = json.loads((selection / "data-config.json").read_text(encoding="utf-8"))
    receipt = json.loads((selection / "selection.json").read_text(encoding="utf-8"))
    for name, ranked_spec in config["pretrain"].items():
        spec = {**ranked_spec, "notes": f'{ranked_spec["notes"]}; single catalog stream'}
        check_catalog("pretrain", name, spec)
        parts, to_document = pretrain_parts(name, spec, workers)
        expected = [row for row in receipt["inputs"] if row["source"] == spec["registry"]]
        assert [info["url"] for info, _ in parts] == [row["url"] for row in expected]
        verified_parts = [({**info, "sha256": row["sha256"]}, reader)
                          for (info, reader), row in zip(parts, expected)]
        build_source(name, "pretrain", spec, [combine(verified_parts)], to_document, ["data/val"],
                     num_workers=workers)


if __name__ == "__main__":
    directory, workers = sys.argv[1:]
    build(Path(directory), int(workers))
