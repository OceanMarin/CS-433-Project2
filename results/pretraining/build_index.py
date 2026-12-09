"""Rebuild the experiment index from the committed evaluation and checkpoint metadata."""
import csv
import json
import math
from pathlib import Path, PurePosixPath

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SHARED = "/scratch/bche/results/checkpoints"
weight_hashes = {}
for line in (HERE / "base-weights.sha256").read_text().splitlines():
    digest, path = line.split(None, 1)
    weight_hashes[path] = digest
bases = {}
records = []
with (HERE / "sft-weights.csv").open(encoding="utf-8", newline="") as stream:
    sft_weights = {}
    sft_sources = {}
    for row in csv.DictReader(stream):
        name = row["run_id"]
        assert name not in sft_weights, f"Duplicate SFT weight entry: {name}"
        sft_weights[name] = row["kuma_sft_weights"]
        # The original run directory keeps the trainer's model tag; the shared tree is a hard link to it.
        sft_sources[name] = row.get("run_directory_weights") or row["kuma_sft_weights"]
        if row.get("run_directory_weights"):
            shared = PurePosixPath(row["kuma_sft_weights"])
            assert shared.parent == PurePosixPath("/scratch/bche/results/checkpoints/sft", name), shared
            assert shared.name == PurePosixPath(row["run_directory_weights"]).name, shared
indexed_sft_weights = set()


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def relative(path):
    return path.relative_to(ROOT).as_posix()


def write_csv(name, rows):
    with (HERE / name).open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def register(path, study, arm, shared):
    meta = read(path)
    stage, = meta["compute_ledger"]["stages"]
    assert stage["stage"] == "base_train"
    cfg = meta["user_config"]
    uid = stage["uid"]
    assert uid not in bases, f"Duplicate frozen base UID: {uid}"
    bases[uid] = dict(base_id=f"{study}/{arm}", ledger_uid=uid,
        kuma_directory=shared, weights=f"model_{stage['step']:06d}.pt", metadata=relative(path),
        weights_sha256=weight_hashes[f"{shared}/model_{stage['step']:06d}.pt"],
        pretrain_steps=stage["step"], pretrain_flops=stage["flops"],
        pretrain_mixture=json.dumps(stage["mixture"], sort_keys=True),
        depth=cfg["depth"], context=meta["max_seq_len"], batch=meta["batch_size"],
        pretrain_matrix_lr=cfg["matrix_lr"], cooldown_fraction=cfg["warmdown_ratio"],
        pretrain_initialization_seed=cfg.get("init_seed",42))
    return uid


def record(study, name, path, pred, recipe, meta=None, uid=None):
    ev = read(path)
    summary = ev["summary"]
    assert summary["num_problems"] == 638
    if meta:
        checkpoint = read(meta)
        stages = checkpoint["compute_ledger"]["stages"]
        uid = stages[0]["uid"]
        assert checkpoint["compute_ledger"]["train_flops"] == ev["budget"]["total_flops"]
    base = bases[uid] if uid else {}
    is_sft = meta and stages[-1]["stage"] == "sft"
    cfg = checkpoint["user_config"] if is_sft else {}
    weights = sft_weights.get(name, "")
    if weights:
        assert is_sft and pred.is_file(), path
        assert stages[0]["stage"] == "base_train", meta
        assert all(stage["stage"] == "sft" for stage in stages[1:]), meta
        budget = ev["budget"]
        assert budget["pretrain_flops"] == base["pretrain_flops"], path
        assert math.isclose(budget["sft_flops"], sum(stage["flops"] for stage in stages[1:])), path
        weight_path = PurePosixPath(sft_sources[name])
        assert weight_path.is_relative_to("/scratch/bche"), weights
        assert weight_path.name == f"model_{stages[-1]['step']:06d}.pt", weights
        kind, tag, *step = ev["model"].split(":")
        assert kind == "sft" and weight_path.parent.name == tag, weights
        assert not step or step == [str(stages[-1]["step"])], weights
        indexed_sft_weights.add(name)
    if pred.is_file():
        with pred.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        assert len({(r["family"],r["subset"],r["id"]) for r in rows}) == len(rows) == 638
        for key, sub in summary["subsets"].items():
            subset = [r for r in rows if r["family"]+"/"+r["subset"] == key]
            assert len(subset) == sub["n"]
            assert abs(sum(r["correct"] for r in subset)/len(subset)-sub["accuracy"]) < 1e-10
        assert math.isclose(summary["final_score"],
                            sum(sub["accuracy"] for sub in summary["subsets"].values()) /
                            len(summary["subsets"])), path
    records.append(dict(study=study, run_id=name, run_owner="Marin" if study=="team-reference" else "bche", base_id=base.get("base_id",""),
        sft_recipe=recipe, pretrain_steps=base.get("pretrain_steps",""),
        pretrain_mixture=base.get("pretrain_mixture",""), pretrain_matrix_lr=base.get("pretrain_matrix_lr",""),
        pretrain_cooldown=base.get("cooldown_fraction",""), pretrain_seed=base.get("pretrain_initialization_seed",""),
        sft_steps=stages[-1]["step"] if is_sft else (0 if recipe=="base-only" else ""),
        sft_context=checkpoint["max_seq_len"] if is_sft else "",
        sft_matrix_lr_argument=cfg.get("matrix_lr",""), sft_init_lr_fraction=cfg.get("init_lr_frac",""),
        sft_warmdown_fraction=cfg.get("warmdown_ratio",""), sft_mixture=cfg.get("mixture",""), sft_load_optimizer=cfg.get("load_optimizer",""),
        training_flops=ev["budget"]["total_flops"], sft_flops=ev["budget"]["sft_flops"],
        math_pct=100*summary["families"]["math"], code_pct=100*summary["families"]["code"],
        overall_pct=100*summary["final_score"], summary_path=relative(path),
        predictions_path=relative(pred) if pred.is_file() else "", kuma_sft_weights=weights))


# The folder names match the study and arm in the Kuma weight manifest.
for weight_path in sorted(weight_hashes):
    location = Path(weight_path).relative_to(SHARED).parent
    if location.name == "base":
        location = location.parent
    if location.parts[0] == "pretraining":
        location = Path(*location.parts[1:])
    study, arm = location.parts
    folder = HERE / "bases" / location
    uid = register(folder / "base-meta.json", study, arm, Path(weight_path).parent.as_posix())
    for path in sorted(folder.glob("*.json")):
        if path.name.endswith("-meta.json"):
            continue
        assert path.stem.startswith(arm + "_"), f"Unexpected evaluation name: {path}"
        recipe = path.stem[len(arm) + 1:]
        meta = None if recipe == "base" else path.with_name(path.stem+"-meta.json")
        if meta:
            assert read(meta)["compute_ledger"]["stages"][0]["uid"] == uid, path
        else:
            budget = read(path)["budget"]
            assert budget["total_flops"] == budget["pretrain_flops"] == bases[uid]["pretrain_flops"], path
        recipe_label = {"base":"base-only", "sl192":"marin-sl192"}.get(recipe, recipe)
        record(study, f"{study}/{arm}/{recipe}", path, path.with_name(path.stem+"_outputs.jsonl"),
               recipe_label, meta, uid)
assert {relative(path) for path in (HERE/"bases").glob("*/*/base-meta.json")} == {
    base["metadata"] for base in bases.values()
}
for name in ("sl192","sl192_s123"):
    record("team-reference",name,ROOT/(name+".json"),ROOT/(name+"_outputs.jsonl"),"marin-sl192")
assert indexed_sft_weights == sft_weights.keys()
write_csv("checkpoints.csv",list(bases.values()))
write_csv("runs.csv",records)
print(f"Verified {len(records)} evaluations and {len(bases)} base identities.")

