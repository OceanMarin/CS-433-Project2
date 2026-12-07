"""Rebuild the experiment index from the committed evaluation and checkpoint metadata."""
import csv
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SHARED = "/scratch/bche/results/checkpoints"
weight_hashes = {}
for line in (HERE / "base-weights.sha256").read_text().splitlines():
    digest, path = line.split(None, 1)
    weight_hashes[path] = digest
bases = {}
records = []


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
    bases[uid] = dict(base_id=f"{study}/{arm}", ledger_uid=uid,
        kuma_directory=shared, weights=f"model_{stage['step']:06d}.pt", metadata=relative(path),
        weights_sha256=weight_hashes[f"{shared}/model_{stage['step']:06d}.pt"],
        pretrain_steps=stage["step"], pretrain_flops=stage["flops"],
        pretrain_mixture=json.dumps(stage["mixture"], sort_keys=True),
        depth=cfg["depth"], context=meta["max_seq_len"], batch=meta["batch_size"],
        pretrain_matrix_lr=cfg["matrix_lr"], cooldown_fraction=cfg["warmdown_ratio"],
        pretrain_initialization_seed=cfg.get("init_seed",42))
    return uid


alloc = HERE / "allocation/evaluations"
for path in sorted(alloc.glob("*/*/base-metadata.json")):
    arm, study = path.parent.name, path.parent.parent.name
    register(path, study, arm, f"{SHARED}/{study}/{arm}/base")

evdir = HERE / "evaluations"
for path in sorted(evdir.glob("*/*/base-meta_*.json")):
    arm, study = path.parent.name, path.parent.parent.name
    register(path, study, arm, f"{SHARED}/pretraining/{study}/{arm}")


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
    if pred.is_file():
        with pred.open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        assert len({(r["family"],r["subset"],r["id"]) for r in rows}) == len(rows) == 638
        for key, sub in summary["subsets"].items():
            subset = [r for r in rows if r["family"]+"/"+r["subset"] == key]
            assert len(subset) == sub["n"]
            assert abs(sum(r["correct"] for r in subset)/len(subset)-sub["accuracy"]) < 1e-10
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
        predictions_path=relative(pred) if pred.is_file() else ""))


for path in sorted(alloc.glob("*/*/evaluation.json")):
    study = path.parent.parent.name
    record(study,path.parent.name,path,path.with_name("predictions.jsonl"),
        "original-baseline" if study=="baseline" else "fixed-allocation",
        path.with_name("checkpoint-metadata.json"))

for path in sorted(evdir.glob("*/*/*.json")):
    if "summary" not in read(path):
        continue
    arm, study = path.parent.name, path.parent.parent.name
    pred = path.with_name(path.stem+"_outputs.jsonl")
    if study=="marin":
        record(study,arm,path,pred,"marin-sl192",next(path.parent.glob("meta_*.json")))
    elif arm=="control" and study=="mixture":
        uid=next(k for k,b in bases.items() if b["base_id"]=="refinement/pre2457_sft147")
        record(study,path.stem,path,pred,"base-only",uid=uid)
    else:
        phase=path.stem.rsplit("_",1)[-1]
        record(study,path.stem,path,pred,"base-only" if phase=="base" else "fixed147",
               next(path.parent.glob(phase+"-meta_*.json")))
for name in ("sl192","sl192_s123"):
    record("team-reference",name,ROOT/(name+".json"),ROOT/(name+"_outputs.jsonl"),"marin-sl192")
write_csv("checkpoints.csv",list(bases.values()))
write_csv("runs.csv",records)
print(f"Verified {len(records)} evaluations and {len(bases)} base identities.")

