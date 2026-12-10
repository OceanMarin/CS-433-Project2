"""Plan, verify, and execute float64 linear weight interpolation evaluations."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


CAP = 3 * 10**18
WEIGHTS = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0)
EXPECTED_FLOPS = 2_999_941_072_080_076_800
BRANCH_FLOPS = 2_915_028_625_006_264_320

SCRATCH = Path("/scratch/bche")
ARCHIVE_W41 = SCRATCH / "results/checkpoints/sft/weight-averaging"
ARCHIVE_W52 = SCRATCH / "results/checkpoints/sft/weight-averaging-w52"
RUN_W41B = SCRATCH / "cs433-weight-averaging-6a85a28-w41b"
RUN_W51 = SCRATCH / "cs433-weight-averaging-6a85a28-w51"
RUN_W52 = SCRATCH / "cs433-weight-averaging-0d48585-w52"

SUBSETS = {
    "math/arithmetic": 200,
    "math/gsm8k_easy": 147,
    "code/python_math": 200,
    "code/mbpp_easy": 91,
}


def wtag(w: float) -> str:
    return f"w{round(w * 100):03d}"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def soup_specs() -> list[dict]:
    specs = []
    for rep in (1, 2, 3):
        specs.append({
            "soup_id": f"w41b-split2-r{rep:02d}",
            "recipe": "W41b split2",
            "recipe_key": "w41b-split2",
            "replicate": rep,
            "archive_dir": str(ARCHIVE_W41 / f"split2-r{rep:02d}"),
            "soup_eval_stem": str(RUN_W41B / "results" / f"split2-r{rep:02d}"),
            "reuse_endpoints": False,
        })
    for rep in (1, 2, 3):
        specs.append({
            "soup_id": f"w51-s123-split2-r{rep:02d}",
            "recipe": "W51 s123-split2",
            "recipe_key": "w51-s123-split2",
            "replicate": rep,
            "archive_dir": str(ARCHIVE_W41 / f"w51-s123-split2-r{rep:02d}"),
            "soup_eval_stem": str(RUN_W51 / "results" / f"w51-s123-split2-r{rep:02d}"),
            "reuse_endpoints": True,
        })
    for rep in (1, 2):
        specs.append({
            "soup_id": f"w52-split2-t50-r{rep:02d}",
            "recipe": "W52 split2-t50",
            "recipe_key": "w52-split2-t50",
            "replicate": rep,
            "archive_dir": str(ARCHIVE_W52 / f"split2-t50-r{rep:02d}"),
            "soup_eval_stem": str(RUN_W52 / "results" / f"split2-t50-r{rep:02d}"),
            "reuse_endpoints": False,
        })
    return specs


def interpolate_weights(path_a: Path, path_b: Path, w: float) -> dict:
    """Compute float64-accumulated w * A + (1 - w) * B, matching runs/weight-averaging/soup.py."""
    import torch

    state_a = torch.load(path_a, map_location="cpu", weights_only=True, mmap=True)
    state_b = torch.load(path_b, map_location="cpu", weights_only=True, mmap=True)
    assert state_a.keys() == state_b.keys()
    result = {}
    wa = float(w)
    wb = 1.0 - wa
    for key, tensor_a in state_a.items():
        tensor_b = state_b[key]
        assert tensor_a.shape == tensor_b.shape and tensor_a.dtype == tensor_b.dtype, key
        if tensor_a.is_floating_point():
            acc = tensor_a.to(torch.float64, copy=True)
            if wa == 0.5:
                acc.add_(tensor_b.to(torch.float64)).div_(2.0)
            else:
                acc.mul_(wa).add_(tensor_b.to(torch.float64), alpha=wb)
            result[key] = acc.to(tensor_a.dtype)
        else:
            assert torch.equal(tensor_a, tensor_b), key
            result[key] = tensor_a.clone()
    return result


def verify_official_eval(stem: Path, expected_flops: float, config: dict) -> dict:
    report = read_json(stem.with_suffix(".json"))
    assert report["suite"] == "data/val", f"{stem}: suite={report['suite']}"
    assert report["config"] == config, f"{stem}: config mismatch"
    budget = report["budget"]
    assert budget["data_flops"] == 0 and budget["rl_flops"] == 0, f"{stem}: non-zero extra flops"
    assert budget["within_budget"] is True and budget["total_flops"] <= CAP
    assert abs(budget["total_flops"] - expected_flops) <= 1024, (
        f"{stem}: expected flops {expected_flops}, got {budget['total_flops']}"
    )
    pred_path = stem.with_suffix(".predictions.jsonl")
    rows = [json.loads(line) for line in pred_path.read_text(encoding="utf-8").splitlines() if line]
    assert len(rows) == sum(SUBSETS.values()) == report["summary"]["num_problems"], f"{stem}: row count"
    return report


def prepare(root: Path) -> None:
    import torch
    from scripts.evaluate import OFFICIAL_CONFIG

    results_dir = root / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    plan_soups = []
    tasks = []
    verified_mid_match = False

    for slot, spec in enumerate(soup_specs()):
        archive_dir = Path(spec["archive_dir"])
        ing_info = read_json(archive_dir / "ingredients.json")
        meta = read_json(archive_dir / "meta_000000.json")
        soup_pt = archive_dir / "model_000000.pt"

        assert ing_info["status"] == "within strict cap"
        assert ing_info["train_flops_exact"] == EXPECTED_FLOPS <= CAP
        assert len(ing_info["ingredients"]) == 2
        assert meta["step"] == 0
        assert meta["weight_average"]["sha256"] == sha256_file(soup_pt)

        ing_a, ing_b = ing_info["ingredients"]
        path_a, sha_a = Path(ing_a["path"]), ing_a["sha256"]
        path_b, sha_b = Path(ing_b["path"]), ing_b["sha256"]
        assert sha256_file(path_a) == sha_a, f"SHA mismatch for {path_a}"
        assert sha256_file(path_b) == sha_b, f"SHA mismatch for {path_b}"

        # Self-test on the first soup: verify float64 midpoint matches published soup bitwise
        # and endpoints match A (w=1) and B (w=0) bitwise.
        if not verified_mid_match:
            pub_state = torch.load(soup_pt, map_location="cpu", weights_only=True, mmap=True)
            mid_state = interpolate_weights(path_a, path_b, 0.5)
            assert mid_state.keys() == pub_state.keys()
            for k in pub_state:
                assert torch.equal(mid_state[k], pub_state[k]), f"w=0.5 mismatch at {k}"
            raw_a = torch.load(path_a, map_location="cpu", weights_only=True, mmap=True)
            raw_b = torch.load(path_b, map_location="cpu", weights_only=True, mmap=True)
            w1_state = interpolate_weights(path_a, path_b, 1.0)
            w0_state = interpolate_weights(path_a, path_b, 0.0)
            for k in raw_a:
                assert torch.equal(w1_state[k], raw_a[k]), f"w=1.0 mismatch at {k}"
                assert torch.equal(w0_state[k], raw_b[k]), f"w=0.0 mismatch at {k}"
            verified_mid_match = True
            print(f"Verified exact bitwise tensor equality for w=0, 0.5, 1 against {spec['soup_id']}")

        points = []
        missing = []
        for w in WEIGHTS:
            wt = wtag(w)
            stem_out = results_dir / f"{spec['soup_id']}__{wt}"
            reused_stem = None
            expected_flops = EXPECTED_FLOPS
            if w == 0.5:
                reused_stem = Path(spec["soup_eval_stem"])
            elif spec["reuse_endpoints"] and w in (0.0, 1.0):
                branch_dir = (path_a if w == 1.0 else path_b).parents[3]
                reused_stem = branch_dir / "tail-25"
                expected_flops = BRANCH_FLOPS

            if reused_stem is not None:
                rep_data = verify_official_eval(reused_stem, expected_flops, OFFICIAL_CONFIG)
                shutil.copy2(reused_stem.with_suffix(".json"), stem_out.with_suffix(".json"))
                shutil.copy2(
                    reused_stem.with_suffix(".predictions.jsonl"),
                    stem_out.with_suffix(".predictions.jsonl"),
                )
                write_json(
                    stem_out.with_suffix(".done"),
                    {
                        "source": "reused",
                        "original_stem": str(reused_stem),
                        "final_score": rep_data["summary"]["final_score"],
                        "expected_flops": expected_flops,
                    },
                )
                points.append({
                    "w": w,
                    "wtag": wt,
                    "source": "reused",
                    "original_stem": str(reused_stem),
                    "expected_flops": expected_flops,
                })
            else:
                points.append({
                    "w": w,
                    "wtag": wt,
                    "source": "evaluated",
                    "original_stem": None,
                    "expected_flops": EXPECTED_FLOPS,
                })
                missing.append({"w": w, "wtag": wt})

        entry = {
            **spec,
            "meta_path": str(archive_dir / "meta_000000.json"),
            "ingredients": [
                {"role": "A (w=1)", "path": str(path_a), "sha256": sha_a},
                {"role": "B (w=0)", "path": str(path_b), "sha256": sha_b},
            ],
            "points": points,
        }
        plan_soups.append(entry)
        tasks.append({
            "slot": slot,
            "soup_id": spec["soup_id"],
            "meta_path": str(archive_dir / "meta_000000.json"),
            "path_a": str(path_a),
            "sha_a": sha_a,
            "path_b": str(path_b),
            "sha_b": sha_b,
            "missing": missing,
        })

    plan = {
        "weights": list(WEIGHTS),
        "eval_config": OFFICIAL_CONFIG,
        "expected_soup_flops": EXPECTED_FLOPS,
        "branch_flops_reused_w51": BRANCH_FLOPS,
        "soups": plan_soups,
        "tasks": tasks,
    }
    write_json(root / "plan.json", plan)
    total_missing = sum(len(t["missing"]) for t in tasks)
    total_points = sum(len(s["points"]) for s in plan_soups)
    print(f"Prepared {len(plan_soups)} soups ({total_points} points: {total_points - total_missing} reused, {total_missing} to evaluate across {len(tasks)} slots)")


def run_slot(root: Path, slot: int, slot_nc: Path) -> None:
    import torch
    from scripts.evaluate import OFFICIAL_CONFIG

    plan = read_json(root / "plan.json")
    assert plan["eval_config"] == OFFICIAL_CONFIG
    task = plan["tasks"][slot]
    assert task["slot"] == slot

    path_a = Path(task["path_a"])
    path_b = Path(task["path_b"])
    assert sha256_file(path_a) == task["sha_a"], f"SHA mismatch for {path_a}"
    assert sha256_file(path_b) == task["sha_b"], f"SHA mismatch for {path_b}"
    base_meta = read_json(Path(task["meta_path"]))

    results_dir = root / "results"
    ckpt_root = slot_nc / "chatsft_checkpoints"

    for item in task["missing"]:
        w = float(item["w"])
        wt = item["wtag"]
        stem = results_dir / f"{task['soup_id']}__{wt}"
        done_path = stem.with_suffix(".done")
        if done_path.exists():
            print(f"[slot {slot}] skipping completed {stem.name}")
            continue

        tag = f"{task['soup_id']}-{wt}"
        ckpt_dir = ckpt_root / tag
        if ckpt_dir.exists():
            shutil.rmtree(ckpt_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)

        print(f"[slot {slot}] interpolating {task['soup_id']} w={w} ({wt})")
        state = interpolate_weights(path_a, path_b, w)
        pt_path = ckpt_dir / "model_000000.pt"
        torch.save(state, pt_path)
        del state

        interp_meta = dict(base_meta)
        interp_meta["weight_interpolation"] = {
            "soup_id": task["soup_id"],
            "w": w,
            "formula": "w * A + (1 - w) * B (float64 accumulation)",
            "A": {"path": task["path_a"], "sha256": task["sha_a"]},
            "B": {"path": task["path_b"], "sha256": task["sha_b"]},
            "train_flops_exact": EXPECTED_FLOPS,
        }
        write_json(ckpt_dir / "meta_000000.json", interp_meta)

        cmd = [
            sys.executable,
            "-m",
            "scripts.evaluate",
            "--model",
            f"sft:{tag}:0",
            "--output",
            str(stem.with_suffix(".json")),
            "--save-outputs",
            str(stem.with_suffix(".predictions.jsonl")),
        ]
        subprocess.run(cmd, check=True)
        rep_data = verify_official_eval(stem, EXPECTED_FLOPS, OFFICIAL_CONFIG)
        write_json(
            done_path,
            {
                "source": "evaluated",
                "soup_id": task["soup_id"],
                "w": w,
                "wtag": wt,
                "final_score": rep_data["summary"]["final_score"],
                "expected_flops": EXPECTED_FLOPS,
            },
        )
        shutil.rmtree(ckpt_dir)
        print(f"[slot {slot}] completed {stem.name}: {rep_data['summary']['final_score']:.4%}")


def main() -> None:
    if len(sys.argv) < 3:
        raise SystemExit("Usage: design.py <root> <prepare|count|run> [...]")
    root = Path(sys.argv[1])
    cmd = sys.argv[2]
    if cmd == "prepare":
        prepare(root)
    elif cmd == "count":
        print(len(read_json(root / "plan.json")["tasks"]))
    elif cmd == "run":
        slot = int(sys.argv[3])
        slot_nc = Path(sys.argv[4])
        run_slot(root, slot, slot_nc)
    else:
        raise SystemExit(f"Unknown command: {cmd}")


if __name__ == "__main__":
    main()
