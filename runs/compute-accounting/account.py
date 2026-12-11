"""Summarize Slurm allocation time and committed checkpoint ledgers."""

import argparse
from collections import Counter, defaultdict
from decimal import Decimal
import csv
import hashlib
import io
import json
from pathlib import Path, PurePosixPath
import re
import subprocess

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_REVISION = "4453b3346006e2b98f1f37db603d8d7e2266c1be"
BUDGET = 2_999_941_072_080_076_800
BASE = 2_830_116_177_932_451_840
SFT_STEP = 112_021_697_986_560
PRETRAIN_BATCH = 524_288

NEW_PRETRAIN = (
    ("W35 matched architecture",
     3 * 298_724_527_964_160_000 + 298_651_654_809_452_544 + 2 * BASE,
     "Four completed pilots and two newly trained full bases.",
     "runs/pretrain-architecture/RESULTS.md"),
    ("W47 literature architectures",
     PRETRAIN_BATCH * (2 * 1184 * 1_139_543_640 + 1118 * 1_206_980_184 + 1181 * 1_142_253_144)
     + 2 * BASE + 2_829_658_937_307_955_200,
     "Four completed pilots and three completed full bases. Pilot and full jobs start from scratch.",
     "runs/arch-lit/RESULTS.md"),
)

# Completed panels with study-level ledgers but no machine-readable stage receipts
# in the audited commit. Counts charge only work added outside the UID inventory.
NEW_SFT = (
    ("W41b original split2", 2 * 1516, "Two of the three soups. Archived r01 is in the UID inventory.",
     "runs/weight-averaging/w41b/extension/RESULTS.md"),
    ("W41b extension", 3 * 1516, "Three additional tail-25 soups.",
     "runs/weight-averaging/w41b/extension/RESULTS.md"),
    ("W51 and W51b", 15 * 1516, "Fifteen published soups. Includes all four original arms and the three s123 extensions.",
     "runs/weight-averaging/w51/RESULTS.md"),
    ("W51d shared trunk", 12 * 1516, "Twelve soups, one shared trunk charged per soup. Independent controls reused.",
     "runs/soup-collapse/trunk/RESULTS.md"),
    ("W52", 2 * 1515 + 7 * 1516, "Two parent soups, six other screen soups, one gated tail-50 soup.",
     "runs/weight-averaging/w52/RESULTS.md"),
    ("W52b", 12 * 1516, "Twelve fresh soups. Original W52 controls reused.",
     "runs/weight-averaging/w52/w52b/RESULTS.md"),
    ("W56c tail-length curve", 6 * 1516, "Six fresh length-screen soups.",
     "runs/soup-tail-length/RESULTS.md"),
    ("W57 tail hyperparameters", 3 * (4 * 75 + 100), "Three parents per arm. Four 75-update and one 100-update tail recipes. Shared parents reused.",
     "runs/soup-tail-hparams/RESULTS.md"),
    ("W58 parent-recipe screen", 6 * 1516, "Six fresh s123 parent-recipe soups.",
     "runs/soup-parent-recipe/RESULTS.md"),
    ("W59 reproducibility rerun B", 1516, "Charges the separate rerun once. Packaged rerun A is in the UID inventory.",
     "runs/repro-split2-t50/RESULTS.md"),
)


def git(*args):
    return subprocess.check_output(["git", *args], cwd=ROOT)


def batch_blobs(revision, paths):
    query = "".join(f"{revision}:{path}\n" for path in paths).encode()
    proc = subprocess.run(["git", "cat-file", "--batch"], cwd=ROOT, input=query,
                          capture_output=True, check=True)
    stream = io.BytesIO(proc.stdout)
    for path in paths:
        _, kind, size = stream.readline().decode().split()
        assert kind == "blob", path
        yield path, stream.read(int(size))
        assert stream.read(1) == b"\n"


def ledgers(node):
    if isinstance(node, dict):
        stages = node.get("stages")
        if isinstance(stages, list) and stages and all(isinstance(s, dict) and s.get("uid") for s in stages):
            yield stages
        for value in node.values():
            yield from ledgers(value)
    elif isinstance(node, list):
        for value in node:
            yield from ledgers(value)


def read_csv(revision, name):
    path = f"results/pretraining/{name}.csv"
    return list(csv.DictReader(git("show", f"{revision}:{path}").decode("utf-8-sig").splitlines()))


def ledger_inventory(revision):
    outputs = {r["run_id"]: PurePosixPath(r["run_directory_weights"]).parent.as_posix()
               for r in read_csv(revision, "sft-weights") if r["run_directory_weights"]}
    catalog = {}
    for r in read_csv(revision, "runs"):
        summary = PurePosixPath(r["summary_path"])
        catalog[summary.with_name(summary.stem + "-meta.json").as_posix()] = (
            r["study"], outputs.get(r["run_id"]), r["base_id"], r["sft_recipe"]
        )
    base_rows = read_csv(revision, "checkpoints")
    indexed_bases = {r["ledger_uid"]: r["base_id"].split("/")[0] for r in base_rows}
    # Ledger stage UID is the primary identity, including shared bases and parents.
    records = {}
    sources = defaultdict(set)
    direct = defaultdict(set)
    snapshots = defaultdict(set)
    scanned = git("grep", "-l", '-e', '"stages"', revision, "--", "runs", "results/pretraining")
    paths = sorted({line.split(":", 1)[1] for line in scanned.decode().splitlines()
                    if line.endswith(".json")})
    for path, blob in batch_blobs(revision, paths):
        payload = json.loads(blob, parse_float=Decimal)
        p = PurePosixPath(path)
        study, physical, base_id, recipe = catalog.get(path, (p.parts[1], None, None, None))
        if path.startswith("results/pretraining/bases/") and path not in catalog:
            study = p.parts[3]
        for history in ledgers(payload):
            for stage in history:
                uid = stage["uid"]
                record = (stage["stage"], int(stage["flops"]), stage.get("step"))
                assert records.setdefault(uid, record) == record, (path, uid)
                sources[uid].add(study)
            last = history[-1]
            if payload.get("step") != last.get("step") or "user_config" not in payload:
                continue
            uid = last["uid"]
            direct[uid].add(study)
            if last["stage"] not in {"sft", "rl"}:
                continue
            # Within a trajectory, saved snapshots generate fresh UIDs.
            # A cataloged original output directory is strongest evidence.
            # For uncataloged copies, require a named -tNN snapshot family.
            if physical:
                trajectory = ("path", physical)
            else:
                stem = recipe if recipe else p.stem.removesuffix("-meta")
                stable = re.sub(r"-t\d+$", "", stem)
                if stable == stem:
                    continue
                trajectory = ("named", base_id or p.parent.as_posix(), stable)
            config = json.dumps(payload["user_config"], default=str, sort_keys=True)
            ancestry = tuple(s["uid"] for s in history[:-1])
            snapshots[(trajectory, config, ancestry, last["stage"])].add(uid)

    assert set(indexed_bases) <= records.keys()
    # Union only groups with a single UID at each distinct endpoint. Same-step
    # conflicts can be reruns and remain separate, with the count disclosed.
    links = {uid: uid for uid in records}

    def find(uid):
        while links[uid] != uid:
            uid = links[uid]
        return uid

    conflicts = 0
    for members in snapshots.values():
        if len({records[uid][2] for uid in members}) != len(members):
            conflicts += 1
            continue
        best = max(members, key=lambda uid: records[uid][1])
        for uid in sorted(members):
            left, right = find(uid), find(best)
            if records[left][1] > records[right][1]:
                left, right = right, left
            links[left] = right

    package = json.loads(git("show", f"{revision}:runs/submission-split2-t50/ingredients.json"),
                         parse_float=Decimal)
    package_ledger = next(ledgers(package))
    assert package["train_flops_exact"] == BUDGET
    exact = {s["uid"]: BASE if s["stage"] == "base_train" else SFT_STEP * s["step"]
             for s in package_ledger}
    assert sum(exact.values()) == BUDGET and set(exact) <= records.keys()
    for uid, value in exact.items():
        stage, rounded, step = records[uid]
        assert abs(rounded - value) <= 512, uid
        records[uid] = stage, value, step

    rows = defaultdict(Counter)
    for uid in records:
        if find(uid) != uid:
            continue
        stage, flops, _ = records[uid]
        choices = direct[uid] or sources[uid]
        study = indexed_bases.get(uid) or (next(iter(choices)) if len(choices) == 1
                                           else "Shared producer unresolved")
        if study == "submission-split2":
            study = "W41b original split2"
        elif study == "submission-split2-t50":
            study = "W59 selected package"
        rows[study][stage] += flops
        rows[study]["stages"] += 1
    return rows, len(paths), len(records), conflicts


def job_study(name):
    wave = re.search(r"(?:^|[-_])(w\d+[a-z]?)(?:[-_]|$)", name.lower())
    if wave:
        return wave[1].upper()
    # Names without a wave number retain their literal prefix or known label.
    for prefix in ("cs433-bche-baseline", "cs433-alloc", "cs433-refine", "cs433-cooldown",
                   "d14-check", "rl-scout", "rl-in-budget", "sft-calculator", "fullbudget",
                   "mixture-combo", "mixture-full", "base-selection", "marin"):
        if name.startswith(prefix):
            return prefix
    return name or "Unlabeled"


def allocations(path):
    time, *lines = path.read_text(encoding="utf-8-sig").splitlines()
    canonical = ("\n".join([time, *lines]) + "\n").encode()
    rows = {}
    for line in lines:
        (cluster, sluid, raw_id, task_id, name, state, elapsed, tres, start, end, restarts) = line.split("|")
        elapsed = int(elapsed)
        resources = dict(x.split("=", 1) for x in tres.split(",") if "=" in x)
        typed_gpus = sum(int(n) for key, n in resources.items() if key.startswith("gres/gpu:"))
        gpu_count = int(resources.get("gres/gpu", typed_gpus))
        if typed_gpus:
            assert gpu_count == typed_gpus, (task_id, tres)
        key = (cluster, sluid) if sluid not in {"", "Unknown", "None"} else (cluster, raw_id, start)
        record = (name, state, elapsed, gpu_count, start, end)
        assert rows.setdefault(key, record) == record, key
    by_study = defaultdict(Counter)
    by_state = Counter()
    active = 0
    for name, state, elapsed, gpus, start, end in rows.values():
        if not gpus or not elapsed:
            continue
        row = by_study[job_study(name)]
        row["allocations"] += 1
        row["seconds"] += elapsed * gpus
        row["noncomplete"] += (state != "COMPLETED") * elapsed * gpus
        by_state[state.split()[0]] += elapsed * gpus
        active += state == "RUNNING"
    starts = [r[4] for r in rows.values() if r[4] not in {"Unknown", "None", ""}]
    return time, hashlib.sha256(canonical).hexdigest(), len(rows), min(starts), active, by_study, by_state


def render(revision, path):
    time, digest, n_jobs, first, active, jobs, state = allocations(path)
    rows, n_files, n_uids, conflicts = ledger_inventory(revision)
    components = Counter()
    for row in rows.values():
        components.update(row)
    extra_pretrain = sum(flops for _, flops, _, _ in NEW_PRETRAIN)
    extra_sft = sum(count * SFT_STEP for _, count, _, _ in NEW_SFT)
    known = sum(components[s] for s in ("base_train", "sft", "rl")) + extra_pretrain + extra_sft
    hours = sum(state.values()) / 3600
    print(f"# Exploration compute accounting\n\n"
          f"**{hours:,.2f} allocated GPU-hours** for user bche in account cs-433 through {time}. "
          f"The committed records support an estimated **{known:.4e} training FLOPs** across cataloged work, "
          f"including the submission, or **{known-BUDGET:.4e} FLOPs** after removing the submitted lineage once. "
          f"The FLOP estimate has incomplete coverage and is separate from scheduler allocation time.\n")
    print("## Allocated GPU-hours\n")
    print(f"Slurm queried all visible clusters and returned {n_jobs:,} allocation records. "
          f"The earliest visible start was {first}. {active} GPU allocations were running at the snapshot. "
          "We count elapsed seconds times allocated GPU count, deduplicate allocation records by cluster and SLUID, "
          "and count individual array tasks. Generic and typed GPU TRES are alternative descriptions of the same GPUs. "
          "Hours include launch overhead, idle time, evaluation, failed and cancelled jobs, and elapsed time on running jobs.")
    print(f"\nAllocation snapshot SHA-256 (UTF-8 with LF): {digest}.\n")
    print("| State | GPU-hours |")
    print("|---|---:|")
    for name, seconds in sorted(state.items()):
        print(f"| {name} | {seconds/3600:.2f} |")
    print(f"| **All states** | **{hours:.2f}** |\n")
    print("| Slurm study prefix or job name | GPU allocations with elapsed time | GPU-hours | Noncompleted GPU-hours |")
    print("|---|---:|---:|---:|")
    for name, row in sorted(jobs.items(), key=lambda pair: (-pair[1]["seconds"], pair[0])):
        print(f"| {name} | {row['allocations']} | {row['seconds']/3600:.2f} | {row['noncomplete']/3600:.2f} |")
    print(f"| **Total** | **{sum(x['allocations'] for x in jobs.values())}** | **{hours:.2f}** | "
          f"**{sum(x['noncomplete'] for x in jobs.values())/3600:.2f}** |\n")

    print("## Ledger-attributed training FLOPs\n")
    print(f"Committed revision: {revision}. Scanned {n_files:,} JSON paths with stage lists in "
          f"runs/ and results/pretraining/ and found {n_uids:,} distinct stage UIDs before collapsing snapshot prefixes. "
          "Repeated inherited UIDs, including the shared bases, count once. We keep the longest observed entry "
          "for matching SFT or RL output trajectories with the same ancestry and configuration. "
          f"We kept {conflicts} same-step conflict groups separate because they cannot be uniquely identified as aliases. "
          "The base catalog anchors producer labels. Other entries use the direct checkpoint study when available, "
          "and inherited stages without a single source label appear as unresolved. This table covers committed "
          "team records, which include imported reference artifacts, and has no one-to-one join to Slurm titles.\n")
    print("| Ledger study | Stages | Pretraining FLOPs | SFT FLOPs | RL FLOPs |")
    print("|---|---:|---:|---:|---:|")
    for name, row in sorted(rows.items()):
        print(f"| {name} | {row['stages']} | {row['base_train']:.4e} | {row['sft']:.4e} | {row['rl']:.4e} |")
    print(f"| **Machine-readable subtotal** | **{components['stages']}** | "
          f"**{components['base_train']:.4e}** | **{components['sft']:.4e}** | **{components['rl']:.4e}** |\n")
    print("### Completed panels with text ledgers\n")
    print("We add verified fresh training absent from the machine-readable inventory. "
          "We subtract the one archived W41b soup and the packaged W59 rerun from their respective study counts. "
          "The shared frozen bases and reused parents are already charged where evidenced.\n")
    print("| Study | New SFT updates | FLOPs | Charging rule |")
    print("|---|---:|---:|---|")
    for name, flops, note, source in NEW_PRETRAIN:
        relative = "../" + source.removeprefix("runs/")
        print(f"| [{name}]({relative}) | — | {flops:.4e} | {note} |")
    for name, count, note, source in NEW_SFT:
        relative = "../" + source.removeprefix("runs/")
        print(f"| [{name}]({relative}) | {count:,} | {count*SFT_STEP:.4e} | {note} |")
    print(f"| **Text-ledger subtotal** | | **{extra_pretrain + extra_sft:.4e}** | |\n")
    print(f"- Total evidenced training compute: **{known:.4e} FLOPs**.")
    print(f"- Evidenced exploration after subtracting the exact {BUDGET:,}-FLOP submission lineage once: "
          f"**{known-BUDGET:.4e} FLOPs**.")
    print("\nUnarchived jobs, partial work without a saved ledger, and ambiguous text-only runs are outside the "
          "FLOP estimate. Slurm time includes those allocations if visible. The ledger estimate excludes evaluation "
          "and data-selection compute. No GPU-hour-to-FLOP conversion or estimate of GPU utilization was used.")
    print("\n## Reproduction\n")
    print("From the repository root, capture Slurm through Kuma and run the aggregator. "
          "Running allocations and accounting retention can change the snapshot.\n")
    print("```bash")
    print("ssh kuma 'date -Is; sacct -M all -a -X -D -u bche -A cs-433 -S 1970-01-01 -nP "
          "-o Cluster%30,SLUID%32,JobIDRaw%28,JobID%32,JobName%120,State%35,ElapsedRaw,AllocTRES%250,Start,End,Restarts' "
          "> /tmp/cs433-sacct.psv")
    print("python runs/compute-accounting/account.py /tmp/cs433-sacct.psv")
    print("```")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("sacct_capture", type=Path)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    args = parser.parse_args()
    render(args.revision, args.sacct_capture)
