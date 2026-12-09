"""Render the W34 reliability gate from read-only study reports."""

import argparse
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
import re
import shlex
import subprocess

HERE = Path(__file__).resolve().parent
RUNS = HERE.parent
SUBSETS = ("Arithmetic", "GSM8K Easy", "Python Math", "MBPP Easy")
SIZES = (200, 147, 200, 91)
SEEDS = ("1", "2", "42")
JOB = re.compile(r"(?<![.\w])\d{7}(?![.\w])")
REMOTE_ROOT = re.compile(r"/scratch/bche/cs433-[a-z0-9_-]+")
COLLECT = re.compile(r"bash (/scratch/bche/cs433-[a-z0-9_-]+)/runner/collect\.sh")


@dataclass(frozen=True)
class Study:
    name: str
    directory: str
    control: str
    arms: dict
    receipt_lines: tuple
    mode: str = "pretrain"


STUDIES = (
    Study("W21", "pretrain-anneal-d14", "20/40/40 control",
          {"0/60/40": (0,), "0/80/20": (0, 1, 2), "0/40/60": (3,)}, ()),
    Study("W23", "pretrain-weight-avg", "raw", {"BPB-selected average": ()},
          ("Pretraining and BPB screen", "Final-recipe SFT and official evaluation")),
    Study("W24", "pretrain-data-budget", "control", {"quality": (0, 1, 2), "fresh": ()},
          ("Control, Quality and Fresh in sequence", "Control SFT, seeds", "Quality SFT, seeds", "Fresh SFT, seeds")),
    Study("W29", "pretrain-doc-packing", "control", {"document": (3,), "packing": (3,)},
          ("W29b extended the still-pending",)),
    Study("W31", "pretrain-mixture-d14", "20/40/40 control", {"40/40/20": (), "10/45/45": (2, 3)},
          ("Pretraining and common BPB. Tasks", "Final recipe SFT and official evaluation. Tasks")),
    Study("W19", "pretrain-opt-d14", "fresh W2 control",
          {f"{arm}-s42": () for arm in "abcd"}, (), "opt"),
    Study("W25b", "rl-in-budget", "control", {"large-code": (), "large-mixed": ()},
          ("Kuma array ",), "rl"),
    Study("W25b stacked", "rl-in-budget", "control", {"stacked": ()}, (), "stacked"),
)


def ssh(command):
    reply = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=10", "kuma", command],
        encoding="utf-8", errors="replace", capture_output=True, timeout=240,
    )
    if reply.returncode:
        lines = (reply.stderr or reply.stdout).splitlines()
        raise RuntimeError(lines[-1] if lines else f"ssh exited {reply.returncode}")
    return reply.stdout


def report_command(root, arguments, folder="runner"):
    if not REMOTE_ROOT.fullmatch(root):
        raise ValueError(f"Invalid scratch root {root}")
    if folder not in {"runner", "recovery"}:
        raise ValueError(f"Invalid runner folder {folder}")
    script = f'source {root}/{folder}/setup.sh && exec "$python" "$runner/{arguments}'
    return "bash -c " + shlex.quote("export PYTHONDONTWRITEBYTECODE=1; " + script)


def report_batch(commands):
    # One login avoids simultaneous connections through Kuma's SSH jump host.
    script = "\n".join(
        f"printf '\\nW34 BEGIN {index}\\n'; {command} 2>&1; printf '\\nW34 END %s\\n' \"$?\""
        for index, command in enumerate(commands.values())
    )
    try:
        output = ssh(script)
    except subprocess.TimeoutExpired as exc:
        output = (exc.stdout or b"").decode("utf-8", errors="replace")
    matches = re.findall(r"(?ms)^W34 BEGIN (\d+)\n(.*?)\nW34 END (\d+)$", output)
    results = {}
    names = list(commands)
    for index, report, status in matches:
        message = next((line for line in reversed(report.splitlines()) if line.strip()), f"exit {status}")
        results[names[int(index)]] = (report, None) if status == "0" else ("", message)
    return {name: results.get(name, ("", "Kuma report did not finish")) for name in commands}


def cells(report):
    for line in report.splitlines():
        if line.startswith("|") and line.endswith("|"):
            yield [cell.strip().strip(chr(96)) for cell in line[1:-1].split("|")]


def decimal(value):
    return Decimal(value.replace("−", "-").removesuffix("%"))


def interval(value):
    return tuple(decimal(part.strip()) for part in value.strip("[]").split(","))


@dataclass(frozen=True)
class Effect:
    overall: Fraction
    item_ci: tuple
    subsets: tuple = ()
    seed_ci: tuple = ()


def scores(rows, arm):
    by_seed = {}
    for row in rows:
        if len(row) >= 8 and row[:2] == [arm, "75"] and row[2] in SEEDS and row[3].endswith("%"):
            # Each printed accuracy uniquely identifies the tally on these subset sizes.
            by_seed[row[2]] = tuple(round(decimal(pct) * size / 100) for pct, size in zip(row[4:8], SIZES))
    if set(by_seed) == set(SEEDS):
        return tuple(sum(by_seed[seed][i] for seed in SEEDS) for i in range(len(SUBSETS)))
    return None


def pretrain_effect(rows, arm, control):
    labels = {arm, f"{arm} − {control}", f"{arm} - {control}"}
    for row in rows:
        if len(row) not in (9, 10) or row[0] not in labels or row[1] != "75" or not row[3].startswith("["):
            continue
        candidate, baseline = scores(rows, arm), scores(rows, control)
        if candidate is None or baseline is None:
            raise ValueError(f"Paired result lacks complete seed trios for {arm} and {control}")
        changes = tuple(Fraction(100 * (a - b), 3 * n) for a, b, n in zip(candidate, baseline, SIZES))
        return Effect(sum(changes) / len(SUBSETS), interval(row[3]), changes, interval(row[4]))
    return None


def passes(effect, targets):
    if effect.overall >= 3 and effect.item_ci[0] > 0:
        return "overall"
    eligible = [i for i in targets if effect.subsets[i] >= 8]
    if effect.overall >= 0 and eligible:
        return max(eligible, key=effect.subsets.__getitem__)
    return None


def verdict(first, second):
    confirmed = second > 0 and second >= first / 2
    mean = (first + second) / 2
    # 95% t interval for two independent pretraining-seed effects (one df).
    margin = 12.706204736 * abs(float(first - second)) / 2
    return ("Confirmed" if confirmed else "Unconfirmed"), float(mean), (float(mean) - margin, float(mean) + margin)


def fmt(value):
    return f"{float(value):+.2f}"


def citation_jobs(study, document, arm):
    if study.name == "W21":
        tag = {"0/60/40": "math60", "0/80/20": "math80", "0/40/60": "code60"}[arm]
        lines = [line for line in document.splitlines() if line.startswith((f"| {chr(96)}{tag}{chr(96)} |", f"| {chr(96)}control{chr(96)} |"))]
    elif study.mode == "opt":
        lines = [line for line in document.splitlines() if line.startswith(f"| {arm} |")]
    elif study.mode == "stacked":
        section = document.partition("### Part 2")[2]
        lines = [line for line in section.splitlines() if line.startswith(("| Control |", "| Stacked |"))]
    else:
        lines = [line for line in document.splitlines() if any(key in line for key in study.receipt_lines)]
    return tuple(dict.fromkeys(JOB.findall("\n".join(lines))))


def screen_report(study, document):
    if study.mode == "opt":
        root = REMOTE_ROOT.search(document).group()
        return report_command(root, 'select_arms.py" "$root" report')
    roots = COLLECT.findall(document)
    if study.mode == "stacked":
        root = next(root for root in roots if "w25b-stacked" in root)
        return report_command(root, 'stacked.py" collect "$root" "$w28b" "$part1" "$parent"')
    if study.mode == "rl":
        root = next(root for root in roots if re.search(r"-w25b-[a-f0-9]+$", root))
        return report_command(root, 'report.py" "$root" "$parent"')
    return report_command(roots[0], 'report.py" "$root"')


def sft_effect(rows, candidate):
    for row in rows:
        if candidate == "horizon" and len(row) == 11 and row[:2] == ["horizon", "75"] and row[9].startswith("["):
            return Effect(Fraction(decimal(row[8])), interval(row[9]), seed_ci=interval(row[10]))
        if candidate == "rl5m" and len(row) == 6 and row[0] == "Terminal RL vs same-array tail 75":
            return Effect(Fraction(decimal(row[3])), interval(row[4]), seed_ci=interval(row[5]))
        if candidate == "stacked" and len(row) == 6 and row[0] == "Terminal RL vs same-array terminal RL":
            return Effect(Fraction(decimal(row[3])), interval(row[4]), seed_ci=interval(row[5]))
        if (candidate in {"stacked-parent", "stacked-tail25"} and len(row) == 6
                and row[0] == f"Stacked vs control {candidate.removeprefix('stacked-')}"):
            return Effect(Fraction(decimal(row[3])), interval(row[4]), seed_ci=interval(row[5]))
    return None


def sft_repeat_text(first, candidate, report, error):
    repeat = sft_effect(list(cells(report)), candidate)
    if repeat is None:
        if error:
            return "Report unavailable"
        if candidate != "horizon" and "SCOUTING ONLY, not submittable" in report:
            return "Ineligible terminal checkpoint"
        return "Pending"
    label, pooled, _ = verdict(first, repeat.overall)
    return (f"{label} {fmt(repeat.overall)} pp "
            f"(item [{', '.join(map(fmt, repeat.item_ci))}], "
            f"SFT seed [{', '.join(map(fmt, repeat.seed_ci))}]); two-trio mean {fmt(pooled)} pp")


def w25b_effect(rows, arm, reference, readout="final"):
    for row in rows:
        if len(row) == 8 and row[:3] == [arm, readout, reference] and row[6].startswith("["):
            return Effect(Fraction(decimal(row[5].removesuffix(" pp"))), interval(row[6]), seed_ci=interval(row[7]))
    return None


def confirmation(entry, first, metric):
    if entry is None:
        return "—", "Awaiting confirmation dispatch"
    jobs = entry["jobs"]
    try:
        report = ssh(report_command(entry["root"], 'report.py" "$root"'))
        effect = pretrain_effect(list(cells(report)), entry["arm"], entry["control"])
    except subprocess.TimeoutExpired:
        return jobs, "Kuma confirmation report timed out"
    except (RuntimeError, ValueError) as exc:
        return jobs, f"Report unavailable ({exc})"
    if effect is None:
        return jobs, "Pending"
    initial = first.overall if metric == "overall" else first.subsets[metric]
    repeat = effect.overall if metric == "overall" else effect.subsets[metric]
    label, mean, bounds = verdict(initial, repeat)
    endpoint = "official" if metric == "overall" else SUBSETS[metric]
    official_intervals = (f"official {fmt(effect.overall)} pp, "
                          f"item [{', '.join(map(fmt, effect.item_ci))}], "
                          f"SFT seed [{', '.join(map(fmt, effect.seed_ci))}]")
    target_effect = f", {endpoint} {fmt(repeat)} pp" if metric != "overall" else ""
    return jobs, (f"{label} ({official_intervals}{target_effect}); two-pair {fmt(mean)} pp "
                  f"[{fmt(bounds[0])}, {fmt(bounds[1])}]")


def emit(*row):
    print("| " + " | ".join(str(cell).replace("|", "/") for cell in row) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--receipts", type=Path, default=HERE / "confirmations.json")
    parser.add_argument("--confirmations-only", action="store_true",
                        help="Collect the registered W21 and stacked SFT confirmations without the other screens")
    args = parser.parse_args()
    receipts = json.loads(args.receipts.read_text(encoding="utf-8"))
    sft_root = receipts["sft_root"]
    sft_only = receipts.get("sft_only", False)
    studies = [study for study in STUDIES if not (sft_only and study.mode == "rl")]
    if args.confirmations_only:
        studies = [study for study in studies if study.name in {"W21", "W25b stacked"}]
    documents, errors, commands = {}, [], {}
    for study in studies:
        document = (RUNS / study.directory / "RESULTS.md").read_text(encoding="utf-8")
        documents[study.name] = document
        try:
            commands[study.name] = screen_report(study, document)
        except (IndexError, StopIteration, ValueError, AttributeError):
            errors.append((study.name, "Missing report command in study receipts"))
    w25_recovery = receipts.get("sft_recovery_job")
    if not args.confirmations_only:
        commands["W34 SFT"] = report_command(sft_root, 'report.py" markdown "$root"',
                                            "recovery" if w25_recovery else "runner")
    stacked = receipts.get("stacked_rl")
    saved = receipts.get("stacked_sft")
    if sft_only and saved:
        commands["W34 stacked SFT"] = report_command(saved["root"], '../sft-only/report-saved.py" "$root"', "recovery")
    elif stacked:
        commands["W34 stacked RL"] = report_command(stacked["root"], 'report.py" markdown "$root"',
                                                   "recovery" if stacked.get("recovery_job") else "runner")
    commands["Scheduler"] = "squeue -r -u bche -h -o '%F|%T'"
    try:
        reports = report_batch(commands)
    except (RuntimeError, subprocess.TimeoutExpired) as exc:
        reports = {name: ("", str(exc)) for name in commands}
    sft_report, sft_error = reports.get("W34 SFT", ("", None))
    stack_report, stack_error = reports.get("W34 stacked RL", ("", None))
    saved_report, saved_error = reports.get("W34 stacked SFT", ("", None))
    states = {}
    for line in reports.get("Scheduler", ("", None))[0].splitlines():
        if "|" in line:
            job, state = line.split("|", 1)
            states.setdefault(job, set()).add(state)

    def show_jobs(ids):
        return ", ".join(f"{job} ({'/'.join(sorted(states[job]))})" if job in states else job for job in ids) or "—"

    print("# W34 reliability gate")
    print()
    emit("Candidate", "Screen jobs (live state where queued)", "Screen Δ (pp), paired item 95% CI",
         "Gate", "Confirmation jobs", "Confirmation result")
    emit(*("---" for _ in range(6)))
    for study in studies:
        document = documents[study.name]
        report, error = reports.get(study.name, ("", "Missing SSH response"))
        if error:
            errors.append((study.name, error))
        rows = list(cells(report))
        if sft_only and study.mode == "stacked":
            prior = w25b_effect(rows, "stacked", "W28b control, same readout", "start")
            jobs = show_jobs(citation_jobs(study, document, "stacked"))
            evaluation_job = show_jobs((saved["job"],)) if saved else "—"
            if prior is not None and prior.overall > 0:
                effect = f"{fmt(prior.overall)} [{', '.join(map(fmt, prior.item_ci))}]"
                result = sft_repeat_text(prior.overall, "stacked-tail25", saved_report, saved_error)
                emit("W28b stacked SFT, tail 25", jobs, effect, "Matched tail-25 follow-up", evaluation_job, result)
            else:
                effect = fmt(prior.overall) if prior else "—"
                gate = "Screen report unavailable" if error else "No positive matched prior"
                emit("W28b stacked SFT, tail 25", jobs, effect, gate, evaluation_job, "—")
            parent = sft_effect(list(cells(saved_report)), "stacked-parent")
            result = "Report unavailable" if saved_error else "Pending"
            if parent is not None:
                result = (f"{fmt(parent.overall)} pp (item [{', '.join(map(fmt, parent.item_ci))}], "
                          f"SFT seed [{', '.join(map(fmt, parent.seed_ci))}])")
            emit("W28b stacked SFT, parent", "—", "—", "Paired diagnostic", evaluation_job, result)
            emit("W28b stacked SFT, tail 75", "5238352", "+3.54 [+1.17, +5.82]",
                 "SFT follow-up", "—", "Unconfirmed (fresh tail 75 unmeasured)")
            continue
        for listed_arm, targets in study.arms.items():
            arm = listed_arm
            if study.name == "W23":
                selected = re.search(r"BPB selected .([a-z0-9_-]+).", report)
                pairs = [row[0].split(" − ")[0] for row in rows if row[0].endswith(" − raw")]
                arm = pairs[0] if pairs else selected[1] if selected else listed_arm
            name = f"{study.name} + 5M code RL" if study.mode == "stacked" else f"{study.name} {arm}"
            jobs = show_jobs(citation_jobs(study, document, listed_arm))
            if study.mode == "opt":
                emit(name, jobs, "—", "Ineligible: historical comparator", "—", "—")
                continue
            try:
                if study.mode in {"rl", "stacked"}:
                    reference = ("Contemporaneous 5M (matched fraction)" if study.mode == "rl"
                                 else "W28b control, same readout")
                    effect = w25b_effect(rows, arm, reference)
                else:
                    effect = pretrain_effect(rows, arm, study.control)
            except ValueError as exc:
                errors.append((name, str(exc)))
                emit(name, jobs, "—", "Report unavailable", "—", "—")
                continue
            if effect is None:
                emit(name, jobs, "—", "Report unavailable" if error else "Pending", "—", "—")
                continue
            entry = receipts["pretraining"].get(f"{study.name}/{arm}")
            override = entry and entry.get("screen_override")
            metric = "overall" if override else passes(effect, targets)
            effect_text = f"{fmt(effect.overall)} [{', '.join(map(fmt, effect.item_ci))}]"
            if targets:
                effect_text += "; " + ", ".join(f"{SUBSETS[i]} {fmt(effect.subsets[i])}" for i in targets)
            if metric is None:
                emit(name, jobs, effect_text, "Fail", "—", "—")
                continue
            label = "coordinator override" if override else "overall" if metric == "overall" else SUBSETS[metric]
            if study.mode == "stacked" and stacked:
                result = sft_repeat_text(effect.overall, arm, stack_report, stack_error)
                confirmation_jobs = tuple(job for job in (stacked["job"], stacked.get("recovery_job")) if job)
                emit(name, jobs, effect_text, "Pass (overall)", show_jobs(confirmation_jobs), result)
                continue
            if study.mode in {"rl", "stacked"}:
                emit(name, jobs, effect_text, "Pass (overall)", "—", "Awaiting SFT confirmation dispatch")
                continue
            job, result = confirmation(entry, effect, metric)
            emit(name, jobs, effect_text, f"Pass ({label})", job, result)

    for arm, name, screen_job, screen, item_ci in (
        ("horizon", "W28 Horizon", receipts["w28_job"], "2.79", ("+0.66", "+4.89")),
        ("rl5m", "W25 terminal 5M code RL", receipts["w25_job"], "1.20", ("-0.75", "+3.13")),
    ):
        if args.confirmations_only:
            break
        if sft_only and arm == "rl5m":
            continue
        result = sft_repeat_text(Fraction(screen), arm, sft_report, sft_error)
        jobs = (receipts["sft_job"],)
        if arm == "rl5m" and w25_recovery:
            jobs += (w25_recovery,)
        emit(name, show_jobs((screen_job,)), f"+{screen} [{', '.join(item_ci)}]", "SFT follow-up",
             show_jobs(jobs), result)

    for name, error in (errors + [("W34 SFT", sft_error), ("W34 stacked RL", stack_error),
                                  ("W34 stacked SFT", saved_error),
                                  ("Scheduler", reports.get("Scheduler", ("", None))[1])]):
        if not error:
            continue
        print(f"\n- {name} report error: {error}")


if __name__ == "__main__":
    main()
