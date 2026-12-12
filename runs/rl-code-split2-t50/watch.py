"""Detached windowless watcher for W56 (40M code-only RL on split2-t50)."""

import argparse
import json
import os
import subprocess
import time

ROOT = "/scratch/bche/cs433-rl-code-split2-t50-w56"
CHECK = rf"""
set -e
cd {ROOT}
for receipt in *.job-id; do
    if [[ -f "$receipt" ]]; then
        printf 'job|%s|%s\n' "$receipt" "$(cat "$receipt")"
    fi
done
jobs=$(paste -sd, *.job-id 2>/dev/null | paste -sd,)
if [[ -n "$jobs" ]]; then
    sacct -X -n -P -j "$jobs" -o JobID%40,State%40,ExitCode | sed '/^$/d; s/^/state|/'
    squeue -h -j "$jobs" -o '%i|%T|%r' 2>/dev/null | sed '/^$/d; s/^/queue|/' || true
fi
for done_path in results/*.done; do
    if [[ -f "$done_path" ]]; then
        tag=${{done_path##*/}}
        printf 'done|%s\n' "${{tag%.done}}"
    fi
done
"""

FAILED = {
    "BOOT_FAIL", "CANCELLED", "DEADLINE", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY",
    "PREEMPTED", "REVOKED", "TIMEOUT",
}
EXPECTED_DONE = {f"{arm}-r0{rep}" for arm in ("no-rl-control", "code-rl") for rep in (1, 2, 3)}


def inspect():
    result = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "kuma", CHECK],
        check=True, capture_output=True, encoding="utf-8", timeout=50,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    jobs, states, queue, done = {}, {}, {}, set()
    for line in result.stdout.splitlines():
        fields = line.split("|")
        if fields[0] == "job":
            jobs[fields[1]] = fields[2]
        elif fields[0] == "state":
            states[fields[1]] = (fields[2].split()[0], fields[3])
        elif fields[0] == "queue":
            queue[fields[1]] = (fields[2], fields[3])
        elif fields[0] == "done":
            done.add(fields[1])
    return jobs, states, queue, done


def wake(session, message):
    cli = os.environ.get("ORCA_CLI_COMMAND") or "orca"
    result = subprocess.run(
        [cli, "agent", "send", session, message, "--json"],
        check=True, capture_output=True, encoding="utf-8", timeout=30,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    print(json.dumps(json.loads(result.stdout), ensure_ascii=True), flush=True)


def watch(session, interval):
    sent = set()
    errors = 0
    while True:
        try:
            jobs, states, queue, done = inspect()
        except (subprocess.SubprocessError, OSError) as error:
            errors += 1
            print(f"Kuma watch check failed ({errors} consecutive): {error}", flush=True)
            if errors == 3:
                wake(session, f"W56 watcher could not reach Kuma three times ({error}). Check SSH and {ROOT}.")
        else:
            errors = 0
            print(f"{len(done)}/6 done receipts, {len(states)} Slurm states. Jobs: {jobs}", flush=True)
            failures = {f"{job} {state} ({code})" for job, (state, code) in states.items() if state in FAILED}
            dep_fail = {
                f"{job} {st} ({reason})" for job, (st, reason) in queue.items()
                if "DependencyNeverSatisfied" in reason
            }
            all_failures = failures | dep_fail
            events = []
            if all_failures - sent:
                events.append("Slurm failure: " + ", ".join(sorted(all_failures - sent)) + ".")
            ctrl_done = {f"no-rl-control-r0{r}" for r in (1, 2, 3)}
            if ctrl_done <= done and "ctrl" not in sent:
                events.append("All 3 control soups complete and evaluated.")
                sent.add("ctrl")
            complete = EXPECTED_DONE <= done
            if complete:
                events.append("All 6 W56 evaluations (3 control + 3 code-rl) complete.")
            if events:
                wake(session, "W56 watcher update. " + " ".join(events) + f" Scratch root {ROOT}.")
                sent.update(all_failures)
            if complete:
                return
        time.sleep(interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--session")
    parser.add_argument("--interval", type=int, default=120)
    args = parser.parse_args()
    if args.session:
        watch(args.session, args.interval)
    else:
        print(inspect())
