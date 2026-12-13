"""Wake the current Orca worker when W65 completes or hits a Slurm failure."""

import argparse
import datetime
import json
import os
import shutil
import subprocess
import time


ROOT = "/scratch/bche/cs433-rl-soup-520-w65"
CHECK = r"""
set -e
cd /scratch/bche/cs433-rl-soup-520-w65
for receipt in *.job-id; do
    if [[ -f "$receipt" ]]; then
        printf 'job|%s|%s\n' "$receipt" "$(cat "$receipt")"
    fi
done
jobs=$(paste -sd, *.job-id 2>/dev/null || true)
if [[ -n "$jobs" ]]; then
    sacct -X -n -P -j "$jobs" -o JobID%40,State%40,ExitCode | sed '/^$/d; s/^/state|/'
    squeue -h -j "$jobs" -o '%i|%T|%r' 2>/dev/null | sed '/^$/d; s/^/queue|/' || true
fi
for done_path in results/*.done; do
    if [[ -f "$done_path" ]]; then
        tag=${done_path##*/}
        printf 'done|%s\n' "${tag%.done}"
    fi
done
"""

EXPECTED = {
    "no-rl-control-r01", "no-rl-control-r02", "no-rl-control-r04",
    "rl-soup-520-r01", "rl-soup-520-r02", "rl-soup-520-r04",
}
FAILED = {
    "BOOT_FAIL", "CANCELLED", "DEADLINE", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY",
    "PREEMPTED", "REVOKED", "TIMEOUT",
}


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
    cli = (
        os.environ.get("ORCA_CLI_COMMAND")
        or shutil.which("orca")
        or r"C:\Users\wille\AppData\Local\Programs\orca\resources\bin\orca.EXE"
    )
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
                wake(session, f"W65 watcher could not read Kuma three times ({error}). Check SSH and {ROOT}.")
        else:
            errors = 0
            now = datetime.datetime.now().isoformat(timespec="seconds")
            print(f"[{now}] {len(done)}/6 receipts, {len(states)} Slurm states. Jobs: {jobs}", flush=True)
            failures = {f"{job} {state} ({code})" for job, (state, code) in states.items() if state in FAILED}
            dep_fail = {f"{job} {st} ({reason})" for job, (st, reason) in queue.items() if "DependencyNeverSatisfied" in reason}
            all_failures = failures | dep_fail
            events = []
            if all_failures - sent:
                events.append("Slurm failure: " + ", ".join(sorted(all_failures - sent)) + ".")
            complete = EXPECTED <= done
            if complete:
                events.append("All 6 W65 control and RL evaluations/archives are complete.")
            if events:
                try:
                    wake(session, "W65 watcher update. " + " ".join(events) + f" Scratch root {ROOT}.")
                    sent.update(all_failures)
                except Exception as exc:
                    print(f"[{now}] wake failed: {exc}", flush=True)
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
