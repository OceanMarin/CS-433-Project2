"""Local background watcher for W56 Kuma Slurm jobs.

Polls Kuma via SSH and exits immediately (waking the agent) when:
- Any watched Slurm task fails or is cancelled/timed out.
- In 'screen' phase: the dependent gate job finishes (COMPLETED 0:0).
- In 'final' phase: all W56 extend tasks and W50 late soup tasks (5263944) finish.
"""

import argparse
from datetime import datetime
import json
import random
import subprocess
import sys
import time


SCRATCH = "/scratch/bche/cs433-soup-hetero-9796ab9-w56"
W50_SCRATCH = "/scratch/bche/cs433-s123-push-d88fbf3-w50"
FAILED_STATES = {
    "BOOT_FAIL", "CANCELLED", "DEADLINE", "FAILED", "NODE_FAIL",
    "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT",
}

REMOTE_CHECK = f"""
set -e
cd {SCRATCH}
for f in screen.job-id gate.job-id extend.job-id; do
    if [[ -s $f ]]; then
        printf 'job|%s|%s\\n' "$f" "$(cat "$f")"
    fi
done
if [[ -s {W50_SCRATCH}/soup-late.job-id ]]; then
    printf 'job|w50-late.job-id|%s\\n' "$(cat {W50_SCRATCH}/soup-late.job-id)"
fi
jobs=$(
    for f in screen.job-id gate.job-id extend.job-id; do
        if [[ -s $f ]]; then cat "$f"; fi
    done
    if [[ -s {W50_SCRATCH}/soup-late.job-id ]]; then
        cat {W50_SCRATCH}/soup-late.job-id
    fi
)
jobs=$(echo "$jobs" | paste -sd,)
if [[ -n $jobs ]]; then
    sacct --array -X -n -P -j "$jobs" -o JobID,State,ExitCode,Elapsed | sed '/^$/d; s/^/state|/'
fi
if [[ -f gate.json ]]; then
    printf 'gate|%s\\n' "$(tr -d '\\n' < gate.json)"
fi
"""


def inspect():
    res = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "kuma", REMOTE_CHECK],
        check=True, capture_output=True, text=True, timeout=60,
    )
    jobs = {}
    states = {}
    gate = None
    for line in res.stdout.splitlines():
        parts = line.split("|")
        if parts[0] == "job":
            jobs[parts[1]] = parts[2].strip()
        elif parts[0] == "state":
            job_id, state, code, elapsed = parts[1], parts[2].split()[0], parts[3], parts[4]
            states[job_id] = (state, code, elapsed)
        elif parts[0] == "gate":
            gate = json.loads(line.split("|", 1)[1])
    return jobs, states, gate


def tasks_for_job(states, job_id):
    if not job_id:
        return {}
    return {jid: info for jid, info in states.items() if jid == job_id or jid.startswith(f"{job_id}_")}


def all_completed(task_map):
    return bool(task_map) and all(state == "COMPLETED" and code == "0:0" for state, code, _ in task_map.values())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--phase", choices=("screen", "final"), required=True)
    parser.add_argument("--interval", type=int, default=180)
    args = parser.parse_args()

    old = {}
    ssh_errors = 0
    while True:
        try:
            jobs, states, gate = inspect()
            ssh_errors = 0
        except (subprocess.SubprocessError, OSError) as exc:
            ssh_errors += 1
            stamp = datetime.now().astimezone().isoformat(timespec="seconds")
            print(f"{stamp} SSH error ({ssh_errors}/20): {exc}", flush=True)
            if ssh_errors >= 20:
                print(f"EVENT: SSH_ERROR {exc}", flush=True)
                sys.exit(2)
            time.sleep(30 + random.randint(5, 25))
            continue

        stamp = datetime.now().astimezone().isoformat(timespec="seconds")
        for jid, (state, code, elapsed) in sorted(states.items()):
            if old.get(jid) != state:
                print(f"{stamp} {jid} {state} {code} {elapsed}", flush=True)
                old[jid] = state

        # Check failures on W56 jobs (and W50 late if watching it in final phase)
        watch_ids = {jobs.get(k) for k in ("screen.job-id", "gate.job-id", "extend.job-id") if jobs.get(k)}
        if args.phase == "final" and jobs.get("w50-late.job-id"):
            watch_ids.add(jobs["w50-late.job-id"])

        for jid, (state, code, elapsed) in sorted(states.items()):
            base_id = jid.split("_")[0]
            if base_id in watch_ids and (state in FAILED_STATES or (state == "COMPLETED" and code != "0:0")):
                print(f"EVENT: FAILURE {jid} {state} {code} {elapsed}", flush=True)
                sys.exit(1)

        if args.phase == "screen":
            gate_id = jobs.get("gate.job-id")
            gate_tasks = tasks_for_job(states, gate_id)
            if all_completed(gate_tasks) and gate is not None:
                passed = [arm for arm, info in gate.get("arms", {}).items() if info.get("passed")]
                print(f"EVENT: GATE_DONE gate={gate_id} passed={passed}", flush=True)
                sys.exit(0)
        else:
            ext_id = jobs.get("extend.job-id")
            w50_id = jobs.get("w50-late.job-id")
            ext_done = (not ext_id) or all_completed(tasks_for_job(states, ext_id))
            w50_done = (not w50_id) or all_completed(tasks_for_job(states, w50_id))
            if ext_done and w50_done:
                print(f"EVENT: ALL_DONE extend={ext_id} w50_late={w50_id}", flush=True)
                sys.exit(0)

        time.sleep(args.interval + random.randint(0, 30))


if __name__ == "__main__":
    main()
