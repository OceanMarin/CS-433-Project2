"""Wake the current Orca worker when W52 needs attention."""

import argparse
import json
import os
from shlex import quote
import subprocess
import time


ROOT = "/scratch/bche/cs433-weight-averaging-0d48585-w52"
CHECK = r"""
set -e
shopt -s nullglob
job_receipts=(*.job-id)
if (( ${#job_receipts[@]} == 0 )); then exit 0; fi
for receipt in "${job_receipts[@]}"; do printf 'job|%s|%s\n' "$receipt" "$(cat "$receipt")"; done
jobs=$(paste -sd, "${job_receipts[@]}" | paste -sd,)
sacct -X -n -P -j "$jobs" -o JobID%40,State%40,ExitCode |
    sed '/^$/d; s/^/state|/'
if [[ -f gate.json ]]; then
    python3 -c 'import json; d=json.load(open("gate.json")); print("eligible|"+" ".join(k+"-r03" for k,v in d.items() if v["passed"]))'
fi
for done_path in results/*.done; do
    if [[ -f "$done_path" ]]; then
        tag=${done_path##*/}
        printf 'done|%s\n' "${tag%.done}"
    fi
done
"""
ARMS = ("parentsoup", "split2x2", "hetero", "split2-t50")
FAILED = {
    "BOOT_FAIL", "CANCELLED", "DEADLINE", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY",
    "PREEMPTED", "REVOKED", "TIMEOUT",
}


def inspect(root=ROOT):
    command = f"cd -- {quote(root)} || exit\n" + CHECK
    for attempt in range(3):
        result = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "kuma", command],
            stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8", timeout=50,
        )
        if result.returncode == 0:
            break
        if attempt == 2 or "Connection closed by UNKNOWN" not in result.stderr:
            raise RuntimeError(result.stderr.strip() or f"ssh exited {result.returncode}")
        time.sleep(3)
    jobs, states, done = {}, {}, set()
    eligible = None
    for line in result.stdout.splitlines():
        fields = line.split("|")
        if fields[0] == "job":
            jobs[fields[1]] = fields[2]
        elif fields[0] == "state":
            states[fields[1]] = (fields[2].split()[0], fields[3])
        elif fields[0] == "eligible":
            eligible = set(fields[1].split())
        elif fields[0] == "done":
            done.add(fields[1])
    return jobs, states, eligible, done


def wake(session, message):
    # The CLI command can be exported by Orca as an absolute executable path.
    cli = os.environ.get("ORCA_CLI_COMMAND") or "orca"
    result = subprocess.run(
        [cli, "agent", "send", session, message, "--json"],
        check=True, capture_output=True, encoding="utf-8", timeout=30,
    )
    print(json.dumps(json.loads(result.stdout), ensure_ascii=True))


def watch(session, interval):
    screened = {f"{arm}-r{rep:02}" for arm in ARMS for rep in (1, 2)}
    sent = set()
    errors = 0
    while True:
        try:
            jobs, states, eligible, done = inspect()
        except (subprocess.SubprocessError, OSError, RuntimeError) as error:
            errors += 1
            print(f"Kuma watch check failed ({errors} consecutive): {error}")
            if errors == 3:
                wake(session, f"W52 watcher could not read Kuma three times. Check SSH access and {ROOT}.")
        else:
            errors = 0
            print(f"{len(done)} score receipts, {len(states)} Slurm states. Jobs: {jobs}")
            failures = {f"{job} {state} ({code})" for job, (state, code) in states.items() if state in FAILED}
            events = []
            if failures - sent:
                events.append("Slurm failure: " + ", ".join(sorted(failures - sent)) + ".")
            gate_job = jobs.get("gate.job-id")
            gate_complete = states.get(gate_job) == ("COMPLETED", "0:0")
            gate_event = f"gate {gate_job}"
            if gate_complete and gate_event not in sent:
                labels = ", ".join(sorted(eligible or set())) or "none"
                events.append(f"Gate {gate_job} completed. Eligible third replicates: {labels}.")
            complete = gate_complete and eligible is not None and screened.union(eligible) <= done
            if complete:
                events.append("All required evaluations and publication receipts are complete.")
            if events:
                wake(session, "W52 watcher update. " + " ".join(events) + f" Scratch root {ROOT}.")
                sent.update(failures)
                if gate_complete:
                    sent.add(gate_event)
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
