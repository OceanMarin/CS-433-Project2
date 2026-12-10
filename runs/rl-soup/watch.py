"""Wake the current Orca worker when W53 needs attention (failure, gate, completion)."""

import argparse
import json
import os
import subprocess
import time


ROOT = "/scratch/bche/cs433-rl-soup-0d48585-w53"
CHECK = r"""
set -e
cd /scratch/bche/cs433-rl-soup-0d48585-w53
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

ARMS = ("soup-then-rl-math", "soup-then-rl-code", "soup-then-rl-mix", "rl-then-soup")
FAILED = {
    "BOOT_FAIL", "CANCELLED", "DEADLINE", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY",
    "PREEMPTED", "REVOKED", "TIMEOUT",
}


def inspect():
    result = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "kuma", CHECK],
        check=True, capture_output=True, encoding="utf-8", timeout=50,
    )
    jobs, states, queue, done = {}, {}, {}, set()
    eligible = None
    for line in result.stdout.splitlines():
        fields = line.split("|")
        if fields[0] == "job":
            jobs[fields[1]] = fields[2]
        elif fields[0] == "state":
            states[fields[1]] = (fields[2].split()[0], fields[3])
        elif fields[0] == "queue":
            queue[fields[1]] = (fields[2], fields[3])
        elif fields[0] == "eligible":
            eligible = set(fields[1].split())
        elif fields[0] == "done":
            done.add(fields[1])
    return jobs, states, queue, eligible, done


def wake(session, message):
    cli = os.environ.get("ORCA_CLI_COMMAND") or "orca"
    result = subprocess.run(
        [cli, "agent", "send", session, message, "--json"],
        check=True, capture_output=True, encoding="utf-8", timeout=30,
    )
    print(json.dumps(json.loads(result.stdout), ensure_ascii=True), flush=True)


def watch(session, interval):
    screened = {f"{arm}-r{rep:02}" for arm in ("no-rl-control", *ARMS) for rep in (1, 2)}
    sent = set()
    errors = 0
    while True:
        try:
            jobs, states, queue, eligible, done = inspect()
        except (subprocess.SubprocessError, OSError) as error:
            errors += 1
            print(f"Kuma watch check failed ({errors} consecutive): {error}", flush=True)
            if errors == 3:
                wake(session, f"W53 watcher could not read Kuma three times ({error}). Check SSH and {ROOT}.")
        else:
            errors = 0
            print(f"{len(done)} score receipts, {len(states)} Slurm states. Jobs: {jobs}", flush=True)
            failures = {f"{job} {state} ({code})" for job, (state, code) in states.items() if state in FAILED}
            dep_fail = {f"{job} {st} ({reason})" for job, (st, reason) in queue.items()
                        if "DependencyNeverSatisfied" in reason}
            all_failures = failures | dep_fail
            events = []
            if all_failures - sent:
                events.append("Slurm failure: " + ", ".join(sorted(all_failures - sent)) + ".")
            gate_job = jobs.get("gate.job-id")
            gate_complete = gate_job is not None and states.get(gate_job) == ("COMPLETED", "0:0")
            gate_event = f"gate {gate_job}"
            if gate_complete and gate_event not in sent:
                labels = ", ".join(sorted(eligible or set())) or "none"
                events.append(f"Gate {gate_job} completed. Eligible third replicates: {labels}.")
            expected = set(screened)
            if eligible:
                expected.add("no-rl-control-r03")
                expected.update(eligible)
            complete = gate_complete and eligible is not None and expected <= done
            if complete:
                events.append("All required W53 evaluations and publication receipts are complete.")
            if events:
                wake(session, "W53 watcher update. " + " ".join(events) + f" Scratch root {ROOT}.")
                sent.update(all_failures)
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
