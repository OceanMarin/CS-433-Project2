"""Local background watcher for W60 (runs/mbpp-analysis/) Kuma job."""

import argparse
from datetime import datetime
import random
import subprocess
import sys
import time


SCRATCH = "/scratch/bche/cs433-mbpp-analysis-9796ab9"
FAILED_STATES = {
    "BOOT_FAIL", "CANCELLED", "DEADLINE", "FAILED", "NODE_FAIL",
    "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT",
}

REMOTE_CHECK = f"""
set -e
cd {SCRATCH}
if [[ -s job-id ]]; then
    jid=$(cat job-id)
    printf 'job|%s\\n' "$jid"
    sacct -X -n -P -j "$jid" -o JobID,State,ExitCode,Elapsed | sed '/^$/d; s/^/state|/'
fi
"""


def inspect():
    res = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "kuma", REMOTE_CHECK],
        check=True, capture_output=True, text=True, timeout=60,
    )
    job_id = None
    states = {}
    for line in res.stdout.splitlines():
        parts = line.split("|")
        if parts[0] == "job":
            job_id = parts[1].strip()
        elif parts[0] == "state":
            states[parts[1]] = (parts[2].split()[0], parts[3], parts[4])
    return job_id, states


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--interval", type=int, default=90)
    args = parser.parse_args()

    old = {}
    ssh_errors = 0
    while True:
        try:
            job_id, states = inspect()
            ssh_errors = 0
        except (subprocess.SubprocessError, OSError) as exc:
            ssh_errors += 1
            stamp = datetime.now().astimezone().isoformat(timespec="seconds")
            print(f"{stamp} SSH error ({ssh_errors}/20): {exc}", flush=True)
            if ssh_errors >= 20:
                print(f"EVENT: SSH_ERROR {exc}", flush=True)
                sys.exit(2)
            time.sleep(20 + random.randint(5, 15))
            continue

        stamp = datetime.now().astimezone().isoformat(timespec="seconds")
        for jid, (state, code, elapsed) in sorted(states.items()):
            if old.get(jid) != state:
                print(f"{stamp} {jid} {state} {code} {elapsed}", flush=True)
                old[jid] = state
            if state in FAILED_STATES or (state == "COMPLETED" and code != "0:0"):
                print(f"EVENT: FAILURE {jid} {state} {code} {elapsed}", flush=True)
                sys.exit(1)

        if job_id and job_id in states and states[job_id][:2] == ("COMPLETED", "0:0"):
            print(f"EVENT: COMPLETED {job_id}", flush=True)
            sys.exit(0)

        time.sleep(args.interval + random.randint(0, 20))


if __name__ == "__main__":
    main()
