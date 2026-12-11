"""Monitor the three W41b extension tasks from a windowless Windows process."""

import argparse
import logging
import os
import re
import subprocess
import time

ROOT = "/scratch/bche/cs433-weight-averaging-0d48585-w41b-extension"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
FAILED = {
    "BOOT_FAIL", "CANCELLED", "DEADLINE", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY",
    "PREEMPTED", "REVOKED", "TIMEOUT",
}
EXPECTED = {"split2-r04", "split2-r05", "split2-r06"}
CHECK = f"cd '{ROOT}' || exit 1\n" + r"""set -euo pipefail
shopt -s nullglob
receipts=(*.job-id)
(( ${#receipts[@]} > 0 ))
ids=$(paste -sd, "${receipts[@]}" | paste -sd,)
printf 'jobs|%s\n' "$ids"
sacct -X -n -P -j "$ids" -o JobID%32,State%30,ExitCode
for receipt in results/*.done; do
    tag=${receipt##*/}
    printf 'done|%s\n' "${tag%.done}"
done
"""


def inspect():
    for attempt in range(3):
        result = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "kuma", CHECK],
            stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8",
            creationflags=NO_WINDOW, timeout=50,
        )
        if result.returncode == 0:
            break
        if attempt == 2 or "Connection closed by UNKNOWN" not in result.stderr:
            raise RuntimeError(result.stderr.strip() or f"SSH exited {result.returncode}")
        time.sleep(3)
    lines = result.stdout.splitlines()
    jobs = next(line.split("|")[1] for line in lines if line.startswith("jobs|"))
    if not re.fullmatch(r"\d+(?:,\d+)*", jobs):
        raise RuntimeError(f"Invalid Slurm job IDs: {jobs!r}")
    ids = set(jobs.split(","))
    done = {line.split("|")[1] for line in lines if line.startswith("done|")}
    failures = set()
    for line in lines:
        fields = line.split("|")
        if len(fields) < 3 or fields[0].split("_")[0] not in ids:
            continue
        job_id, state, exit_code = fields[:3]
        if state.split()[0].rstrip("+") in FAILED:
            failures.add(f"{job_id} {state} ({exit_code})")
    return jobs, done, failures


def wake(cli, session, message):
    result = subprocess.run(
        [cli, "agent", "send", session, message, "--json"],
        stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8",
        creationflags=NO_WINDOW, timeout=30,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    logging.info("Orca accepted wake: %s", message)


def watch(cli, session):
    errors = 0
    alerted = set()
    while True:
        try:
            jobs, done, failures = inspect()
        except (subprocess.SubprocessError, OSError, RuntimeError) as error:
            errors += 1
            logging.warning("Kuma check failed (%d consecutive): %s", errors, error)
            if errors == 3:
                wake(cli, session, f"W41b extension watcher lost Kuma access after three checks. Root {ROOT}.")
        else:
            errors = 0
            logging.info("%d/%d score receipts for Slurm %s", len(done & EXPECTED), len(EXPECTED), jobs)
            if failures - alerted:
                wake(cli, session, "W41b extension Slurm failure. " + ", ".join(sorted(failures - alerted)))
                alerted.update(failures)
            if EXPECTED <= done:
                wake(cli, session, f"All three W41b extension evaluations and publication receipts are complete. Root {ROOT}.")
                return
        time.sleep(120)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    parser.add_argument("--log", required=True)
    parser.add_argument("--orca", default=os.environ.get("ORCA_CLI_COMMAND", "orca"))
    args = parser.parse_args()
    logging.basicConfig(filename=args.log, level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        watch(args.orca, args.session)
    except Exception:
        logging.exception("Watcher stopped")
        raise
