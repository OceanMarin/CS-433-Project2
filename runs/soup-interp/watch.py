"""Detached watcher that waits for soup-interp Slurm array completion on Kuma."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from shlex import quote
import subprocess
import time


ROOT = "/scratch/bche/cs433-soup-interp-gemini"
FAILED = {
    "BOOT_FAIL", "CANCELLED", "DEADLINE", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY",
    "PREEMPTED", "REVOKED", "TIMEOUT",
}


def inspect(root: str = ROOT):
    cmd = f"""
set -e
cd -- {quote(root)}
job=$(cat interp.job-id)
echo "job|$job"
sacct -X -n -P -j "$job" -o JobID%40,State%40,ExitCode | sed '/^$/d; s/^/state|/'
ls -1 results/*.done 2>/dev/null | wc -l | sed 's/^/done_count|/'
"""
    for attempt in range(4):
        res = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "kuma", cmd],
            stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60,
        )
        if res.returncode == 0:
            break
        if attempt == 3:
            raise RuntimeError(res.stderr.strip() or f"ssh exited {res.returncode}")
        time.sleep(5)

    job_id = ""
    states = {}
    done_count = 0
    for line in res.stdout.splitlines():
        parts = line.split("|")
        if parts[0] == "job":
            job_id = parts[1].strip()
        elif parts[0] == "state":
            states[parts[1]] = (parts[2].split()[0], parts[3])
        elif parts[0] == "done_count":
            done_count = int(parts[1].strip())
    return job_id, states, done_count


def wake(session: str, message: str) -> None:
    cli = os.environ.get("ORCA_CLI_COMMAND") or "orca"
    subprocess.run(
        [cli, "agent", "send", session, message, "--json"],
        check=True, capture_output=True, text=True, timeout=30,
    )


def watch(session: str | None, interval: int, expected_done: int, log_path: Path | None) -> None:
    sent_fail = set()
    errors = 0
    while True:
        try:
            job_id, states, done_count = inspect()
        except Exception as exc:
            errors += 1
            msg = f"Kuma check error ({errors}): {exc}"
            if log_path:
                with log_path.open("a", encoding="utf-8") as f:
                    f.write(msg + "\n")
            if errors >= 4 and session:
                wake(session, f"soup-interp watcher failed 4 times: {exc}")
                return
            time.sleep(interval)
            continue

        errors = 0
        line = f"[{time.strftime('%H:%M:%S')}] job={job_id} done={done_count}/{expected_done} tasks={len(states)}"
        if log_path:
            with log_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")

        failures = {f"{jid} {st} ({code})" for jid, (st, code) in states.items() if st in FAILED}
        new_fail = failures - sent_fail
        if new_fail:
            sent_fail.update(new_fail)
            if session:
                wake(session, "soup-interp watcher failure: " + ", ".join(sorted(new_fail)))
            return

        # Check all expected array tasks (0..7) completed and done_count >= expected_done
        completed_tasks = sum(1 for st, _ in states.values() if st == "COMPLETED")
        if done_count >= expected_done and completed_tasks >= 8:
            if log_path:
                with log_path.open("a", encoding="utf-8") as f:
                    f.write("ALL COMPLETE\n")
            if session:
                wake(session, f"soup-interp watcher: all {done_count}/{expected_done} evaluations and 8 Slurm tasks COMPLETED.")
            return

        time.sleep(interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--session", default=None)
    parser.add_argument("--interval", type=int, default=45)
    parser.add_argument("--expected-done", type=int, default=56)
    parser.add_argument("--log", type=Path, default=None)
    args = parser.parse_args()
    watch(args.session, args.interval, args.expected_done, args.log)
