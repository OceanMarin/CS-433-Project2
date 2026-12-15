"""Detached windowless watcher and auto-refiller for W69 SFT seed-pair search."""

import argparse
import json
import logging
import os
from pathlib import Path
import subprocess
import time

ROOT = "/scratch/bche/cs433-seed-search-cdac593-w69"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
FAILED_STATES = {
    "BOOT_FAIL", "CANCELLED", "DEADLINE", "FAILED", "NODE_FAIL",
    "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT",
}

REMOTE_SCRIPT = f"ROOT='{ROOT}'\n" + r"""set -euo pipefail
refill_rc=0
refill_out=$(bash "$ROOT/run.sh" refill 2>&1) || refill_rc=$?
printf 'refill_rc|%d\n' "$refill_rc"
while IFS= read -r line; do
    [[ -n "$line" ]] && printf 'refill_out|%s\n' "$line"
done <<< "$refill_out"

if [[ -f "$ROOT/cutoff" ]]; then
    printf 'cutoff|1\n'
else
    printf 'cutoff|0\n'
fi

w68=$(sacct -X -nP -j 5325938 -o State 2>/dev/null | head -n 1 || true)
printf 'w68|%s\n' "${w68:-UNKNOWN}"

shopt -s nullglob
receipts=("$ROOT/jobs/"*.job-id)
printf 'job_count|%d\n' "${#receipts[@]}"

if (( ${#receipts[@]} > 0 )); then
    for f in "${receipts[@]}"; do
        slot=$(basename "$f" .job-id)
        jid=$(tr -d '[:space:]' < "$f")
        printf 'slot_job|%s|%s\n' "$slot" "$jid"
    done
    ids=$(paste -sd, "${receipts[@]}" | paste -sd,)
    squeue --noheader -u "$USER" --format="%i|%T|%R" | while IFS= read -r line; do
        [[ -n "$line" ]] && printf 'squeue|%s\n' "$line"
    done
    sacct -X -nP -j "$ids" -o JobIDRaw,State%30,ExitCode | while IFS= read -r line; do
        [[ -n "$line" ]] && printf 'sacct|%s\n' "$line"
    done
fi

for d in "$ROOT/runs/"*/done; do
    slot=$(basename "$(dirname "$d")")
    qual=0
    [[ -f "$(dirname "$d")/qualified" ]] && qual=1
    printf 'done|%s|%d\n' "$slot" "$qual"
done
"""


def ssh_run(script, timeout=75):
    last_err = ""
    for attempt in range(3):
        result = subprocess.run(
            ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "kuma", script],
            stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8",
            creationflags=NO_WINDOW, timeout=timeout,
        )
        if result.returncode == 0:
            return result.stdout
        last_err = result.stderr.strip() or f"SSH exited {result.returncode}"
        if attempt < 2:
            time.sleep(5)
    raise RuntimeError(last_err)


def wake(cli, session, message):
    result = subprocess.run(
        [cli, "agent", "send", session, message, "--json"],
        stdin=subprocess.DEVNULL, capture_output=True, encoding="utf-8",
        creationflags=NO_WINDOW, timeout=30,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    logging.info("Orca wake sent: %s", message)


def fetch_audit_summary(slot):
    cmd = f"cat '{ROOT}/runs/{slot}/audit.json'"
    data = json.loads(ssh_run(cmd, timeout=40))
    step = str(data["terminal_step"])
    ledger = data["ledgers"][step]
    subs = [f"{x * 100:.2f}%" for x in data["subsets"]]
    return (
        f"pair {slot} seeds {data['seeds'][0]}/{data['seeds'][1]}: "
        f"official={data['score'] * 100:.4f}% "
        f"(Arith={subs[0]}, GSM8K={subs[1]}, PyMath={subs[2]}, MBPP={subs[3]}), "
        f"measured_ledger={ledger['measured_sum']:,} FLOPs (step {step}), "
        f"policy_sha={data['policy_sha']}"
    )


def parse_poll(stdout):
    refill_rc = 0
    refill_lines = []
    cutoff = False
    w68_state = "UNKNOWN"
    slot_to_job = {}
    job_to_slot = {}
    active_jobs = {}
    sacct_states = {}
    done_slots = {}

    for line in stdout.splitlines():
        parts = line.split("|")
        tag = parts[0]
        if tag == "refill_rc":
            refill_rc = int(parts[1])
        elif tag == "refill_out":
            refill_lines.append("|".join(parts[1:]))
        elif tag == "cutoff":
            cutoff = parts[1] == "1"
        elif tag == "w68":
            w68_state = parts[1]
        elif tag == "slot_job" and len(parts) >= 3:
            slot_to_job[parts[1]] = parts[2]
            job_to_slot[parts[2]] = parts[1]
        elif tag == "squeue" and len(parts) >= 4:
            jid = parts[1].strip()
            if jid in job_to_slot:
                active_jobs[jid] = (parts[2].strip(), parts[3].strip())
        elif tag == "sacct" and len(parts) >= 4:
            jid = parts[1].strip()
            if jid in job_to_slot:
                sacct_states[jid] = (parts[2].strip(), parts[3].strip())
        elif tag == "done" and len(parts) >= 3:
            done_slots[parts[1]] = parts[2] == "1"

    return {
        "refill_rc": refill_rc,
        "refill_lines": refill_lines,
        "cutoff": cutoff,
        "w68_state": w68_state,
        "slot_to_job": slot_to_job,
        "job_to_slot": job_to_slot,
        "active_jobs": active_jobs,
        "sacct_states": sacct_states,
        "done_slots": done_slots,
    }


def monitor(cli, session, interval, state_path):
    alerted_done = set()
    alerted_failures = set()
    alerted_refill_err = False
    alerted_idle = False
    idle_since = None
    last_done_count = -1
    consecutive_errors = 0

    while True:
        try:
            raw = ssh_run(REMOTE_SCRIPT, timeout=90)
            info = parse_poll(raw)
        except Exception as err:
            consecutive_errors += 1
            logging.warning("Kuma poll failed (%d consecutive): %s", consecutive_errors, err)
            if consecutive_errors == 5:
                wake(cli, session, f"W69 watcher lost Kuma access for 5 consecutive checks: {err}")
        else:
            consecutive_errors = 0
            slot_to_job = info["slot_to_job"]
            active_jobs = info["active_jobs"]
            sacct_states = info["sacct_states"]
            done_slots = info["done_slots"]

            if info["refill_lines"]:
                logging.info("Refill output (rc=%d): %s", info["refill_rc"], " ; ".join(info["refill_lines"]))

            if info["refill_rc"] != 0:
                logging.error("Refill exited %d: %s", info["refill_rc"], info["refill_lines"])
                if not alerted_refill_err:
                    wake(cli, session, f"W69 refill error (rc={info['refill_rc']}): {'; '.join(info['refill_lines'])}")
                    alerted_refill_err = True
            else:
                alerted_refill_err = False

            logging.info(
                "Status: total=%d active=%d done=%d qualified=%d cutoff=%s active_detail=%s",
                len(slot_to_job), len(active_jobs), len(done_slots),
                sum(done_slots.values()), info["cutoff"], active_jobs,
            )

            # Refresh remote REPORT.md whenever new pairs finish.
            if len(done_slots) != last_done_count:
                try:
                    ssh_run(f"bash '{ROOT}/run.sh' collect > /dev/null", timeout=60)
                except Exception as err:
                    logging.warning("Remote collect failed: %s", err)
                last_done_count = len(done_slots)

            # Write local state snapshot.
            if state_path:
                Path(state_path).write_text(json.dumps({
                    "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                    "total_submitted": len(slot_to_job),
                    "active_jobs": active_jobs,
                    "done_slots": done_slots,
                    "cutoff": info["cutoff"],
                }, indent=2) + "\n", encoding="utf-8")

            # Report EVERY newly completed pair (and flag qualifying pairs immediately).
            new_done = sorted(set(done_slots) - alerted_done)
            if new_done:
                summaries = []
                any_qual = False
                for slot in new_done:
                    is_qual = done_slots[slot]
                    any_qual = any_qual or is_qual
                    try:
                        summary = fetch_audit_summary(slot)
                    except Exception as err:
                        summary = f"pair {slot} (audit fetch error: {err})"
                    tag = "QUALIFIES" if is_qual else "below gate"
                    summaries.append(f"[{tag}] {summary}")
                    alerted_done.add(slot)
                prefix = (
                    "W69 QUALIFYING PAIR FOUND"
                    if any_qual
                    else "W69 PAIR COMPLETED"
                )
                extra = (
                    " Message coordinator immediately via orca orchestration ask (do not repackage until confirmed)."
                    if any_qual
                    else " Update runs/seed-search/RESULTS.md and report each completed pair to the coordinator."
                )
                refill_note = (
                    f" Auto-refill submitted: {'; '.join(info['refill_lines'])}."
                    if info["refill_lines"]
                    else ""
                )
                wake(cli, session, f"{prefix}: {' || '.join(summaries)}.{refill_note}{extra}")

            # Check failed jobs or completed jobs missing done marker.
            new_failures = []
            for slot, jid in sorted(slot_to_job.items()):
                if slot in done_slots or jid in active_jobs:
                    continue
                state_str, exit_code = sacct_states.get(jid, ("UNKNOWN", ""))
                base_state = state_str.split()[0].rstrip("+")
                key = f"{slot}:{jid}:{base_state}"
                if base_state in FAILED_STATES and key not in alerted_failures:
                    new_failures.append(f"pair {slot} job {jid} {state_str} ({exit_code})")
                    alerted_failures.add(key)
                elif base_state == "COMPLETED" and key not in alerted_failures:
                    new_failures.append(f"pair {slot} job {jid} COMPLETED ({exit_code}) without done receipt")
                    alerted_failures.add(key)
            if new_failures:
                wake(cli, session, "W69 Slurm issue detected: " + "; ".join(new_failures))

            # Dead-man's-switch if idle before cutoff for > 30 minutes.
            if not info["cutoff"] and len(active_jobs) == 0:
                if idle_since is None:
                    idle_since = time.time()
                elif not alerted_idle and (time.time() - idle_since) > 1800:
                    wake(
                        cli, session,
                        f"W69 has had 0 active jobs for >30 min before cutoff (total={len(slot_to_job)}). Check queue/refill.",
                    )
                    alerted_idle = True
            else:
                idle_since = None
                alerted_idle = False

            # All done condition: cutoff reached and 0 active W69 jobs.
            if info["cutoff"] and len(active_jobs) == 0:
                try:
                    ssh_run(f"bash '{ROOT}/run.sh' collect > /dev/null", timeout=60)
                except Exception as err:
                    logging.warning("Final remote collect failed: %s", err)
                wake(
                    cli, session,
                    f"W69 seed search finished: cutoff reached and all {len(slot_to_job)} submitted jobs have landed "
                    f"({len(done_slots)} verified, {sum(done_slots.values())} qualified). "
                    f"Collect final results, write runs/seed-search/RESULTS.md, and send worker_done.",
                )
                return

        time.sleep(interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    parser.add_argument("--log", required=True)
    parser.add_argument("--state", default="")
    parser.add_argument("--orca", default=os.environ.get("ORCA_CLI_COMMAND", "orca"))
    parser.add_argument("--interval", type=int, default=180)
    args = parser.parse_args()
    logging.basicConfig(
        filename=args.log,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    logging.info("Starting W69 watcher for session %s (interval=%ds)", args.session, args.interval)
    try:
        monitor(args.orca, args.session, args.interval, args.state)
    except Exception:
        logging.exception("W69 watcher crashed")
        raise
