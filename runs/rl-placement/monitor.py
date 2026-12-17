"""Detached windowless watcher for W70 (rl-code-then-soup on Kuma)."""

import argparse
import base64
import json
import logging
import os
from pathlib import Path
import subprocess
import time

ROOT = "/scratch/bche/cs433-rl-placement-c38b-w70"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
FAILED_STATES = {
    "BOOT_FAIL", "CANCELLED", "DEADLINE", "FAILED", "NODE_FAIL",
    "OUT_OF_MEMORY", "PREEMPTED", "REVOKED", "TIMEOUT",
}

REMOTE_SCRIPT = f"ROOT='{ROOT}'\n" + r"""set -euo pipefail
shopt -s nullglob
receipts=("$ROOT/jobs/"*.job-id)
printf 'job_count|%d\n' "${#receipts[@]}"

if (( ${#receipts[@]} > 0 )); then
    for f in "${receipts[@]}"; do
        name=$(basename "$f" .job-id)
        jid=$(tr -d '[:space:]' < "$f")
        printf 'job|%s|%s\n' "$name" "$jid"
    done
    ids=$(paste -sd, "${receipts[@]}" | paste -sd,)
    squeue --noheader -u "$USER" --format="%i|%T|%R|%M" | while IFS= read -r line; do
        [[ -n "$line" ]] && printf 'squeue|%s\n' "$line"
    done
    sacct -X -nP -j "$ids" -o JobIDRaw,State%30,ExitCode,Elapsed | while IFS= read -r line; do
        [[ -n "$line" ]] && printf 'sacct|%s\n' "$line"
    done
fi

for rep in 1 2 3; do
    if [[ -f "$ROOT/results/rl-code-then-soup-r0${rep}.done" ]]; then
        printf 'rep_done|%d\n' "$rep"
    fi
    for b in 1 2; do
        if [[ -f "$ROOT/runs/rl-code-then-soup-r0${rep}-b${b}/done.json" ]]; then
            printf 'branch_done|r0%d-b%d\n' "$rep" "$b"
        fi
    done
done
"""


def ssh_run(script, timeout=75):
    encoded = base64.b64encode(script.replace("\r\n", "\n").encode("utf-8")).decode("ascii")
    remote_cmd = f"echo {encoded} | base64 -d | bash"
    last_err = ""
    for attempt in range(3):
        result = subprocess.run(
            ["ssh", "-n", "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "kuma", remote_cmd],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            encoding="utf-8",
            creationflags=NO_WINDOW,
            timeout=timeout,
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
        stdin=subprocess.DEVNULL,
        capture_output=True,
        encoding="utf-8",
        creationflags=NO_WINDOW,
        timeout=30,
    )
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or result.stdout.strip())
    logging.info("Orca wake sent: %s", message)


def fetch_rep_summary(rep):
    cmd = f"cat '{ROOT}/runs/rl-code-then-soup-r0{rep}/audit.json'"
    data = json.loads(ssh_run(cmd, timeout=40))
    subs = data["subsets"]
    b1, b2 = data["branches"]
    return (
        f"r0{rep} (seeds {data['seeds'][0]}/{data['seeds'][1]}): "
        f"overall={data['overall'] * 100:.2f}% "
        f"(Arith={subs['math/arithmetic'] * 100:.2f}%, "
        f"GSM8K={subs['math/gsm8k_easy'] * 100:.2f}%, "
        f"PyMath={subs['code/python_math'] * 100:.2f}%, "
        f"MBPP={subs['code/mbpp_easy'] * 100:.2f}%), "
        f"code_tok={b1['code_tokens']:,}+{b2['code_tokens']:,}, "
        f"ledger={data['train_flops_exact']:,} FLOPs, "
        f"sha={data['policy_sha256'][:12]}"
    )


def parse_poll(stdout):
    name_to_job = {}
    job_to_name = {}
    active = {}
    sacct = {}
    reps_done = set()
    branches_done = set()

    for line in stdout.splitlines():
        parts = line.split("|")
        tag = parts[0]
        if tag == "job" and len(parts) >= 3:
            name_to_job[parts[1]] = parts[2]
            job_to_name[parts[2]] = parts[1]
        elif tag == "squeue" and len(parts) >= 5:
            jid = parts[1].strip()
            if jid in job_to_name:
                active[jid] = (parts[2].strip(), parts[3].strip(), parts[4].strip())
        elif tag == "sacct" and len(parts) >= 5:
            jid = parts[1].strip()
            if jid in job_to_name:
                sacct[jid] = (parts[2].strip(), parts[3].strip(), parts[4].strip())
        elif tag == "rep_done" and len(parts) >= 2:
            reps_done.add(int(parts[1]))
        elif tag == "branch_done" and len(parts) >= 2:
            branches_done.add(parts[1])

    return {
        "name_to_job": name_to_job,
        "job_to_name": job_to_name,
        "active": active,
        "sacct": sacct,
        "reps_done": reps_done,
        "branches_done": branches_done,
    }


def monitor(cli, session, interval, state_path):
    alerted_reps = set()
    alerted_failures = set()
    consecutive_errors = 0

    while True:
        try:
            raw = ssh_run(REMOTE_SCRIPT, timeout=90)
            info = parse_poll(raw)
        except Exception as err:
            consecutive_errors += 1
            logging.warning("Kuma poll failed (%d consecutive): %s", consecutive_errors, err)
            if consecutive_errors == 5:
                wake(cli, session, f"W70 monitor lost Kuma access for 5 consecutive checks: {err}")
        else:
            consecutive_errors = 0
            name_to_job = info["name_to_job"]
            active = info["active"]
            sacct = info["sacct"]
            reps_done = info["reps_done"]
            branches_done = info["branches_done"]

            logging.info(
                "Status: jobs=%d active=%d branches_done=%d/6 reps_done=%s active_detail=%s",
                len(name_to_job), len(active), len(branches_done), sorted(reps_done), active,
            )

            if state_path:
                Path(state_path).write_text(
                    json.dumps(
                        {
                            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S %Z"),
                            "jobs": name_to_job,
                            "active": active,
                            "branches_done": sorted(branches_done),
                            "reps_done": sorted(reps_done),
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )

            new_reps = sorted(reps_done - alerted_reps)
            if new_reps:
                try:
                    ssh_run(f"bash '{ROOT}/runner/run.sh' collect > /dev/null", timeout=90)
                except Exception as err:
                    logging.warning("Remote collect failed: %s", err)
                summaries = []
                for rep in new_reps:
                    try:
                        summaries.append(fetch_rep_summary(rep))
                    except Exception as err:
                        summaries.append(f"r0{rep} (audit fetch error: {err})")
                    alerted_reps.add(rep)
                if len(reps_done) == 3:
                    wake(
                        cli,
                        session,
                        "W70 ALL 3 REPLICATES COMPLETED: "
                        + " || ".join(summaries)
                        + ". Collect final report, write runs/rl-placement/RESULTS.md, and send worker_done.",
                    )
                    return
                wake(
                    cli,
                    session,
                    f"W70 REPLICATE LANDED ({len(reps_done)}/3 done): "
                    + " || ".join(summaries)
                    + ". Update runs/rl-placement/RESULTS.md and report progress.",
                )

            new_failures = []
            for name, jid in sorted(name_to_job.items()):
                if jid in active:
                    continue
                if name.startswith("soup") and int(name[4:]) in reps_done:
                    continue
                if name.startswith("b"):
                    slot = int(name[1:])
                    rep_i, b_i = slot // 2 + 1, slot % 2 + 1
                    if f"r0{rep_i}-b{b_i}" in branches_done:
                        continue
                state_str, exit_code, elapsed = sacct.get(jid, ("UNKNOWN", "", ""))
                base_state = state_str.split()[0].rstrip("+")
                key = f"{name}:{jid}:{base_state}"
                if base_state in FAILED_STATES and key not in alerted_failures:
                    new_failures.append(f"{name} job {jid} {state_str} ({exit_code}, {elapsed})")
                    alerted_failures.add(key)
                elif base_state == "COMPLETED" and key not in alerted_failures:
                    new_failures.append(f"{name} job {jid} COMPLETED ({exit_code}) without receipt")
                    alerted_failures.add(key)
            if new_failures:
                wake(cli, session, "W70 Slurm failure detected: " + "; ".join(new_failures))

        time.sleep(interval)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    parser.add_argument("--log", required=True)
    parser.add_argument("--state", default="")
    parser.add_argument("--orca", default=os.environ.get("ORCA_CLI_COMMAND", "orca"))
    parser.add_argument("--interval", type=int, default=120)
    args = parser.parse_args()
    logging.basicConfig(
        filename=args.log,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    logging.info("Starting W70 monitor for session %s (interval=%ds)", args.session, args.interval)
    try:
        monitor(args.orca, args.session, args.interval, args.state)
    except Exception:
        logging.exception("W70 monitor crashed")
        raise
