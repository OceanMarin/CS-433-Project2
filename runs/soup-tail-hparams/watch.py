"""Background Slurm watcher for W57 that exits on failure, gate completion, or final completion."""

import argparse
import subprocess
import sys
import time


FAILED = {
    "BOOT_FAIL", "CANCELLED", "DEADLINE", "FAILED", "NODE_FAIL", "OUT_OF_MEMORY",
    "PREEMPTED", "REVOKED", "TIMEOUT",
}


def inspect(scratch):
    script = f"""
set -e
cd "{scratch}"
for f in screen.job-id gate.job-id extend.job-id; do
    if [[ -f $f ]]; then printf 'job|%s|%s\\n' "$f" "$(cat "$f")"; fi
done
if [[ -f extend.skipped ]]; then echo "skipped|1"; fi
if [[ -f gate.json ]]; then echo "gate_json|1"; fi
jobs=$(cat *.job-id 2>/dev/null | paste -sd, || true)
if [[ -n $jobs ]]; then
    sacct -X -n -P -j "$jobs" -o JobID%40,State%40,ExitCode | sed '/^$/d; s/^/state|/'
fi
for d in results/*.done; do
    if [[ -f $d ]]; then printf 'done|%s\\n' "$(basename "$d" .done)"; fi
done
"""
    res = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=40", "kuma", script],
        check=True, capture_output=True, encoding="utf-8", timeout=90,
    )
    jobs, states, done = {}, {}, set()
    skipped = False
    gate_json = False
    for line in res.stdout.splitlines():
        parts = line.split("|")
        if parts[0] == "job":
            jobs[parts[1]] = parts[2].strip()
        elif parts[0] == "state":
            states[parts[1]] = (parts[2].split()[0], parts[3].strip())
        elif parts[0] == "done":
            done.add(parts[1])
        elif parts[0] == "skipped":
            skipped = True
        elif parts[0] == "gate_json":
            gate_json = True
    return jobs, states, done, skipped, gate_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--scratch", required=True)
    parser.add_argument("--phase", choices=("gate", "final"), required=True)
    parser.add_argument("--interval", type=int, default=60)
    args = parser.parse_args()

    errors = 0
    while True:
        try:
            jobs, states, done, skipped, gate_json = inspect(args.scratch)
        except (subprocess.SubprocessError, OSError) as exc:
            errors += 1
            print(f"[{time.strftime('%H:%M:%S')}] SSH check error ({errors}): {exc}", flush=True)
            if errors >= 15:
                print(f"WATCHER_SSH_ERROR: {exc}", flush=True)
                sys.exit(2)
            time.sleep(30)
            continue

        errors = 0
        failures = [
            f"{jid}:{st}({code})"
            for jid, (st, code) in sorted(states.items())
            if st in FAILED or (st == "COMPLETED" and code != "0:0")
        ]
        if failures:
            print(f"SLURM_FAILURE: {', '.join(failures)} | done={len(done)} | jobs={jobs}", flush=True)
            sys.exit(1)

        screen_id = jobs.get("screen.job-id")
        gate_id = jobs.get("gate.job-id")
        extend_id = jobs.get("extend.job-id")

        if args.phase == "gate":
            gate_state = states.get(gate_id) if gate_id else None
            if gate_state == ("COMPLETED", "0:0") and gate_json:
                print(
                    f"GATE_COMPLETE: gate={gate_id} extend={extend_id or ('skipped' if skipped else 'missing')} done={len(done)}",
                    flush=True,
                )
                sys.exit(0)
        else:
            if skipped:
                print(f"FINAL_COMPLETE_SKIPPED: no arms passed gate | done={len(done)}", flush=True)
                sys.exit(0)
            if extend_id:
                ext_tasks = {k: v for k, v in states.items() if k == extend_id or k.startswith(f"{extend_id}_")}
                if ext_tasks and all(v == ("COMPLETED", "0:0") for v in ext_tasks.values()):
                    print(f"FINAL_COMPLETE: extend={extend_id} tasks={len(ext_tasks)} done={len(done)}", flush=True)
                    sys.exit(0)

        active = {st: sum(1 for s, _ in states.values() if s == st) for st in sorted({s for s, _ in states.values()})}
        print(f"[{time.strftime('%H:%M:%S')}] phase={args.phase} states={active} done={len(done)} jobs={jobs}", flush=True)
        time.sleep(args.interval)


if __name__ == "__main__":
    main()
