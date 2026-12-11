"""Run the tail-mix monitor without creating a Windows console."""

import argparse
import logging
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "weight-averaging/w41b/extension"))
from watch import CHECK, ROOT as PRIOR_ROOT, inspect, wake
import watch as watcher

ROOT = "/scratch/bche/cs433-tail-mix-gsm8k-6351f3e"
watcher.CHECK = CHECK.replace(PRIOR_ROOT, ROOT) + r"""
if [[ -f gate.done ]]; then
    printf 'done|gate\n'
    python3 -c '
import json
from pathlib import Path
arms = [arm for arm, d in json.load(open("gate.json")).items() if d["passed"]]
expected = [f"{arm}-r{slot:02}" for slot in (0, 1)
            for arm in ("control", "a-gsm24", "b-tiny025", "c-meta005")
            if slot or arm != "control"]
if arms:
    expected += [f"{arm}-r{slot:02}" for slot in (2, 3, 4) for arm in ["control", *arms]]
if all(Path("results", tag + ".done").is_file() for tag in expected):
    print("done|complete")
'
fi
"""


def monitor(cli, session):
    alerted = set()
    reported_gate = False
    errors = 0
    while True:
        try:
            jobs, done, failures = inspect()
        except (subprocess.SubprocessError, OSError, RuntimeError) as error:
            errors += 1
            logging.warning("Kuma check failed (%d consecutive): %s", errors, error)
            if errors == 3:
                wake(cli, session, f"Tail-mix watcher lost Kuma access after three checks. Root {ROOT}.")
        else:
            errors = 0
            logging.info("Jobs %s, %d receipts", jobs, len(done - {"gate", "complete"}))
            if failures - alerted:
                wake(cli, session, "Tail-mix Slurm failure. " + ", ".join(sorted(failures - alerted)))
                alerted.update(failures)
            if "complete" in done:
                wake(cli, session, f"All required GSM8K tail-mix evaluations are complete. Root {ROOT}.")
                return
            if "gate" in done and not reported_gate:
                wake(cli, session, f"The GSM8K tail-mix screening gate completed. Root {ROOT}.")
                reported_gate = True
        time.sleep(120)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    parser.add_argument("--log", required=True)
    parser.add_argument("--orca", required=True)
    args = parser.parse_args()
    logging.basicConfig(filename=args.log, level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        monitor(args.orca, args.session)
    except Exception:
        logging.exception("Watcher stopped")
        raise
