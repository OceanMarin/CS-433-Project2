"""Windowless watcher for the two W53 replay allocations."""

import argparse
import logging
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "weight-averaging/w41b/extension"))
import watch

ROOT = "/scratch/bche/cs433-repro-rl-code-b4df3a0"
watch.CHECK = watch.CHECK.replace(watch.ROOT, ROOT) + r"""
for rank in a b; do
    if [[ -f "$rank/done" ]]; then printf 'done|%s\n' "$rank"; fi
done
"""


def monitor(cli, session):
    alerted = set()
    failures_in_a_row = 0
    while True:
        try:
            jobs, done, failures = watch.inspect()
        except Exception as error:
            failures_in_a_row += 1
            logging.warning("Kuma query failed (%d consecutive): %s", failures_in_a_row, error)
            if failures_in_a_row == 3:
                watch.wake(cli, session, f"W53 replay watcher lost access after three checks. Root {ROOT}.")
        else:
            failures_in_a_row = 0
            logging.info("W53 jobs %s. Verified replays: %s", jobs, sorted(done))
            if failures - alerted:
                watch.wake(cli, session, "W53 replay Slurm failure. " + ", ".join(sorted(failures - alerted)))
                alerted.update(failures)
            if {"a", "b"} <= done:
                watch.wake(cli, session, f"Both W53 code-only RL replays and packaged evaluations are complete. Root {ROOT}.")
                return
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
