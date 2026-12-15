"""Wake the dispatch when W68 finishes or a Slurm task fails."""

import argparse
import logging
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "weight-averaging/w41b/extension"))
import watch

ROOT = "/scratch/bche/cs433-pretrain-seeds-5377434-w68"
watch.CHECK = watch.CHECK.replace(watch.ROOT, ROOT) + r"""
for seed in 1 2 3; do
    if [[ -f "seed-$seed/policy/done" ]]; then printf 'done|%s\n' "$seed"; fi
done
"""


def monitor(cli, session):
    alerted = set()
    errors = 0
    while True:
        try:
            jobs, done, failures = watch.inspect()
        except (subprocess.SubprocessError, RuntimeError, OSError) as error:
            errors += 1
            logging.warning("Kuma check failed (%d consecutive): %s", errors, error)
            if errors == 3:
                watch.wake(cli, session, f"W68 watcher lost Kuma access after three checks. Root {ROOT}.")
        else:
            errors = 0
            logging.info("W68 jobs %s. Final policy receipts: %s", jobs, sorted(done))
            if failures - alerted:
                watch.wake(cli, session, "W68 Slurm failure. " + ", ".join(sorted(failures - alerted)))
                alerted.update(failures)
            if {"1", "2", "3"} <= done:
                watch.wake(cli, session, f"All three W68 policies and packaged evaluations are complete. Root {ROOT}.")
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
