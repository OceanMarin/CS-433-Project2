"""Wake the W52 dispatch on W52b failures and completion."""

import argparse
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from watch import FAILED, ROOT as W52_ROOT, inspect, wake

ROOT = W52_ROOT + "b"
EXPECTED = {
    *(f"{arm}-r{rep:02}" for arm in ("s123-split2-t50", "w2-split2-t75", "s123-split2-t75")
      for rep in (1, 2, 3)),
    *(f"w2-split2-t50-r{rep:02}" for rep in (4, 5, 6)),
}


def watch(session):
    alerts = set()
    errors = 0
    while True:
        try:
            jobs, states, _, done = inspect(ROOT)
        except (subprocess.SubprocessError, OSError, RuntimeError) as error:
            errors += 1
            print(f"W52b Kuma check failed ({errors} consecutive): {error}")
            if errors == 3:
                wake(session, f"W52b watcher could not read Kuma three times. Inspect SSH access and {ROOT}.")
        else:
            errors = 0
            print(f"{len(done)}/{len(EXPECTED)} W52b receipts. Jobs: {jobs}")
            failures = {f"{job} {state} ({code})" for job, (state, code) in states.items() if state in FAILED}
            if failures - alerts:
                wake(session, "W52b Slurm failure. " + ", ".join(sorted(failures - alerts)) + f". Root {ROOT}.")
                alerts.update(failures)

            if EXPECTED <= done:
                wake(session, f"All twelve W52b evaluations and publication receipts are complete. Root {ROOT}.")
                return
        time.sleep(120)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("session")
    watch(parser.parse_args().session)
