"""Entry point of one GPU job: ``python -m followup.worker <job.json>``. Exit code 0 = done, 75 = paused, 1 = failed."""

import json
import os
import sys
import time
import traceback


def main(path):
    from followup.engine import Context, Paused, run_job
    payload = json.load(open(path, encoding="utf-8"))
    ctx = Context(**payload["context"])

    def log(message):
        print(time.strftime("%H:%M:%S ") + str(message), flush=True)
    try:
        run_job(ctx, payload["job"], log, os.environ.get("HF_TOKEN"))
    except Paused as pause:
        log(f"PAUSED: {pause}")
        return 75
    except Exception:  # noqa: BLE001 - reported in this job's log; other jobs continue
        traceback.print_exc()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
