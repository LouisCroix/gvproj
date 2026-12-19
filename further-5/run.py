"""Wall-clock supervised entry point for the PIE ablation study."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path


def main():
    start = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="PIE-Bench")
    parser.add_argument("--output-dir", default="results/further_5")
    parser.add_argument("--minutes", type=int, default=200, choices=range(1, 201), metavar="1..200")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    out = Path(args.output_dir).resolve()
    if (out/"protocol.json").exists() and "further-5" not in json.loads((out/"protocol.json").read_text()) :
        parser.error("Use a new directory, not the previous pilot output.")
    out.mkdir(parents=True, exist_ok=True)
    deadline = start + 60 * args.minutes
    cmd = [sys.executable, "-u", str(Path(__file__).with_name("study.py")),
           str(Path(args.data_root).resolve()), str(out), str(deadline), str(int(args.prepare_only))]
    worker = subprocess.Popen(cmd)
    try:
        code = worker.wait(timeout=max(0, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        worker.kill()
        worker.wait(timeout=10)
        code = 124
    except BaseException:
        worker.kill()
        raise
    info = dict(exit_code=code, seconds=round(time.monotonic()-start, 2),
                status={0: "prepared" if args.prepare_only else "complete",
                        124: "paused_budget"}.get(code, "failed"))
    (out / "launch.json").write_text(json.dumps(info), encoding="utf8")
    print(info, out)
    return code


if __name__ == "__main__":
    sys.exit(main())
