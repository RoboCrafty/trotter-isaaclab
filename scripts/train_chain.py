"""Run stages one after another, training each one on until it stops improving.

    python scripts/train_chain.py 5 12 --run v3      # on the server, inside tmux

A stage counts as still improving if, from the middle third of its latest training to the last third, the
follow score rose or the share of attempts ending in a fall dropped by more than MIN_GAIN. It then gets
--more iterations, at most --extensions times. What happened is written to logs/stages/chain_<run>.txt.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

from train_stages import RUNS, STAGES

MIN_GAIN = 0.01


def latest_log(name: str) -> Path:
    logs = [Path("logs/stages", name, "train.log"), *Path("logs/stages").glob(f"{name}_after_*/train.log")]
    return max((p for p in logs if p.exists()), key=lambda p: p.stat().st_mtime)


def progress(log: Path) -> tuple[bool, float, float]:
    """Whether the run behind this log was still improving, and its last follow score and share of falls."""
    text = log.read_text()
    steps = re.findall(r"Learning iteration (\d+)/(\d+)", text)
    if not steps or int(steps[-1][0]) + 1 < int(steps[-1][1]):
        sys.exit(f"Training did not finish: see {log}")
    changes = []
    for key in ("base_velocity/follow_score", "Episode_Termination/base_contact"):
        values = [float(v) for v in re.findall(rf"{key}: (\S+)", text)]
        third = len(values) // 3
        middle, last = sum(values[-2 * third : -third]) / third, sum(values[-third:]) / third
        changes.append((last - middle, last))
    (score_change, score), (falls_change, falls) = changes
    return score_change > MIN_GAIN or -falls_change > MIN_GAIN, score, falls


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("first", type=int)
    ap.add_argument("last", type=int)
    ap.add_argument("--run", choices=RUNS, help="see train_stages.py")
    ap.add_argument("--iterations", type=int, default=3000, help="of each stage's first training")
    ap.add_argument("--more", type=int, default=1500, help="of each extension")
    ap.add_argument("--extensions", type=int, default=2)
    ap.add_argument("--first-done", action="store_true", help="the first stage has run: only extend it if needed")
    a = ap.parse_args()
    summary = Path("logs/stages", f"chain_{a.run or 'main'}.txt")

    for stage in range(a.first, a.last + 1):
        name = STAGES[stage - 1][0] + (f"_{a.run}" if a.run else "")
        command = [sys.executable, "scripts/train_stages.py", str(stage)]
        command += ["--run", a.run] if a.run else []
        if not (a.first_done and stage == a.first):
            subprocess.run(command + ["--iterations", str(a.iterations)], check=True)
        for extension in range(a.extensions + 1):
            improving, score, falls = progress(latest_log(name))
            state = "still improving" if improving else "levelled off"
            line = f"{name}: after {extension} extensions follow score {score:.3f}, falls {falls:.3f}, {state}"
            print(line)
            with open(summary, "a") as file:
                file.write(line + "\n")
            if not improving or extension == a.extensions:
                break
            subprocess.run(command + ["--more", "--iterations", str(a.more)], check=True)


if __name__ == "__main__":
    main()
