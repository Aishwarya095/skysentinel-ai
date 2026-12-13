"""Controlled experiments on SIMULATED data. They test logic, not real-world accuracy.
python scripts/evaluate.py"""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from skysentinel import config, runners  # noqa: E402
from skysentinel.storage.repository import Repository  # noqa: E402
from skysentinel.telemetry import simulator, sync  # noqa: E402
from skysentinel.vision import scenario  # noqa: E402


def score(cfg, dropout=0.0, seed=0, fps=2):
    repo = Repository()
    run = runners.run_scenario(repo, cfg, dropout=dropout, seed=seed, fps=fps)
    got = Counter((r["rule_id"], r["class"]) for r in repo.rows(
        "SELECT e.rule_id, t.class FROM events e JOIN tracks t ON t.id=e.track_id WHERE e.run_id=? "
        "AND e.rule_id != 'night_presence'", (run,)))
    want = Counter(scenario.EXPECTED)
    return sum((got & want).values()), sum((got - want).values()), sum((want - got).values())


def table(title, header, rows):
    print(f"\n### {title}\n| " + " | ".join(header) + " |\n|" + "---|" * len(header))
    for r in rows:
        print("| " + " | ".join(str(v) for v in r) + " |")


def aggregate(cfg, **kw):
    tp, fp, fn = map(sum, zip(*(score(cfg, seed=s, **kw) for s in range(20))))
    return f"{tp / max(tp + fp, 1):.2f}", f"{tp / max(tp + fn, 1):.2f}"


def main():
    cfg = config.load()
    table("Missed detections (20 seeds, ID changes after a gap over 3 s)", ["miss rate", "precision", "recall"],
          [(d, *aggregate(cfg, dropout=d)) for d in (0.0, 0.1, 0.3, 0.5, 0.7)])
    table("Sampling rate at 30% miss rate (20 seeds)", ["fps", "precision", "recall"],
          [(f, *aggregate(cfg, dropout=0.3, fps=f)) for f in (1, 2, 5)])
    table("Loitering threshold, no misses (scripted loiterer waits about 50 s)", ["seconds", "precision", "recall"],
          [(s, *aggregate(config.load({"rules.loitering.seconds": s}))) for s in (5, 15, 30, 45, 60)])

    rows = []
    t = cfg["settings"]["telemetry"]
    samples = simulator.generate(300, t)
    for method, tol in (("nearest", 250), ("nearest", 500), ("nearest", 600), ("interpolate", 500), ("interpolate", 600)):
        q = sync.quality([sync.match(samples, i / 5, method, tol) for i in range(1500)])
        rows.append((method, tol, q["matched"], q["interpolated"], q["missing"], q["p95_gap_ms"]))
    table("Telemetry sync (1 Hz, 60 ms jitter, 2% dropout, 5 fps video)",
          ["method", "tolerance ms", "matched %", "interpolated %", "missing %", "p95 gap ms"], rows)


if __name__ == "__main__":
    main()
