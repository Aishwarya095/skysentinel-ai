"""python scripts/run_pipeline.py [video] [--db out.db]   (no video: simulated scenario)"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from skysentinel import config, pipeline, runners  # noqa: E402
from skysentinel.agent.tools import Tools  # noqa: E402
from skysentinel.storage.repository import Repository  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("video", nargs="?")
ap.add_argument("--db", default="data/processed/sentinel.db")
ap.add_argument("--clock", default="23:30:00", help="simulated time of video start")
args = ap.parse_args()

cfg = config.load()
repo = Repository(args.db)
run_id = (runners.run_video(repo, cfg, args.video, "data/processed/frames", args.clock) if args.video
          else runners.run_scenario(repo, cfg, "data/processed/frames", args.clock))
tools = Tools(repo, run_id, pipeline.local_tz(cfg))
print(tools.summarize())
for a in tools.get_alerts():
    print(f"  [{a['severity']}] {a['message']}")
print(repo.rows("SELECT sync_quality FROM processing_runs WHERE id=?", (run_id,))[0]["sync_quality"])
