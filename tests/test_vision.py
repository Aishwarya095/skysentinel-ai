"""Real YOLO + ByteTrack on a composed clip: a person cut from Ultralytics' sample photo walks
across a textured background. Skipped if ultralytics or the weights are unavailable."""
from pathlib import Path

import cv2
import numpy as np
import pytest

from skysentinel import config, runners
from skysentinel.storage.repository import Repository

ultralytics = pytest.importorskip("ultralytics")


@pytest.fixture(scope="module")
def clip(tmp_path_factory):
    photo = cv2.imread(str(Path(ultralytics.__file__).parent / "assets/bus.jpg"))
    crop = cv2.resize(photo[400:905, 45:245], (120, 303))
    rng = np.random.default_rng(1)
    background = cv2.resize(rng.integers(60, 200, (72, 128, 3), np.uint8), (1280, 720), interpolation=cv2.INTER_NEAREST)
    path = tmp_path_factory.mktemp("v") / "walk.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (1280, 720))
    for i in range(120):                      # 12 s, moving slowly to the right
        frame = background.copy()
        x = 120 + i * 3
        frame[370:673, x:x + 120] = crop
        out.write(frame)
    out.release()
    return path


def test_detection_tracking_and_loitering(clip):
    cfg = config.load({"rules.loitering.seconds": 5})
    repo = Repository()
    try:
        run = runners.run_video(repo, cfg, clip, clock="12:00:00")
    except (ConnectionError, FileNotFoundError) as e:
        pytest.skip(f"weights unavailable: {e}")
    rows = repo.rows("SELECT d.confidence, d.x1, d.x2, t.tracker_id FROM detections d JOIN tracks t ON t.id=d.track_id "
                     "WHERE d.run_id=? AND d.class='person'", (run,))
    assert len(rows) > 40 and len({r["tracker_id"] for r in rows}) == 1
    assert all(0 <= r["confidence"] <= 1 and 0 <= r["x1"] < r["x2"] <= 1 for r in rows)
    assert repo.rows("SELECT COUNT(*) n FROM events WHERE rule_id='loitering'")[0]["n"] == 1
    assert repo.rows("SELECT COUNT(*) n FROM frames WHERE camera_stable=0")[0]["n"] == 0
