"""Phase 8 AirLock+ WACV 2026 integration tests using lightweight local fixtures and mocked detector."""
import json
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from skysentinel import config, runners
from skysentinel.agent import agent
from skysentinel.agent.tools import Tools
from skysentinel.ingest import video
from skysentinel.models import Frame, Observation
from skysentinel.pipeline import local_tz
from skysentinel.storage.repository import Repository
from skysentinel.telemetry import airlock, sync
from ui.views import build_csv_exports

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")

SAMPLE_CALIBRATION_YAML = """%YAML:1.0
---
camera_name: DJI_Air_2S
image_width: 1920
image_height: 1080
distortion_model: plumb_bob
camera_matrix: !!opencv-matrix
   rows: 3
   cols: 3
   dt: d
   data: [ 1764.4124664880155, 0.0, 940.3814483113493,
           0.0, 1775.548789765484, 576.0927258679475,
           0.0, 0.0, 1.0 ]
distortion_coefficients: !!opencv-matrix
   rows: 1
   cols: 5
   dt: d
   data: [ 0.08871744254107644, -1.5438032369603156,
           0.004217725112875651, -0.005798505222584687,
           5.873702095567386 ]
"""

SAMPLE_SYNC_CSV = """frame_index,video_time_s,timestamp,drone_lat,drone_lon,drone_altitude_m,vehicle_lat,vehicle_lon,vehicle_altitude_m,vehicle_altitude_wgs84_m,vehicle_speed,vehicle_data_status
0,0.000000,2025-08-23 10:45:07.000000,30.289664,-97.782784,149.500000,30.289000,-97.782000,156.68,131.95,0.0,exact
1,0.500000,2025-08-23 10:45:07.500000,30.289764,-97.782684,150.500000,30.289100,-97.782100,156.68,131.95,2.5,interpolated
2,1.000000,2025-08-23 10:45:08.000000,30.289864,-97.782584,151.500000,30.289200,-97.782200,156.68,131.95,3.0,interpolated
"""


def _make_airlock_fixture(root: Path, frames: int = 12, fps: float = 4.0) -> Path:
    paths = airlock.sequence_paths(root, "DJI_1005")
    paths["video"].parent.mkdir(parents=True, exist_ok=True)
    paths["telemetry"].parent.mkdir(parents=True, exist_ok=True)
    paths["calibration"].parent.mkdir(parents=True, exist_ok=True)

    paths["telemetry"].write_text(SAMPLE_SYNC_CSV, encoding="utf-8")
    paths["calibration"].write_text(SAMPLE_CALIBRATION_YAML, encoding="utf-8")

    out = cv2.VideoWriter(str(paths["video"]), cv2.VideoWriter_fourcc(*"mp4v"), fps, (320, 240))
    for i in range(frames):
        img = np.full((240, 320, 3), 45, np.uint8)
        cv2.rectangle(img, (40 + i * 5, 80), (90 + i * 5, 130), (200, 120, 60), -1)
        out.write(img)
    out.release()
    return root


def test_airlock_telemetry_parsing_and_austin_timestamp_conversion(tmp_path):
    csv_path = tmp_path / "DJI_1005.csv"
    csv_path.write_text(SAMPLE_SYNC_CSV, encoding="utf-8")
    samples, start_time = airlock.load_synchronized_csv(csv_path)
    assert len(samples) == 3
    assert samples[0]["t"] == 0.0
    assert samples[0]["lat"] == pytest.approx(30.289664)
    assert samples[0]["lon"] == pytest.approx(-97.782784)
    assert samples[0]["altitude_m"] == pytest.approx(149.5)
    assert samples[0]["heading_deg"] is None and samples[0]["speed_mps"] is None
    # Austin CDT (2025-08-23) is UTC-05:00 -> 10:45:07 local == 15:45:07 UTC
    assert start_time.utcoffset().total_seconds() == -5 * 3600
    assert start_time.astimezone(timezone.utc) == datetime(2025, 8, 23, 15, 45, 7, tzinfo=timezone.utc)


def test_airlock_sync_interpolation_missing_and_nullable_fields():
    samples = [
        {"t": 0.0, "lat": 30.0, "lon": -97.0, "altitude_m": 100.0, "heading_deg": None, "speed_mps": None},
        {"t": 1.0, "lat": 30.2, "lon": -97.2, "altitude_m": 110.0, "heading_deg": None, "speed_mps": None},
    ]
    mid = sync.match(samples, 0.25, method="interpolate", tolerance_ms=600)
    assert mid["status"] == "interpolated"
    assert mid["values"]["lat"] == pytest.approx(30.05)
    assert mid["values"]["lon"] == pytest.approx(-97.05)
    assert mid["values"]["altitude_m"] == pytest.approx(102.5)
    assert mid["values"]["heading_deg"] is None and mid["values"]["speed_mps"] is None

    miss = sync.match(samples, 5.0, method="nearest", tolerance_ms=600)
    assert miss["status"] == "missing" and miss["values"] is None


def test_airlock_calibration_parsing(tmp_path):
    cal_path = tmp_path / "dji_air2s_1080p.yaml"
    cal_path.write_text(SAMPLE_CALIBRATION_YAML, encoding="utf-8")
    cal = airlock.load_calibration_yaml(cal_path)
    assert cal is not None
    assert cal["camera_name"] == "DJI_Air_2S"
    assert cal["image_width"] == 1920 and cal["image_height"] == 1080
    assert cal["camera_matrix"][0][0] == pytest.approx(1764.4124664880155)
    assert len(cal["distortion_coefficients"]) == 5
    assert cal["extrinsics_available"] is False
    assert cal["object_gps_available"] is False


def test_airlock_pipeline_persistence_dedup_search_and_agent(tmp_path, monkeypatch):
    dataset_root = _make_airlock_fixture(tmp_path / "airlock", frames=12, fps=4.0)
    # Verify video timestamp extraction directly
    vid_path = airlock.sequence_paths(dataset_root, "DJI_1005")["video"]
    assert video.metadata(vid_path)["fps"] == pytest.approx(4.0, abs=0.1)
    sampled = [(n, t) for n, t, _ in video.sample(vid_path, sample_fps=2.0, max_seconds=3.0)]
    assert sampled[0] == (0, 0.0) and sampled[1] == (2, 0.5)

    # Mock YoloTracker so no heavy inference is needed for unit testing
    class _FakeTracker:
        def __init__(self, cfg):
            self.cfg = cfg

        def frames(self, path):
            for num, t, img in video.sample(path, 2.0, max_seconds=3.0):
                obs = [Observation(7, "car", 0.91, (0.2, 0.3, 0.35, 0.45), "blue")]
                yield Frame(num, t, obs, img, stable=(num == 0), camera_shift=0.0 if num == 0 else 0.05)

    monkeypatch.setattr("skysentinel.vision.detector.YoloTracker", _FakeTracker)
    cfg = config.load({"settings.video.sample_fps": 2, "settings.telemetry.method": "nearest"})
    repo = Repository(str(tmp_path / "sentinel.db"))

    run1 = runners.run_airlock(repo, cfg, dataset_dir=dataset_root, image_dir=tmp_path / "frames")
    run2 = runners.run_airlock(repo, cfg, dataset_dir=dataset_root, image_dir=tmp_path / "frames")
    # Duplicate processing prevention returns the same completed run ID without duplicating rows
    assert run2 == run1
    assert repo.rows("SELECT COUNT(*) n FROM processing_runs")[0]["n"] == 1
    assert repo.rows("SELECT COUNT(*) n FROM videos")[0]["n"] == 1

    info = repo.get_run(run1)
    assert info["dataset_source"] == "AirLock-WACV2026"
    assert info["telemetry_provenance"] == "airlock_uav_telemetry"
    assert json.loads(info["calibration_json"])["extrinsics_available"] is False

    # Frames at t=0.0, 0.5, 1.0 match telemetry; frames at t>=1.5 exceed 600ms tolerance -> missing
    tools = Tools(repo, run1, local_tz(json.loads(info["config_json"])))
    missing = tools.get_missing_telemetry_frames()
    assert len(missing) >= 1 and all(r["sync_status"] == "missing" for r in missing)

    # Frame search by class, tracker_id, and timestamp
    car_frames = tools.search_frames(object="car", tracker_id=7)
    assert len(car_frames) == 6
    exact_frame = tools.search_frames(timestamp=car_frames[0]["event_time"])
    assert len(exact_frame) == 1

    # Agent grounded answers
    q_obj = agent.answer(tools, "What objects were detected in this flight?")
    assert "blue car" in q_obj
    q_veh = agent.answer(tools, "How many vehicles were detected?")
    assert "**6** detection observation(s)" in q_veh
    q_pos = agent.answer(tools, "What was the drone's position at 10:45?")
    assert "30.289664" in q_pos and "unavailable" in q_pos.lower()
    q_miss = agent.answer(tools, "Which frames have missing telemetry?")
    assert f"Observed {len(missing)} frame(s) with missing telemetry" in q_miss
    q_trk = agent.answer(tools, "What detections belong to track #7?")
    assert "Track #7 (blue car)" in q_trk
    q_sum = agent.answer(tools, "Summarize this flight using stored observations.")
    assert "DJI_1005_1080p.mp4" in q_sum and "Real AirLock+ UAV telemetry" in q_sum

    # Dashboard renders cleanly with AirLock+ run and exports CSVs
    repo.insert("summaries", run_id=run1, text=tools.summarize(), generator="template",
                created_at=datetime.now(timezone.utc).isoformat())
    repo.db.commit()
    repo.close()

    monkeypatch.setenv("SKYSENTINEL_DB_PATH", str(tmp_path / "sentinel.db"))
    monkeypatch.setenv("SKYSENTINEL_MEDIA_DIR", str(tmp_path / "media"))
    app = AppTest.from_file(APP_PATH, default_timeout=60).run()
    # Select the AirLock+ run in sidebar
    app.sidebar.selectbox(key="active_run_selector").set_value(run1).run()
    assert not app.exception
    assert any("Real AirLock+ UAV footage and telemetry" in i.value for i in app.info)
    app_tools = Tools(app.session_state["repo"], run1, local_tz(json.loads(info["config_json"])))
    exports = build_csv_exports(app.session_state["repo"], app_tools, run1)
    assert "car" in exports["detections"] and "7" in exports["tracks"]


def test_annotate_scaling_and_zone_overlay_separation(tmp_path):
    from ui.views import _annotate

    cfg = config.load()
    img_path = tmp_path / "blank.jpg"
    blank = np.full((360, 640, 3), 20, np.uint8)
    cv2.imwrite(str(img_path), blank)

    # Empty boxes + show_zones=False leaves image untouched (no yellow zone boxes or magenta gate line)
    no_zones = _annotate(str(img_path), [], cfg, show_zones=False)
    assert int(no_zones.max()) <= 30

    # show_zones=True preserves fixed-camera zone polygons and magenta gate line
    with_zones = _annotate(str(img_path), [], cfg, show_zones=True)
    # Gate line at x=0.45*640=288 has magenta (R=255, G=0, B=255) in RGB
    assert with_zones[250, 288, 0] > 200 and with_zones[250, 288, 2] > 200

    # Normalized bbox scaling draws green box on exact scaled pixels and clamps edge coordinates
    box = [{"class": "truck", "tracker_id": 148, "confidence": 0.72, "x1": 0.25, "y1": 0.5, "x2": 0.5, "y2": 1.0}]
    annotated = _annotate(str(img_path), box, cfg, show_zones=False)
    # BGR (0, 220, 60) converts to RGB (60, 220, 0) along top edge y=180, x=160..320
    assert annotated[180, 240, 1] > 180 and annotated[180, 240, 2] < 40 and annotated[180, 240, 0] == 60
    # Zone line at x=288 above box (y=220..300) is NOT drawn when show_zones=False (y=250, x=288 stays dark)
    assert annotated[250, 288, 2] < 40


def test_frames_tab_empty_state_and_detection_matching(tmp_path, monkeypatch):
    from skysentinel import pipeline

    cfg = config.load()
    repo = Repository(str(tmp_path / "sentinel.db"))
    img_dir = tmp_path / "frames"
    img_dir.mkdir(parents=True, exist_ok=True)
    frame_img = np.full((360, 640, 3), 50, np.uint8)
    frames = [
        Frame(0, 0.0, [], frame_img, stable=False, camera_shift=0.5),
        Frame(1, 0.5, [Observation(148, "truck", 0.72, (0.05, 0.65, 0.30, 0.95))], frame_img, stable=False, camera_shift=0.5),
        Frame(2, 1.0, [], frame_img, stable=False, camera_shift=0.5),
    ]
    samples = [
        {"t": 0.0, "lat": 30.289, "lon": -97.782, "altitude_m": 149.5, "heading_deg": None, "speed_mps": None},
        {"t": 0.5, "lat": 30.289, "lon": -97.782, "altitude_m": 149.5, "heading_deg": None, "speed_mps": None},
        {"t": 1.0, "lat": 30.289, "lon": -97.782, "altitude_m": 149.5, "heading_deg": None, "speed_mps": None},
    ]
    run_id = pipeline.run(
        repo, frames, cfg,
        {"name": "DJI_1005_1080p.mp4", "kind": "real", "duration_s": 1.0},
        airlock.parse_timestamp("2025-08-23 10:45:07.000000"),
        0.5, image_dir=img_dir, model="yolov8n.pt",
        telemetry=samples, telemetry_provenance="airlock_uav_telemetry", dataset_source="AirLock-WACV2026",
    )
    tools = Tools(repo, run_id, local_tz(cfg))
    repo.insert("summaries", run_id=run_id, text=tools.summarize(), generator="template",
                created_at=datetime.now(timezone.utc).isoformat())
    repo.db.commit()
    repo.close()

    monkeypatch.setenv("SKYSENTINEL_DB_PATH", str(tmp_path / "sentinel.db"))
    monkeypatch.setenv("SKYSENTINEL_MEDIA_DIR", str(tmp_path / "media"))
    app = AppTest.from_file(APP_PATH, default_timeout=60).run()
    app.sidebar.selectbox(key="active_run_selector").set_value(run_id).run()
    # Default slider lands on frame index 2 (1-based) -> which has the truck detection
    assert any(
        list(df.value.columns) == ["tracker_id", "class", "confidence"]
        and df.value.iloc[0]["tracker_id"] == 148
        and df.value.iloc[0]["class"] == "truck"
        for df in app.dataframe
    )
    # Moving slider to frame 1 (no detections) shows explicit empty message instead of stale boxes
    app.slider(key=f"fr{run_id}").set_value(1).run()
    assert any("No objects detected in this frame." in i.value for i in app.info)
    assert any("Fixed security-zone overlays hidden for moving UAV footage." in c.value for c in app.caption)
    # Clicking Jump to next detection frame moves back to frame 2 with Track #148
    app.button(key=f"jump-det-{run_id}").click().run()
    assert app.session_state[f"fr{run_id}"] == 2

