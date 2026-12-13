import csv
import io
import json
import threading
from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from skysentinel import config, runners
from skysentinel.agent.tools import Tools
from skysentinel.ingest.video import save_upload, validate_upload
from skysentinel.pipeline import local_tz
from skysentinel.storage.repository import Repository
from ui.views import build_csv_exports

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


class _DummyUpload(io.BytesIO):
    def __init__(self, name: str, data: bytes):
        super().__init__(data)
        self.name = name
        self.size = len(data)


def _make_mp4_bytes(tmp_path: Path, name: str = "clip.mp4", frames: int = 15) -> bytes:
    path = tmp_path / name
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for i in range(frames):
        img = np.full((240, 320, 3), 40, np.uint8)
        cv2.rectangle(img, (40 + i * 4, 60), (90 + i * 4, 180), (200, 200, 200), -1)
        out.write(img)
    out.release()
    return path.read_bytes()


def test_validate_upload_checks_extension_empty_and_size():
    assert validate_upload(None) == (False, None)
    assert validate_upload(_DummyUpload("clip.MP4", b"abc"), max_mb=10) == (True, None)
    assert validate_upload(_DummyUpload("clip.avi", b"abc"), max_mb=10) == (True, None)

    ok_empty, msg_empty = validate_upload(_DummyUpload("empty.mp4", b""), max_mb=10)
    assert not ok_empty and "empty" in msg_empty.lower()

    ok_ext, msg_ext = validate_upload(_DummyUpload("notes.txt", b"abc"), max_mb=10)
    assert not ok_ext and "unsupported" in msg_ext.lower()

    ok_big, msg_big = validate_upload(_DummyUpload("big.mp4", b"x" * (2 * 1024 * 1024)), max_mb=1)
    assert not ok_big and "1 MB" in msg_big


def test_save_upload_streams_bytes_to_unique_path(tmp_path):
    upload = _DummyUpload("Test.MP4", b"video-payload")
    upload.seek(5)
    saved = save_upload(upload, tmp_path)
    assert saved.parent.parent == tmp_path
    assert saved.name == "Test.MP4"
    assert saved.read_bytes() == b"video-payload"


def test_app_upload_enables_analyse_clip_and_runs_yolo(tmp_path, monkeypatch):
    pytest.importorskip("ultralytics")
    monkeypatch.setenv("SKYSENTINEL_DB_PATH", str(tmp_path / "sentinel.db"))
    monkeypatch.setenv("SKYSENTINEL_MEDIA_DIR", str(tmp_path / "media"))
    mp4_bytes = _make_mp4_bytes(tmp_path)

    at = AppTest.from_file(APP_PATH, default_timeout=60).run()
    assert not at.exception
    assert any("ACTIVE RUN: SIMULATED" in w.value for w in at.warning)

    analyse_btn = [b for b in at.sidebar.button if b.key == "analyse_clip"][0]
    assert analyse_btn.disabled is True

    uploader = [w for w in at.sidebar if w.type == "file_uploader"][0]
    uploader.set_value(("gate_clip.mp4", mp4_bytes, "video/mp4")).run()

    analyse_btn = [b for b in at.sidebar.button if b.key == "analyse_clip"][0]
    assert analyse_btn.disabled is False

    analyse_btn.click().run()
    assert not at.exception
    assert not at.error
    assert any("ACTIVE RUN: REAL VIDEO" in i.value for i in at.info)

    repo = at.session_state["repo"]
    run_id = at.session_state["run"]
    row = repo.rows(
        "SELECT r.status, r.run_type, r.tracker, r.model, v.kind, v.name "
        "FROM processing_runs r JOIN videos v ON v.id=r.video_id WHERE r.id=?",
        (run_id,),
    )[0]
    assert row["kind"] == "real"
    assert row["run_type"] == "real"
    assert row["tracker"] == "bytetrack"
    assert row["status"] == "completed"
    assert row["model"] == "yolov8n.pt"

    # Simulated scenario still works afterwards
    sim_btn = [b for b in at.sidebar.button if "Run simulated scenario" in b.label][0]
    sim_btn.click().run()
    assert not at.exception
    assert any("ACTIVE RUN: SIMULATED" in w.value for w in at.warning)


def test_app_empty_and_corrupted_upload_handling(tmp_path, monkeypatch):
    monkeypatch.setenv("SKYSENTINEL_DB_PATH", str(tmp_path / "sentinel.db"))
    monkeypatch.setenv("SKYSENTINEL_MEDIA_DIR", str(tmp_path / "media"))
    at = AppTest.from_file(APP_PATH, default_timeout=30).run()
    sim_run_id = at.session_state["run"]

    uploader = [w for w in at.sidebar if w.type == "file_uploader"][0]
    uploader.set_value(("empty.mp4", b"", "video/mp4")).run()
    analyse_btn = [b for b in at.sidebar.button if b.key == "analyse_clip"][0]
    assert analyse_btn.disabled is True
    assert any("empty" in e.value.lower() for e in at.sidebar.error)

    uploader = [w for w in at.sidebar if w.type == "file_uploader"][0]
    uploader.set_value(("corrupt.mp4", b"not a valid video", "video/mp4")).run()
    analyse_btn = [b for b in at.sidebar.button if b.key == "analyse_clip"][0]
    assert analyse_btn.disabled is False
    analyse_btn.click().run()
    assert any("could not be read as a video" in e.value.lower() for e in at.sidebar.error)
    assert at.session_state["run"] == sim_run_id


def test_dashboard_frame_toggle_labels_csv_and_annotated_export(tmp_path, monkeypatch):
    monkeypatch.setenv("SKYSENTINEL_DB_PATH", str(tmp_path / "sentinel.db"))
    monkeypatch.setenv("SKYSENTINEL_MEDIA_DIR", str(tmp_path / "media"))
    app = AppTest.from_file(APP_PATH, default_timeout=60).run()
    run = app.session_state["run"]
    repo = app.session_state["repo"]
    summary_blocks = [m.value for m in app.markdown if m.value.startswith("**Summary:**")]
    assert summary_blocks and "Run #" + str(run) in summary_blocks[0]
    assert "\n" not in summary_blocks[0]
    assert any("Processing history" in h.value for h in app.subheader)
    history_table = next(df.value for df in app.dataframe if "frame_count" in df.value.columns)
    assert run in history_table["run_id"].tolist()

    open_alert = repo.rows("SELECT id FROM alerts WHERE run_id=? AND status='open' ORDER BY id LIMIT 1", (run,))[0]
    alert_id = open_alert["id"]
    app.button(key=f"ack-{run}-{alert_id}").click().run()
    assert repo.rows("SELECT status, acknowledged_at FROM alerts WHERE id=? AND run_id=?",
                     (alert_id, run))[0]["status"] == "acknowledged"
    app.button(key=f"resolve-{run}-{alert_id}").click().run()
    resolved = repo.rows("SELECT status, acknowledged_at, resolved_at FROM alerts WHERE id=? AND run_id=?",
                         (alert_id, run))[0]
    assert resolved["status"] == "resolved" and resolved["acknowledged_at"] and resolved["resolved_at"]
    app.selectbox(key=f"alert-status-{run}").set_value("resolved").run()
    assert app.session_state[f"alert-status-{run}"] == "resolved"

    track = repo.rows("SELECT tracker_id FROM tracks WHERE run_id=? ORDER BY tracker_id LIMIT 1", (run,))[0]
    event_time = repo.rows(
        "SELECT f.event_time FROM frames f JOIN detections d ON d.frame_id=f.id AND d.run_id=f.run_id "
        "JOIN tracks t ON t.id=d.track_id AND t.run_id=d.run_id "
        "WHERE f.run_id=? AND t.tracker_id=? ORDER BY f.event_time LIMIT 1",
        (run, track["tracker_id"]),
    )[0]["event_time"]
    app.selectbox(key=f"search_tracker_{run}").set_value(track["tracker_id"]).run()
    result_columns = ["frame_id", "event_time", "video_time", "objects", "sync_status", "zone_suppression_reason"]
    search_results = lambda current: next(x.value for x in current.dataframe
                                          if list(x.value.columns) == result_columns)
    assert search_results(app).shape[0] > 0
    assert all(f"#{track['tracker_id']}" in row for row in search_results(app)["objects"])
    app.text_input(key=f"search_timestamp_{run}").set_value(event_time).run()
    assert search_results(app)["event_time"].tolist() == [event_time]

    app.segmented_control(key=f"frame-view-{run}").set_value("Original").run()
    assert app.session_state[f"frame-view-{run}"] == "Original"
    app.segmented_control(key=f"frame-view-{run}").set_value("Annotated").run()
    assert app.session_state[f"frame-view-{run}"] == "Annotated"

    frame_table = app.dataframe[0].value
    assert list(frame_table.columns) == ["tracker_id", "class", "confidence"]
    assert not frame_table.empty

    urls = {button.label: button.proto.url for button in app.download_button}
    assert set(urls) >= {
        "Download detections CSV", "Download tracks CSV", "Download alerts CSV"
    }
    assert all(urls[name].endswith(".csv") for name in urls)
    exports = build_csv_exports(repo, Tools(repo, run, local_tz(config.load())), run)
    detections = list(csv.DictReader(io.StringIO(exports["detections"])))
    tracks = list(csv.DictReader(io.StringIO(exports["tracks"])))
    alerts = list(csv.DictReader(io.StringIO(exports["alerts"])))
    assert detections and {"class", "tracker_id", "confidence"} <= detections[0].keys()
    assert tracks and {"tracker_id", "first_seen_clock", "last_seen_clock"} <= tracks[0].keys()
    assert alerts and {"status", "severity", "message"} <= alerts[0].keys()

    export = next(b for b in app.button if b.label == "Prepare annotated video export")
    export.click().run()
    payload = app.session_state[f"annotated-export-{run}"]
    path = tmp_path / "annotated.mp4"
    path.write_bytes(payload)
    cap = cv2.VideoCapture(str(path))
    assert cap.isOpened()
    ok, frame = cap.read()
    cap.release()
    assert ok and frame is not None and frame.size > 0


def test_dashboard_zone_editor_applies_geometry_only_to_new_runs(tmp_path, monkeypatch):
    monkeypatch.setenv("SKYSENTINEL_DB_PATH", str(tmp_path / "sentinel.db"))
    monkeypatch.setenv("SKYSENTINEL_MEDIA_DIR", str(tmp_path / "media"))
    app = AppTest.from_file(APP_PATH, default_timeout=60).run()
    original_run = app.session_state["run"]
    candidate = json.loads(app.session_state["zone_geometry_editor"])
    candidate["zones"][0]["points"][0] = [0.07, 0.55]
    app.text_area(key="zone_geometry_editor").set_value(json.dumps(candidate)).run()
    app.sidebar.button(key="apply-zone-geometry").click().run()
    assert app.session_state["applied_zone_config"]["zones"][0]["points"][0] == [0.07, 0.55]

    run_button = next(b for b in app.sidebar.button if "Run simulated scenario" in b.label)
    run_button.click().run()
    new_run = app.session_state["run"]
    assert new_run != original_run
    stored = json.loads(app.session_state["repo"].get_run(new_run)["config_json"])
    assert stored["zones"]["zones"][0]["points"][0] == [0.07, 0.55]
    old = json.loads(app.session_state["repo"].get_run(original_run)["config_json"])
    assert old["zones"]["zones"][0]["points"][0] != [0.07, 0.55]


def test_repository_handles_concurrent_scenario_runs():
    cfg = config.load()
    repo = Repository()
    errors = []

    def worker():
        try:
            runners.run_scenario(repo, cfg, duration=10)
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    runs = repo.rows("SELECT status FROM processing_runs")
    assert len(runs) == 4 and all(r["status"] == "completed" for r in runs)
