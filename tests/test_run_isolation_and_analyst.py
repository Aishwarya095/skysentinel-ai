"""Run-isolation, SQLite migration, telemetry provenance, and offline analyst tests."""
import sqlite3
from pathlib import Path

import cv2
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from skysentinel import config, pipeline, runners
from skysentinel.agent import agent
from skysentinel.agent.tools import Tools
from skysentinel.models import Frame, Observation
from skysentinel.storage.repository import Repository

APP_PATH = str(Path(__file__).resolve().parents[1] / "app.py")


def _make_mp4(tmp_path: Path, name: str = "real_clip.mp4") -> bytes:
    path = tmp_path / name
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (320, 240))
    for i in range(15):
        img = np.full((240, 320, 3), 50, np.uint8)
        cv2.rectangle(img, (30 + i * 5, 70), (80 + i * 5, 170), (220, 220, 220), -1)
        out.write(img)
    out.release()
    return path.read_bytes()


def _seed_two_isolated_runs() -> tuple[Repository, int, int, dict]:
    cfg = config.load()
    repo = Repository()
    sim_run = runners.run_scenario(repo, cfg, clock="23:30:00", duration=180)

    # Second run: "real" video with distinct vehicles (2 cars, 1 truck, 1 bus) and unstable frames
    frames = [
        Frame(0, 0.0, [
            Observation(3, "car", 0.91, (0.10, 0.20, 0.22, 0.32), "blue"),
            Observation(15, "truck", 0.88, (0.50, 0.25, 0.68, 0.40), "white"),
        ], stable=True, camera_shift=0.0),
        Frame(1, 0.5, [
            Observation(3, "car", 0.92, (0.12, 0.20, 0.24, 0.32), "blue"),
            Observation(14, "car", 0.85, (0.30, 0.60, 0.42, 0.72), "red"),
            Observation(15, "truck", 0.89, (0.52, 0.25, 0.70, 0.40), "white"),
        ], stable=False, camera_shift=0.045),
        Frame(2, 1.0, [
            Observation(3, "car", 0.90, (0.14, 0.20, 0.26, 0.32), "blue"),
            Observation(49, "bus", 0.87, (0.70, 0.15, 0.90, 0.35), "yellow"),
        ], stable=False, camera_shift=0.12),
        Frame(3, 1.5, [
            Observation(3, "car", 0.93, (0.16, 0.20, 0.28, 0.32), "blue"),
            Observation(14, "car", 0.84, (0.34, 0.60, 0.46, 0.72), "red"),
        ], stable=False, camera_shift=0.18),
    ]
    meta = {
        "name": "meva_test_drone.mp4",
        "kind": "real",
        "fps": 29.97,
        "width": 3840,
        "height": 2160,
        "duration_s": 2.0,
        "licence": "CC BY 4.0",
        "attribution": "MEVA UAV",
    }
    real_run = pipeline.run(
        repo,
        frames,
        cfg,
        meta,
        runners.start_at(cfg, "23:30:00"),
        0.5,
        model="yolov8n.pt",
    )
    return repo, sim_run, real_run, cfg


def test_legacy_sqlite_migration_preserves_existing_records(tmp_path):
    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.executescript("""
        PRAGMA foreign_keys = ON;
        CREATE TABLE videos(id INTEGER PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL,
          source_url TEXT, licence TEXT, attribution TEXT, checksum TEXT, fps REAL, width INTEGER, height INTEGER, duration_s REAL);
        CREATE TABLE processing_runs(id INTEGER PRIMARY KEY, video_id INTEGER NOT NULL REFERENCES videos(id),
          started_at TEXT NOT NULL, finished_at TEXT, status TEXT NOT NULL,
          code_version TEXT, model TEXT, weights_sha256 TEXT, tracker TEXT, rule_version TEXT NOT NULL,
          config_json TEXT NOT NULL, telemetry_seed INTEGER, sync_quality TEXT, error TEXT);
        CREATE TABLE security_zones(id INTEGER PRIMARY KEY, video_id INTEGER NOT NULL REFERENCES videos(id),
          name TEXT NOT NULL, type TEXT NOT NULL, points_json TEXT NOT NULL, config_version TEXT NOT NULL);
        CREATE TABLE telemetry(id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL REFERENCES processing_runs(id),
          t REAL NOT NULL, time_utc TEXT NOT NULL, lat REAL, lon REAL, altitude_m REAL, heading_deg REAL, speed_mps REAL,
          is_simulated INTEGER NOT NULL);
        CREATE TABLE frames(id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL REFERENCES processing_runs(id),
          number INTEGER NOT NULL, video_time REAL NOT NULL, event_time TEXT NOT NULL, image_path TEXT,
          description TEXT, description_source TEXT, telemetry_id INTEGER, telemetry_id_next INTEGER,
          sync_status TEXT NOT NULL, sync_gap_ms REAL, camera_stable INTEGER NOT NULL);
        CREATE TABLE tracks(id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL REFERENCES processing_runs(id),
          tracker_id INTEGER NOT NULL, class TEXT NOT NULL, colour TEXT, first_seen TEXT, last_seen TEXT);
        CREATE TABLE detections(id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL, frame_id INTEGER NOT NULL,
          track_id INTEGER NOT NULL, class TEXT NOT NULL, confidence REAL NOT NULL, x1 REAL, y1 REAL, x2 REAL, y2 REAL);
        CREATE TABLE events(id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL, rule_id TEXT NOT NULL, zone_id INTEGER,
          track_id INTEGER, start_time TEXT NOT NULL, end_time TEXT NOT NULL, certainty TEXT NOT NULL, severity TEXT NOT NULL, reason TEXT NOT NULL);
        CREATE TABLE event_evidence(event_id INTEGER NOT NULL, detection_id INTEGER NOT NULL, run_id INTEGER NOT NULL, role TEXT NOT NULL);
        CREATE TABLE alerts(id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL, event_id INTEGER NOT NULL, severity TEXT NOT NULL,
          message TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'open', dedup_key TEXT NOT NULL);
        CREATE TABLE summaries(id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL, text TEXT NOT NULL, generator TEXT NOT NULL, created_at TEXT NOT NULL);

        INSERT INTO videos(id, name, kind) VALUES (1, 'old_meva.mp4', 'real');
        INSERT INTO processing_runs(id, video_id, started_at, status, rule_version, config_json)
          VALUES (10, 1, '2026-01-01T00:00:00Z', 'completed', '1.0+abc', '{}');
        INSERT INTO security_zones(id, video_id, name, type, points_json, config_version)
          VALUES (1, 1, 'main gate', 'gate', '[]', '1.0+abc');
        INSERT INTO telemetry(id, run_id, t, time_utc, lat, lon, altitude_m, heading_deg, speed_mps, is_simulated)
          VALUES (1, 10, 0.0, '2026-01-01T00:00:00Z', 15.0, 75.0, 30.0, 90.0, 0.0, 1);
        INSERT INTO frames(id, run_id, number, video_time, event_time, sync_status, camera_stable)
          VALUES (1, 10, 0, 0.0, '2026-01-01T00:00:00Z', 'matched', 1);
    """)
    conn.commit()
    conn.close()

    repo = Repository(str(db_path))
    run = repo.get_run(10)
    assert run["video"] == "old_meva.mp4"
    assert run["run_type"] == "real"
    assert run["telemetry_provenance"] == "simulated_hovering_drone"
    assert repo.rows("SELECT run_id FROM security_zones WHERE id=1")[0]["run_id"] == 10
    assert repo.rows("SELECT source FROM telemetry WHERE id=1")[0]["source"] == "simulated"
    assert repo.rows("SELECT zone_suppression_reason FROM frames WHERE id=1")[0]["zone_suppression_reason"] is None


def test_offline_analyst_queries_and_sql_consistency():
    repo, sim_run, real_run, cfg = _seed_two_isolated_runs()
    tz = pipeline.local_tz(cfg)
    real_tools = Tools(repo, real_run, tz)
    sim_tools = Tools(repo, sim_run, tz)

    # 1 & 2. Tracked cars & trucks -> get_tracks (NOT search_frames)
    q1 = agent.answer(real_tools, "List all cars detected in the current video with their tracker IDs.")
    assert "| Tracker ID | Class |" in q1
    assert "| 3 | car |" in q1 and "| 14 | car |" in q1
    assert "See the Search tab" not in q1

    q1b = agent.answer(real_tools, "Show all tracked cars with their tracker IDs.")
    assert "| 3 | car |" in q1b and "| 14 | car |" in q1b

    q2 = agent.answer(real_tools, "List all trucks.")
    assert "| 15 | truck |" in q2 and "| 3 |" not in q2

    # Empty track query wording
    q_empty = agent.answer(real_tools, "Show all tracked motorcycles.")
    assert q_empty == "No matching tracks were found in the selected processing run."

    # 3. Unique vehicle tracks count matches SQL
    sql_unique_vehicles = repo.rows(
        "SELECT COUNT(*) n FROM tracks WHERE run_id=? AND class IN ('car','truck','bus','motorcycle')",
        (real_run,),
    )[0]["n"]
    q3 = agent.answer(real_tools, "How many unique vehicle tracks are present?")
    assert f"Found {sql_unique_vehicles} unique vehicle track(s)" in q3

    # 4. Detection observation counts vs unique frames vs unique tracks
    sql_car_dets = repo.rows(
        "SELECT COUNT(*) n FROM detections WHERE run_id=? AND class='car'", (real_run,)
    )[0]["n"]
    sql_car_frames = repo.rows(
        "SELECT COUNT(DISTINCT frame_id) n FROM detections WHERE run_id=? AND class='car'", (real_run,)
    )[0]["n"]
    q4 = agent.answer(real_tools, "How many car detection observations were recorded?")
    assert f"**{sql_car_dets}** detection observation(s)" in q4
    assert f"**{sql_car_frames}** unique frame(s)" in q4
    assert "**2** unique track(s)" in q4

    q4b = agent.answer(real_tools, "How many vehicle detections are recorded in this run?")
    sql_veh_dets = repo.rows(
        "SELECT COUNT(*) n FROM detections WHERE run_id=? AND class IN ('car','truck','bus','motorcycle')",
        (real_run,),
    )[0]["n"]
    assert f"**{sql_veh_dets}** detection observation(s)" in q4b

    # 5. Frames containing cars -> search_frames
    q5 = agent.answer(real_tools, "How many frames contain cars?")
    assert f"{sql_car_frames} frame(s) contain car" in q5

    # 6. Vehicles first seen between two timestamps
    q6 = agent.answer(real_tools, "Show vehicles first seen between 23:30 and 23:31")
    assert "| 3 | car |" in q6 and "| 49 | bus |" in q6

    # 7. Loitering check (must NOT leak from simulated run!)
    q7_real = agent.answer(real_tools, "Was anyone loitering?")
    assert "No record" in q7_real
    q7_sim = agent.answer(sim_tools, "Was anyone loitering?")
    assert "loitering" in q7_sim

    # 8. Alerts check (run-isolated)
    q8_real = agent.answer(real_tools, "Show all alerts.")
    assert "No record" in q8_real
    q8_sim = agent.answer(sim_tools, "Show all alerts.")
    assert "alert(s)" in q8_sim

    # 9. Detailed summarization prompt with negative disclaimer must NOT route to loitering!
    q9 = agent.answer(
        real_tools,
        "Summarize the objects detected in this drone video. List each vehicle class, its tracker ID, "
        "first-seen time and last-seen time. Identify any tracking gaps or camera-motion limitations. "
        "Only report events supported by recorded detections. Do not invent entry, exit or loitering events.",
    )
    assert "meva_test_drone.mp4" in q9
    assert "| 3 | car |" in q9 and "| 15 | truck |" in q9 and "| 49 | bus |" in q9
    assert "Camera movement was detected in 3 of 4 sampled frame(s)" in q9
    assert "None recorded in this run" in q9

    # 10. Longest vehicle track + follow-up context
    q10 = agent.answer(real_tools, "Which vehicle track lasted the longest?")
    assert "Track #3" in q10 and "1.5 s" in q10

    ctx = {}
    agent.answer(real_tools, "Show all tracked cars.", context=ctx)
    follow = agent.answer(real_tools, "Which one was seen for the longest duration?", context=ctx)
    assert "Track #3" in follow

    # Telemetry provenance query
    q_tel = agent.answer(real_tools, "Is the GPS telemetry real or simulated?")
    assert "simulated" in q_tel.lower()
    assert "NOT extracted from video metadata" in q_tel


def test_ui_run_isolation_switching_and_separate_sessions(tmp_path, monkeypatch):
    pytest.importorskip("ultralytics")
    monkeypatch.setenv("SKYSENTINEL_DB_PATH", str(tmp_path / "sentinel.db"))
    monkeypatch.setenv("SKYSENTINEL_MEDIA_DIR", str(tmp_path / "media"))
    mp4_bytes = _make_mp4(tmp_path)

    # Session A: simulated run -> upload real MP4 -> switch back & forth
    session_a = AppTest.from_file(APP_PATH, default_timeout=60).run()
    sim_run_id = session_a.session_state["run"]
    assert any(f"Run ID: `{sim_run_id}`" in w.value and "SIMULATED" in w.value for w in session_a.warning)

    uploader = [w for w in session_a.sidebar if w.type == "file_uploader"][0]
    uploader.set_value(("meva_clip.mp4", mp4_bytes, "video/mp4")).run()
    analyse_btn = [b for b in session_a.sidebar.button if b.key == "analyse_clip"][0]
    analyse_btn.click().run()

    real_run_id = session_a.session_state["run"]
    assert real_run_id != sim_run_id
    assert any(
        f"Run ID: `{real_run_id}`" in i.value and "ACTIVE RUN: REAL VIDEO" in i.value and "meva_clip.mp4" in i.value
        for i in session_a.info
    )

    # Ask an analyst question in real run context
    session_a.text_input(key=f"q_{real_run_id}").set_value("Was anyone loitering?")
    form_btns = [b for b in session_a.button if b.label == "Ask"]
    form_btns[0].click().run()
    assert len(session_a.session_state["chats_by_run"][real_run_id]) == 1

    # Switch back to simulated run via sidebar run selector
    selector = [s for s in session_a.sidebar.selectbox if s.key == "active_run_selector"][0]
    selector.set_value(sim_run_id).run()
    assert session_a.session_state["run"] == sim_run_id
    assert any(f"Run ID: `{sim_run_id}`" in w.value and "SIMULATED" in w.value for w in session_a.warning)
    # Chat history from real run must NOT leak into simulated run
    assert session_a.session_state["chats_by_run"][sim_run_id] == []

    # Separate sessions use separate repository connections while preserving history in the same DB.
    runs_before_b = len(session_a.session_state["repo"].list_runs())
    session_b = AppTest.from_file(APP_PATH, default_timeout=30).run()
    assert session_b.session_state["repo"] is not session_a.session_state["repo"]
    assert len(session_b.session_state["repo"].list_runs()) == runs_before_b + 1
    assert session_b.session_state["run"] != real_run_id
