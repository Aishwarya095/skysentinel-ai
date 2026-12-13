import sqlite3
from datetime import datetime

import cv2
import numpy as np
import pytest

from skysentinel import config, runners
from skysentinel.agent import agent
from skysentinel.agent.tools import Tools
from skysentinel.events.engine import Engine, is_night, side_of
from skysentinel.ingest import video
from skysentinel.models import Frame, Observation
from skysentinel.pipeline import local_tz
from skysentinel.storage.repository import Repository
from skysentinel.telemetry import sync
from skysentinel.vision import scenario
from skysentinel.vision.describer import Describer


@pytest.fixture(scope="module")
def night():
    cfg = config.load()
    repo = Repository()
    run = runners.run_scenario(repo, cfg)
    return repo, run, Tools(repo, run, local_tz(cfg))


def person(tid=1, x=0.2, y=0.8):
    return Observation(tid, "person", 0.9, (x - .02, y - .1, x + .02, y))


def feed(times, obs=person, stable=lambda t: True, clock="12:00:00", overrides=None):
    cfg = config.load(overrides)
    engine = Engine(cfg, 1.0)
    start = datetime.fromisoformat(f"2026-12-12T{clock}+05:30")
    events = []
    for i, t in enumerate(times):
        events += engine.update(t, start, [obs()], [i], stable(t))
    return [e["rule"] for e in events]


def test_loitering_fires_at_threshold_not_before():
    assert "loitering" not in feed(range(30))
    assert feed(range(31)).count("loitering") == 1


def test_loitering_uses_time_not_frame_count():
    assert "loitering" not in feed([0, 1, 2] * 20)


def test_short_tracking_gap_is_bridged_long_gap_resets():
    assert "loitering" in feed([t for t in range(36) if t not in (10, 11)])
    assert "loitering" not in feed([t for t in range(45) if not 20 <= t < 26])


def test_mostly_unseen_track_does_not_loiter():
    assert "loitering" not in feed(range(0, 40, 3))


def test_camera_motion_pauses_zone_rules():
    assert "loitering" not in feed(range(45), stable=lambda t: t != 20)


def test_person_gate_entry_is_emitted_from_confirmed_crossing():
    cfg = config.load()
    engine = Engine(cfg, 1.0)
    when = datetime.fromisoformat("2026-12-12T12:00:00+05:30")
    events = []
    for t, x in enumerate((.20, .20, .70, .70)):
        events.extend(engine.update(t, when, [person(x=x, y=.80)], [t + 1], True))
    entries = [event for event in events if event["rule"] == "entry" and event["cls"] == "person"]
    assert len(entries) == 1
    assert entries[0]["certainty"] == "observed"
    assert [role for role, _ in entries[0]["evidence"]] == ["start", "trigger"]


def test_restricted_vehicle_and_not_for_people():
    car = lambda: Observation(2, "car", .9, (.75, .2, .85, .35))
    assert "restricted_vehicle" in feed(range(5), car)
    assert "restricted_vehicle" not in feed(range(5), lambda: person(x=.8, y=.35))


def test_night_wraps_midnight():
    at = lambda s: is_night(datetime.fromisoformat(f"2026-12-12T{s}:00"), "22:00", "06:00")
    assert at("23:00") and at("00:30") and not at("06:00") and not at("12:00")
    assert "night_presence" in feed(range(5), clock="00:00:00")
    assert "night_presence" not in feed(range(5))


def test_line_side_ignores_points_beyond_the_segment():
    line = [[.45, .5], [.45, 1.0]]
    assert side_of((.6, .8), line) == 1 and side_of((.2, .8), line) == -1 and side_of((.6, .2), line) == 0


def test_scenario_events_match_script(night):
    repo, run, _ = night
    rows = repo.rows("SELECT e.rule_id, t.class, COUNT(*) n FROM events e JOIN tracks t ON t.id=e.track_id "
                     "WHERE e.rule_id != 'night_presence' GROUP BY 1,2")
    assert {(r["rule_id"], r["class"]): r["n"] for r in rows} == scenario.EXPECTED


def test_repeat_visit_is_only_probable(night):
    assert [e["certainty"] for e in night[2].get_events(rule="repeat_visit")] == ["probable"]


def test_alerts_are_unique_and_traceable(night):
    repo, run, tools = night
    keys = repo.rows("SELECT dedup_key FROM alerts")
    assert len(keys) == len({k["dedup_key"] for k in keys})
    for a in tools.get_alerts():
        trace = repo.trace(a["id"])
        assert trace and all(t["run_id"] == run and t["rule_version"].startswith("1.0+") and t["video"] for t in trace)


def test_alert_acknowledgement_is_persisted_and_queryable(night):
    repo, _, tools = night
    alerts = tools.get_alerts()
    assert alerts
    alert_id = alerts[0]["id"]
    assert alerts[0]["status"] == "open"
    acknowledged = repo.transition_alert(alert_id, tools.run_id, "acknowledged",
                                        when="2026-12-13T00:00:00+00:00")
    repo.db.commit()
    assert acknowledged["status"] == "acknowledged"
    assert next(a for a in tools.get_alerts() if a["id"] == alert_id)["acknowledged_at"] == "2026-12-13T00:00:00+00:00"
    resolved = repo.transition_alert(alert_id, tools.run_id, "resolved", when="2026-12-13T00:01:00+00:00")
    repo.db.commit()
    assert resolved["status"] == "resolved" and resolved["resolved_at"] == "2026-12-13T00:01:00+00:00"
    with pytest.raises(ValueError, match="terminal"):
        repo.transition_alert(alert_id, tools.run_id, "acknowledged")


def test_alert_lifecycle_survives_repository_reconnection(tmp_path):
    cfg = config.load()
    db_path = tmp_path / "alerts.db"
    repo = Repository(str(db_path))
    run = runners.run_scenario(repo, cfg)
    alert = repo.rows("SELECT id, severity FROM alerts WHERE run_id=? ORDER BY id LIMIT 1", (run,))[0]
    alert_id = alert["id"]
    repo.transition_alert(alert_id, run, "acknowledged", "2026-12-13T00:00:00+00:00")
    repo.db.commit()
    repo.close()

    repo = Repository(str(db_path))
    tools = Tools(repo, run, local_tz(cfg))
    stored = next(a for a in tools.get_alerts(status="acknowledged") if a["id"] == alert_id)
    assert stored["acknowledged_at"] == "2026-12-13T00:00:00+00:00"
    assert not tools.get_alerts(status="resolved")
    repo.transition_alert(alert_id, run, "resolved", "2026-12-13T00:01:00+00:00")
    repo.db.commit()
    repo.close()

    repo = Repository(str(db_path))
    resolved = next(a for a in Tools(repo, run, local_tz(cfg)).get_alerts(status="resolved") if a["id"] == alert_id)
    assert resolved["resolved_at"] == "2026-12-13T00:01:00+00:00"
    repo.close()


def test_frame_search_supports_tracker_timestamps_and_pagination(night):
    repo, run, tools = night
    indexed = repo.rows("SELECT id, event_time FROM frames WHERE run_id=? ORDER BY event_time, id LIMIT 2", (run,))
    assert len(indexed) == 2
    exact = tools.search_frames(timestamp=indexed[0]["event_time"])
    assert [row["frame_id"] for row in exact] == [indexed[0]["id"]]
    bounded = tools.search_frames(start_at=indexed[0]["event_time"], end_at=indexed[1]["event_time"], limit=10)
    assert [row["frame_id"] for row in bounded] == [row["id"] for row in indexed]

    track = repo.rows("SELECT tracker_id FROM tracks WHERE run_id=? ORDER BY tracker_id LIMIT 1", (run,))[0]
    by_tracker = tools.search_frames(tracker_id=track["tracker_id"], limit=3)
    assert 0 < len(by_tracker) <= 3
    assert all(f"#{track['tracker_id']}" in row["objects"] for row in by_tracker)

    page0 = tools.search_frames(limit=1, offset=0)
    page1 = tools.search_frames(limit=1, offset=1)
    assert len(page0) == len(page1) == 1
    assert page0[0]["frame_id"] != page1[0]["frame_id"]


def test_frame_detail_and_event_evidence_queries_are_run_scoped(night):
    repo, run, tools = night
    frame = repo.rows(
        "SELECT f.id FROM frames f JOIN detections d ON d.frame_id=f.id AND d.run_id=f.run_id "
        "WHERE f.run_id=? ORDER BY f.event_time LIMIT 1", (run,)
    )[0]
    detail = tools.get_frame_details(frame["id"])
    assert detail["run_id"] == run and detail["detections"]
    assert all("tracker_id" in det and "confidence" in det for det in detail["detections"])

    event = repo.rows("SELECT id FROM events WHERE run_id=? ORDER BY id LIMIT 1", (run,))[0]
    evidence = tools.get_event_frames(event["id"])
    assert evidence and all(row["frame_id"] for row in evidence)
    assert tools.get_frame_details(frame["id"] + 100000) is None


def test_track_history_contains_zone_events_last_box_and_evidence(night):
    repo, run, tools = night
    history = tools.get_track_history(1)
    assert history and history["run_id"] == run
    assert history["class"] == "truck"
    assert history["observation_count"] == repo.rows(
        "SELECT COUNT(*) n FROM detections d JOIN tracks t ON t.id=d.track_id "
        "WHERE d.run_id=? AND t.tracker_id=1", (run,)
    )[0]["n"]
    assert history["last_bbox"] == {key: history["observations"][-1][key] for key in ("x1", "y1", "x2", "y2")}
    assert any(zone["zone"] == "main gate" for zone in history["zone_occupancy"])
    assert history["entry_timestamps"] and history["exit_timestamps"]
    assert all(event["evidence_frames"] for event in history["events"])
    assert "per processing run" in history["identity_note"]


def test_track_history_uses_saved_gap_tolerance():
    from skysentinel import pipeline

    cfg = config.load({"settings.tracking.gap_tolerance_s": 2.0})
    observations = [Observation(7, "car", .9, (.48, .30, .55, .40))]
    frames = [Frame(0, 0.0, observations), Frame(1, 1.0, []), Frame(4, 4.0, observations)]
    repo = Repository()
    run = pipeline.run(repo, frames, cfg, {"name": "gap fixture", "kind": "simulated", "duration_s": 5},
                       runners.start_at(cfg, "12:00:00"), 1.0, telemetry=[])
    history = Tools(repo, run, local_tz(cfg)).get_track_history(7)
    assert history["gap_tolerance_s"] == 2.0
    assert history["tracking_gaps"] == [{
        "from_frame_id": history["observations"][0]["frame_id"],
        "to_frame_id": history["observations"][1]["frame_id"],
        "from_time": history["observations"][0]["event_time"],
        "to_time": history["observations"][1]["event_time"],
        "gap_s": 4.0,
    }]


def test_pipeline_persists_camera_motion_zone_suppression_reason():
    from skysentinel import pipeline

    cfg, repo = config.load(), Repository()
    observed = person(x=.20, y=.80)
    frames = [Frame(0, 0.0, [observed], stable=True),
              Frame(1, 31.0, [observed], stable=False, camera_shift=.05)]
    run = pipeline.run(repo, frames, cfg, {"name": "camera suppression fixture", "kind": "simulated", "duration_s": 31},
                       runners.start_at(cfg, "12:00:00"), 1.0, telemetry=[])
    suppressed = repo.rows("SELECT camera_stable, camera_shift, zone_suppression_reason FROM frames "
                            "WHERE run_id=? ORDER BY number DESC LIMIT 1", (run,))[0]
    assert suppressed["camera_stable"] == 0 and suppressed["camera_shift"] == .05
    assert "camera motion suspected" in suppressed["zone_suppression_reason"].lower()
    assert "1.000%" in suppressed["zone_suppression_reason"]
    assert repo.rows("SELECT COUNT(*) n FROM events WHERE run_id=?", (run,))[0]["n"] == 0


def test_evidence_cannot_cross_runs():
    cfg, repo = config.load(), Repository()
    a, b = runners.run_scenario(repo, cfg), runners.run_scenario(repo, cfg)
    event = repo.rows("SELECT id FROM events WHERE run_id=? LIMIT 1", (a,))[0]["id"]
    det = repo.rows("SELECT id FROM detections WHERE run_id=? LIMIT 1", (b,))[0]["id"]
    with pytest.raises(sqlite3.IntegrityError):
        repo.insert("event_evidence", event_id=event, detection_id=det, run_id=a, role="x")


def sample(t):
    return {"t": t, "lat": 1.0, "lon": 2.0, "altitude_m": 30 + t, "heading_deg": 359 if t == 0 else 1, "speed_mps": 0}


def test_sync_statuses():
    s = [sample(0), sample(1)]
    assert sync.match(s, 0.4)["status"] == "matched"
    assert sync.match(s, 3.0)["status"] == "missing"
    assert sync.match([], 0)["status"] == "missing"
    mid = sync.match(s, 0.5, "interpolate", 600)
    assert mid["status"] == "interpolated" and mid["values"]["altitude_m"] == 30.5
    assert mid["values"]["heading_deg"] % 360 == pytest.approx(0)          # through north, not south
    assert sync.match(s, 0.0, offset_ms=1000)["a"] == 1


def test_missing_telemetry_still_raises_alerts():
    from skysentinel import pipeline
    cfg, repo = config.load(), Repository()
    meta = {"name": "x", "kind": "simulated", "duration_s": 180}
    run = pipeline.run(repo, scenario.frames(images=False), cfg, meta, runners.start_at(cfg), 0.5, telemetry=[])
    assert repo.rows("SELECT COUNT(*) n FROM alerts")[0]["n"] > 0
    assert repo.rows("SELECT DISTINCT sync_status s FROM frames") == [{"s": "missing"}]


def test_queries_and_grounding(night):
    tools = night[2]
    assert "2 observed entries" in agent.answer(tools, "How many times did the blue truck enter?")
    assert "loitering" in agent.answer(tools, "Were any people loitering near the gate?")
    assert "alert(s)" in agent.answer(tools, "Were there any nighttime security alerts?")
    assert "blue truck" in agent.answer(tools, "What objects were detected in the video?")
    assert "frame(s) contain truck" in agent.answer(tools, "Show all detected trucks")
    assert "No record" in agent.answer(tools, "What happened between 10 AM and 12 PM?")
    assert "No record" in agent.answer(tools, "Show all buses")
    assert agent.answer(tools, "Summarize the surveillance activity").startswith("From 23:30:00")


def test_model_failure_falls_back_to_offline_router(night, monkeypatch):
    model = Describer(key="x")
    monkeypatch.setattr(model, "call", lambda parts: (_ for _ in ()).throw(ValueError("quota")))
    assert "observed entries" in agent.answer(night[2], "How many times did the blue truck enter?", model)
    assert model.describe(np.zeros((10, 10, 3), np.uint8)) is None and model.errors == 1


def test_vision_model_concern_is_review_only(monkeypatch):
    from skysentinel import pipeline
    cfg, repo = config.load(), Repository()
    model = Describer(key="x")
    monkeypatch.setattr(model, "call", lambda parts: {"description": "d", "concerns": ["fire or smoke", "invented"]})
    meta = {"name": "x", "kind": "simulated", "duration_s": 40}
    pipeline.run(repo, scenario.frames(duration=40), cfg, meta, runners.start_at(cfg, "12:00:00"), 0.5, describer=model)
    rows = repo.rows("SELECT severity, message FROM alerts WHERE message LIKE 'Unverified%'")
    assert rows == [{"severity": "Review", "message": "Unverified: fire or smoke reported by the vision model."}]


def test_video_loading_and_timestamps(tmp_path):
    path = tmp_path / "v.avi"
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (320, 240))
    for _ in range(30):
        out.write(np.zeros((240, 320, 3), np.uint8))
    out.release()
    assert video.metadata(path)["duration_s"] == 3.0
    assert [(n, t) for n, t, _ in video.sample(path, 5)][:3] == [(0, 0.0), (2, 0.2), (4, 0.4)]


def test_corrupted_video(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"nope")
    with pytest.raises(video.VideoError):
        video.metadata(bad)


def test_failed_run_is_recorded():
    from skysentinel import pipeline

    def broken():
        yield from scenario.frames(duration=2, images=False)
        raise RuntimeError("decoder died")

    cfg, repo = config.load(), Repository()
    with pytest.raises(RuntimeError):
        pipeline.run(repo, broken(), cfg, {"name": "x", "kind": "simulated", "duration_s": 2},
                     runners.start_at(cfg), 0.5)
    assert repo.rows("SELECT status FROM processing_runs") == [{"status": "failed"}]
    assert repo.rows("SELECT COUNT(*) n FROM frames")[0]["n"] == 0


def test_stability_detects_motion_and_tolerates_plain_scenes():
    rng = np.random.default_rng(0)
    big = cv2.resize(rng.integers(0, 255, (60, 90, 3), np.uint8), (900, 600), interpolation=cv2.INTER_NEAREST)
    s = video.Stability(0.01)
    assert s.stable(big[100:460, 100:740]) and not s.stable(big[100:460, 140:780])
    plain = video.Stability(0.01)
    blank = np.full((360, 640, 3), 90, np.uint8)
    assert plain.stable(blank) and plain.stable(blank)


def test_summary_leads_with_the_most_specific_alert(night):
    text = night[2].summarize()
    assert "Person loitering" in text and "\n" not in text
