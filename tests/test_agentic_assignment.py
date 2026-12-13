"""Assignment-facing analyst and database integration checks."""
import pytest

from skysentinel import config, pipeline, runners
from skysentinel.agent import agent
from skysentinel.agent.tools import Tools
from skysentinel.models import Frame, Observation
from skysentinel.pipeline import local_tz
from skysentinel.storage.repository import Repository


@pytest.fixture(scope="module")
def recorded_run():
    cfg = config.load()
    repo = Repository()
    run = runners.run_scenario(repo, cfg, clock="23:30:00", duration=180)
    return cfg, repo, run, Tools(repo, run, local_tz(cfg))


def test_assignment_questions_are_grounded_in_the_active_run(recorded_run):
    _, repo, run, tools = recorded_run
    count = tools.count_object_observations(object="person")
    answer_count = agent.answer(tools, "How many people were detected?")
    assert f"**{count['total_detections']}** detection observation(s)" in answer_count

    earliest = tools.get_first_observation(object="person")
    answer_first = agent.answer(tools, "When was the first person observed?")
    assert earliest is not None
    assert earliest["event_time"] in answer_first and f"frame #{earliest['frame_id']}" in answer_first

    vehicle_counts = tools.count_object_observations(object="vehicle")
    answer_vehicles = agent.answer(tools, "Were any vehicles detected?")
    assert f"**{vehicle_counts['total_detections']}** detection observation(s)" in answer_vehicles

    restricted = tools.get_events(rule="restricted_vehicle")
    answer_restricted = agent.answer(tools, "Did anyone enter the restricted zone?")
    assert ("No record" in answer_restricted) if not restricted else f"Event #{restricted[0]['id']}" in answer_restricted

    loitering = tools.get_events(rule="loitering")
    answer_loitering = agent.answer(tools, "Was there any loitering?")
    assert ("No record" in answer_loitering) if not loitering else "loitering" in answer_loitering

    scoped_events = tools.get_events(start="23:30", end="23:59")
    answer_range = agent.answer(tools, "What happened from 23:30 to 23:59?")
    assert ("No record" in answer_range) if not scoped_events else f"{len(scoped_events)} event(s)" in answer_range

    alerts = tools.get_alerts()
    answer_alerts = agent.answer(tools, "Which security alerts were generated?")
    if alerts:
        assert f"Alert #{alerts[0]['id']}" in answer_alerts
        assert alerts[0]["start_time"] in answer_alerts
        assert alerts[0]["evidence_frames"] in answer_alerts
    else:
        assert "0 alert(s)" in answer_alerts

    summary = agent.answer(tools, "Summarize the surveillance activity")
    assert "Run #" + str(run) in summary
    assert "telemetry provenance" in summary
    assert "\n" not in summary and summary.endswith(".")

    run_summary = tools.get_processing_run_summary()
    answer_run_summary = agent.answer(tools, "Show the processing run summary")
    assert run_summary["run_id"] == run and "status: completed" in answer_run_summary
    assert run_summary["counts"]["total_detections"] > 0
    assert "telemetry" in answer_run_summary and "sync quality" in answer_run_summary

    telemetry = agent.answer(tools, "What is the telemetry synchronization status?")
    assert "SIMULATED" in telemetry and "Sync quality" in telemetry

    evidence_event = repo.rows("SELECT id FROM events WHERE run_id=? ORDER BY id LIMIT 1", (run,))[0]["id"]
    event_frames = tools.get_event_frames(evidence_event)
    evidence_answer = agent.answer(tools, f"Show evidence frames for event #{evidence_event}")
    assert event_frames and f"frame #{event_frames[0]['frame_id']}" in evidence_answer

    detection = repo.rows(
        "SELECT f.id AS frame_id FROM frames f JOIN detections d ON d.frame_id=f.id AND d.run_id=f.run_id "
        "WHERE f.run_id=? ORDER BY f.event_time LIMIT 1", (run,),
    )[0]
    detail = tools.get_frame_details(detection["frame_id"])
    detail_answer = agent.answer(tools, f"Show details for frame #{detection['frame_id']}")
    assert detail and detail["detections"]
    assert f"database frame ID {detection['frame_id']}" in detail_answer
    assert detail["event_time"] in detail_answer


def test_follow_up_questions_keep_the_selected_track_context(recorded_run):
    _, _, _, tools = recorded_run
    context = {}
    listed = agent.answer(tools, "Show all tracked cars.", context=context)
    assert "| Tracker ID | Class |" in listed
    longest = agent.answer(tools, "Which one lasted the longest?", context=context)
    assert "lasted the longest" in longest
    tracker_id = context["tracker_id"]
    first_seen = agent.answer(tools, "When was it first observed?", context=context)
    history = tools.get_track_history(tracker_id)
    assert history and history["first_seen"] in first_seen
    assert f"Track #{tracker_id}" in first_seen


def test_camera_motion_answer_comes_from_saved_frame_flags():
    cfg = config.load()
    repo = Repository()
    obs = Observation(9, "person", .9, (.18, .68, .22, .82))
    frames = [Frame(0, 0.0, [obs], stable=True), Frame(1, 1.0, [obs], stable=False, camera_shift=.05)]
    run = pipeline.run(
        repo,
        frames,
        cfg,
        {"name": "camera motion fixture", "kind": "simulated", "duration_s": 1.0},
        runners.start_at(cfg, "12:00:00"),
        1.0,
        telemetry=[],
    )
    tools = Tools(repo, run, local_tz(cfg))
    answer = agent.answer(tools, "Why was zone monitoring paused?")
    assert "Camera movement was detected in 1 of 2 sampled frame(s)" in answer
    assert "Static image-space zone rules were paused" in answer
    assert "SIMULATED" in answer


def test_editable_zone_geometry_is_validated_and_snapshotted():
    from skysentinel.config import validate_zone_config

    zones = config.load()["zones"]
    assert validate_zone_config(zones) == zones
    bad_coordinates = {**zones, "zones": [dict(zones["zones"][0], points=[[1.2, .2], [.2, .2], [.3, .3]])]}
    with pytest.raises(ValueError, match="0 to 1"):
        validate_zone_config(bad_coordinates)
    duplicate = {**zones, "zones": zones["zones"] + [dict(zones["zones"][0])]}
    with pytest.raises(ValueError, match="unique"):
        validate_zone_config(duplicate)


def test_end_to_end_records_search_evidence_alert_and_summary_after_reconnect(tmp_path):
    cfg = config.load()
    db_path = tmp_path / "assignment-e2e.db"
    repo = Repository(str(db_path))
    run = runners.run_scenario(repo, cfg, clock="23:30:00", duration=180)
    tools = Tools(repo, run, local_tz(cfg))

    frame = tools.search_frames(object="truck", limit=1)[0]
    details = tools.get_frame_details(frame["frame_id"])
    assert details and any(row["class"] == "truck" for row in details["detections"])

    event = tools.get_events(rule="loitering")[0]
    evidence = tools.get_event_frames(event["id"])
    assert evidence and all(row["frame_id"] for row in evidence)
    alert = tools.get_alerts()[0]
    repo.transition_alert(alert["id"], run, "acknowledged", "2026-12-13T01:00:00+00:00")
    repo.db.commit()
    repo.transition_alert(alert["id"], run, "resolved", "2026-12-13T01:01:00+00:00")
    repo.db.commit()
    summary_text = tools.summarize()
    assert summary_text.endswith(".") and "loitering" in summary_text
    repo.close()

    reconnected = Repository(str(db_path))
    reloaded_tools = Tools(reconnected, run, local_tz(cfg))
    persisted = next(row for row in reloaded_tools.get_alerts(status="resolved") if row["id"] == alert["id"])
    assert persisted["acknowledged_at"] == "2026-12-13T01:00:00+00:00"
    assert persisted["resolved_at"] == "2026-12-13T01:01:00+00:00"
    assert persisted["evidence_frames"]
    assert "**" in agent.answer(reloaded_tools, "How many truck detections were recorded?")
    assert reloaded_tools.get_processing_run_summary()["run_id"] == run
    assert reloaded_tools.summarize() == summary_text
    reconnected.close()


def test_tool_failure_returns_no_ungrounded_answer(recorded_run, monkeypatch):
    _, _, _, tools = recorded_run

    def fail(*args, **kwargs):
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(tools, "get_telemetry", fail)
    reply = agent.answer(tools, "What is the GPS telemetry provenance?")
    assert "could not retrieve a grounded answer" in reply
    assert "database unavailable" not in reply


def test_truck_events_query_filters_to_trucks_only(recorded_run):
    _, _, _, tools = recorded_run
    reply = agent.answer(tools, "Show all truck events.")
    assert "truck" in reply.lower()
    assert "loitering" not in reply.lower()
    assert "restricted vehicle" not in reply.lower()


def test_describer_and_gemini_router_normalization(recorded_run, monkeypatch):
    import requests as req
    from skysentinel.vision.describer import Describer

    _, _, _, tools = recorded_run
    model = Describer(key="  test-key-123  ")
    assert model.key == "test-key-123"

    class _Resp:
        def __init__(self, payload):
            self._payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return {"candidates": [{"content": {"parts": [{"text": self._payload}]}}]}

    monkeypatch.setattr(
        req,
        "post",
        lambda *a, **kw: _Resp('```json\n{"tool": "get_alerts", "args": {"severity": "high", "start": "23:30:00", "end": "23:59:00"}}\n```'),
    )
    reply = agent.answer(tools, "Which high alerts fired?", model=model)
    assert "alert(s)" in reply and "High" in reply

    monkeypatch.setattr(
        req,
        "post",
        lambda *a, **kw: _Resp('{"tool": "count_object_observations", "args": {"object": "trucks"}}'),
    )
    counts_reply = agent.answer(tools, "How many trucks were seen?", model=model)
    assert "truck:" in counts_reply

    def _fail_post(*a, **kw):
        raise ValueError("bad response")

    monkeypatch.setattr(req, "post", _fail_post)
    import numpy as np
    assert model.describe(np.zeros((20, 20, 3), np.uint8)) is None
    assert model.errors == 1 and model.last_error == "ValueError: bad response"

    # Transient 503 retries and falls back cleanly when primary model is busy
    calls = []

    def _retry_then_succeed(url, *a, **kw):
        calls.append(url)
        if len(calls) <= 2:
            resp = req.Response()
            resp.status_code = 503
            raise req.HTTPError("503 busy", response=resp)
        return _Resp('{"description": "A steady courtyard.", "concerns": []}')

    monkeypatch.setattr(req, "post", _retry_then_succeed)
    monkeypatch.setattr("skysentinel.vision.describer.time.sleep", lambda *_: None)
    described = model.describe(np.zeros((20, 20, 3), np.uint8))
    assert described == ("A steady courtyard.", [])
    assert len(calls) == 3 and "gemini-3.1-flash-lite" in calls[-1]


def test_ui_telemetry_tab_has_no_dataset_hardcoding(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest
    from pathlib import Path

    monkeypatch.setenv("SKYSENTINEL_DB_PATH", str(tmp_path / "sentinel.db"))
    monkeypatch.setenv("SKYSENTINEL_MEDIA_DIR", str(tmp_path / "media"))
    app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=60).run()
    assert not any("MEVA" in block.value for block in app.info)
    assert any("Recommended:" in cap.value for cap in app.caption)


def test_recommendations_are_grounded_in_run_alerts(recorded_run):
    _, _, run, tools = recorded_run
    reply = agent.answer(tools, "What do you recommend?")
    assert f"Recommendations for Run #{run}" in reply
    assert "Alert #" in reply
    assert "evidence frames" in reply.lower()
