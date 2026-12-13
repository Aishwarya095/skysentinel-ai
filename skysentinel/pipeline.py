"""Frames in -> telemetry sync -> rules -> database. One processing run per call."""
import hashlib
import json
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2

from . import config
from .events.engine import Engine
from .telemetry import simulator, sync

UTC = timezone.utc
TITLES = {"loitering": "Person loitering", "restricted_vehicle": "Vehicle in restricted zone",
          "night_presence": "Night-time presence", "repeat_visit": "Probable repeat vehicle visit"}


def local_tz(cfg):
    return datetime.fromisoformat("2000-01-01T00:00:00" + cfg["settings"]["timezone"]).tzinfo


def run(repo, frames, cfg, video: dict, start: datetime, sample_interval: float, image_dir=None,
        model="simulated", weights=None, describer=None, telemetry=None, progress=None,
        telemetry_provenance: str | None = None, dataset_source: str | None = None,
        source_duration_s: float | None = None, calibration: dict | None = None,
        deduplicate: bool = False) -> int:
    """`start` is the wall-clock time of video second 0 (timezone-aware)."""
    tz = local_tz(cfg)
    version = config.rule_version(cfg)
    run_type = video.get("kind", "simulated")
    if telemetry is None:
        tel_provenance = "simulated_hovering_drone"
    elif len(telemetry) == 0:
        tel_provenance = "none"
    else:
        tel_provenance = telemetry_provenance or "external_provided"
    if deduplicate:
        existing_run = repo.find_completed_run(
            video.get("checksum"), model, version, tel_provenance, video.get("duration_s", 0.0)
        )
        if existing_run is not None:
            return existing_run
    with getattr(repo, "lock", nullcontext()):
        video_id = repo.get_or_create_video(video) if hasattr(repo, "get_or_create_video") else repo.insert("videos", **video)
        run_id = repo.insert("processing_runs", video_id=video_id, started_at=datetime.now(UTC).isoformat(),
                             status="running", run_type=run_type, dataset_source=dataset_source,
                             source_duration_s=source_duration_s,
                             calibration_json=json.dumps(calibration) if calibration else None,
                             code_version="1.0.0", model=model,
                             weights_sha256=hashlib.sha256(Path(weights).read_bytes()).hexdigest()
                             if weights and Path(weights).exists() else None,
                             tracker="bytetrack" if model != "simulated" else "scripted", rule_version=version,
                             config_json=json.dumps(cfg), telemetry_seed=cfg["settings"]["telemetry"]["seed"],
                             telemetry_provenance=tel_provenance)
        zone_ids = {z["name"]: repo.insert("security_zones", video_id=video_id, run_id=run_id, name=z["name"],
                                           type=z["type"], points_json=json.dumps(z["points"]), config_version=version)
                    for z in cfg["zones"]["zones"]}
        repo.db.commit()
        try:
            _process(repo, run_id, zone_ids, frames, cfg, video, start, tz, sample_interval, image_dir,
                     describer, telemetry, progress, tel_provenance)
        except Exception as e:
            repo.db.rollback()
            repo.update("processing_runs", run_id, status="failed", error=f"{type(e).__name__}: {e}",
                        finished_at=datetime.now(UTC).isoformat())
            repo.db.commit()
            raise
        return run_id


def _process(repo, run_id, zone_ids, frames, cfg, video, start, tz, interval, image_dir, describer,
             telemetry, progress, tel_provenance="simulated_hovering_drone"):
    tcfg = cfg["settings"]["telemetry"]
    samples = telemetry if telemetry is not None else simulator.generate(video["duration_s"], tcfg)
    tel_source = "simulated" if telemetry is None else ("airlock" if tel_provenance == "airlock_uav_telemetry" else "provided")
    is_sim_tel = 1 if telemetry is None else 0
    utc = lambda seconds: (start + timedelta(seconds=seconds)).astimezone(UTC).isoformat()
    tel_ids = [repo.insert("telemetry", run_id=run_id, time_utc=utc(s["t"]),
                           **{"is_simulated": is_sim_tel, "source": tel_source, **s}) for s in samples]
    engine, tracks, matches, open_events = Engine(cfg, interval), {}, [], []
    described, seen_tracks = 0, set()
    if image_dir:
        Path(image_dir).mkdir(parents=True, exist_ok=True)

    for frame in frames:
        m = sync.match(samples, frame.video_time, tcfg["method"], tcfg["tolerance_ms"], tcfg["offset_ms"])
        matches.append(m)
        when = start + timedelta(seconds=frame.video_time)
        path = None
        if image_dir and frame.image is not None:
            h, w = frame.image.shape[:2]
            path = str(Path(image_dir) / f"{frame.number:06d}.jpg")
            cv2.imwrite(path, cv2.resize(frame.image, (640, round(h * 640 / w))), [cv2.IMWRITE_JPEG_QUALITY, 75])
        suppression_reason = None
        if not frame.stable:
            threshold = float(cfg["settings"]["video"]["max_camera_shift"])
            if frame.camera_shift is not None:
                suppression_reason = (
                    f"Camera motion suspected (estimated shift {frame.camera_shift:.3%}; "
                    f"configured threshold {threshold:.3%}); image-space zone rules paused for this frame."
                )
            else:
                suppression_reason = (
                    "Camera stability check flagged this frame; image-space zone rules paused "
                    "because camera motion cannot be ruled out."
                )
        frame_id = repo.insert("frames", run_id=run_id, number=frame.number, video_time=frame.video_time,
                               event_time=utc(frame.video_time), image_path=path,
                               telemetry_id=None if m["a"] is None else tel_ids[m["a"]],
                               telemetry_id_next=None if m["b"] is None else tel_ids[m["b"]],
                               sync_status=m["status"], sync_gap_ms=m["gap_ms"], camera_stable=int(frame.stable),
                               camera_shift=frame.camera_shift, zone_suppression_reason=suppression_reason)
        keys = []
        for o in frame.observations:
            if o.track_id not in tracks:
                tracks[o.track_id] = repo.insert("tracks", run_id=run_id, tracker_id=o.track_id, **{"class": o.cls},
                                                 first_seen=utc(frame.video_time))
            repo.update("tracks", tracks[o.track_id], last_seen=utc(frame.video_time))
            keys.append(repo.insert("detections", run_id=run_id, frame_id=frame_id, track_id=tracks[o.track_id],
                                    **{"class": o.cls}, confidence=o.confidence,
                                    x1=o.box[0], y1=o.box[1], x2=o.box[2], y2=o.box[3]))

        events = engine.update(frame.video_time, when.astimezone(tz), frame.observations, keys, frame.stable)
        for e in events:
            eid = repo.insert("events", run_id=run_id, rule_id=e["rule"], zone_id=zone_ids.get(e["zone"]),
                              track_id=tracks[e["track"]], start_time=utc(e["start"]), end_time=utc(e["end"]),
                              certainty=e["certainty"], severity=e["severity"], reason=e["reason"])
            for role, key in e["evidence"]:
                repo.insert("event_evidence", event_id=eid, detection_id=key, run_id=run_id, role=role)
            open_events.append((eid, e))
            if e["severity"] != "Info":
                local = when.astimezone(tz)
                repo.insert("alerts", run_id=run_id, event_id=eid, severity=e["severity"],
                            message=f"{TITLES[e['rule']]} at {e['zone']}, {local:%H:%M:%S}.",
                            dedup_key=f"{e['rule']}|{e['zone']}|{e['track']}|{e['start']:.2f}")

        fresh = {o.track_id for o in frame.observations} - seen_tracks
        seen_tracks |= fresh
        if describer and frame.image is not None and (fresh or events) and described < cfg["settings"]["vlm"]["max_keyframes"]:
            result = describer.describe(frame.image)
            described += 1
            if result:
                text, concerns = result
                repo.update("frames", frame_id, description=text, description_source=describer.model)
                for concern in concerns if keys else []:
                    exists = repo.rows("SELECT 1 FROM alerts WHERE run_id=? AND dedup_key=?", (run_id, f"vlm|{concern}"))
                    if exists:
                        continue
                    eid = repo.insert("events", run_id=run_id, rule_id="model_observation", start_time=utc(frame.video_time),
                                      end_time=utc(frame.video_time), certainty="unverified", severity="Review",
                                      reason=f"Vision model reported {concern}. Please check the frame.")
                    repo.insert("event_evidence", event_id=eid, detection_id=keys[0], run_id=run_id, role="frame")
                    repo.insert("alerts", run_id=run_id, event_id=eid, severity="Review",
                                message=f"Unverified: {concern} reported by the vision model.", dedup_key=f"vlm|{concern}")
        if progress:
            progress(frame.video_time)

    for eid, e in open_events:
        repo.update("events", eid, end_time=utc(e["end"]))
    for tracker_id, row in tracks.items():
        repo.update("tracks", row, colour=engine.tracks[tracker_id].colour if tracker_id in engine.tracks else None)
    repo.update("processing_runs", run_id, status="completed", finished_at=datetime.now(UTC).isoformat(),
                sync_quality=json.dumps(sync.quality(matches)))
    repo.db.commit()
