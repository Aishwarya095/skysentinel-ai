import json
import tempfile
from datetime import datetime, time
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

SEVERITY_COLOR = {"High": "red", "Medium": "orange", "Review": "violet", "Low": "blue"}
CLASSES = ["person", "car", "truck", "bus", "motorcycle", "bicycle"]


def build_csv_exports(repo, tools, run):
    detections = repo.rows(
        "SELECT f.number AS frame_number, f.event_time, f.video_time, t.tracker_id, d.class, d.confidence, "
        "d.x1, d.y1, d.x2, d.y2 FROM detections d JOIN frames f ON f.id=d.frame_id AND f.run_id=d.run_id "
        "JOIN tracks t ON t.id=d.track_id AND t.run_id=d.run_id WHERE d.run_id=? ORDER BY f.number, t.tracker_id",
        (run,),
    )
    rows = {"detections": detections, "tracks": tools.get_tracks(), "alerts": tools.get_alerts()}
    return {name: pd.DataFrame(data).to_csv(index=False) for name, data in rows.items()}


def render(repo, run, tools, info, cfg, video_path=None):
    alerts = tools.get_alerts()
    summary = repo.rows("SELECT text FROM summaries WHERE run_id=? ORDER BY id DESC LIMIT 1", (run,))
    summary_text = summary[0]["text"] if summary else tools.summarize()
    with st.container(border=True):
        st.caption("RUN SUMMARY")
        st.markdown(f"**Summary:** {summary_text}")
    frames = repo.rows(
        "SELECT id, number, video_time, event_time, image_path, description, description_source, "
        "sync_status, camera_stable, camera_shift, zone_suppression_reason FROM frames WHERE run_id=? ORDER BY video_time",
        (run,),
    )
    c = st.columns(4, gap="small")
    c[0].metric("Frames analysed", len(frames), icon=":material/movie:", border=True)
    c[1].metric("Object tracks", sum(r["tracks"] for r in tools.objects()),
                icon=":material/track_changes:", border=True)
    c[2].metric("Alerts", len(alerts), icon=":material/notifications_active:", border=True)
    c[3].metric("High severity", sum(a["severity"] == "High" for a in alerts),
                icon=":material/priority_high:", border=True)
    is_airlock = info.get("telemetry_provenance") == "airlock_uav_telemetry"
    if is_airlock:
        st.caption(
            "**Real AirLock+ UAV footage and telemetry** · Detections are in image coordinates; "
            "UAV GPS trajectory is in the Telemetry tab (object GPS unavailable without camera pose)."
        )
    elif frames and not all(f["camera_stable"] for f in frames):
        moving = sum(not f["camera_stable"] for f in frames)
        shifts = [f["camera_shift"] for f in frames if f.get("camera_shift") is not None]
        max_shift_note = f" (max shift {max(shifts):.1%} of frame width)" if shifts else ""
        st.caption(
            f"Camera motion detected in {moving} of {len(frames)} sampled frame(s){max_shift_note}; "
            "static image-space zone rules were paused on moving frames."
        )

    tabs = st.tabs(["Alerts", "Frames", "Timeline", "Tracks", "Telemetry", "Search", "Run"])
    with tabs[0]:
        st.subheader("Alert review", icon=":material/notifications_active:")
        st.caption("Review recorded events, their evidence, and alert status for this run.")
        rules = [r["rule_id"] for r in repo.rows(
            "SELECT DISTINCT e.rule_id FROM alerts a JOIN events e ON e.id=a.event_id AND e.run_id=a.run_id "
            "WHERE a.run_id=? ORDER BY e.rule_id", (run,)
        )]
        with st.container(border=True):
            alert_filters = st.columns(3, gap="medium")
            severity_filter = alert_filters[0].selectbox("Severity", ["any", "High", "Medium", "Low", "Review"],
                                                           key=f"alert-severity-{run}")
            rule_filter = alert_filters[1].selectbox("Alert type", ["any"] + rules, key=f"alert-rule-{run}")
            status_filter = alert_filters[2].selectbox("Status", ["any", "open", "acknowledged", "resolved"],
                                                        key=f"alert-status-{run}")
            time_filters = st.columns(2, gap="medium")
            from_time = time_filters[0].time_input("From time", value=None, key=f"alert-from-{run}")
            to_time = time_filters[1].time_input("To time", value=None, key=f"alert-to-{run}")
        visible_alerts = tools.get_alerts(
            severity=None if severity_filter == "any" else severity_filter,
            rule=None if rule_filter == "any" else rule_filter,
            status=None if status_filter == "any" else status_filter,
            start=from_time.strftime("%H:%M") if from_time else None,
            end=to_time.strftime("%H:%M") if to_time else None,
        )
        st.caption(f"{len(visible_alerts)} matching alert(s) in Run #{run}.")
        if not visible_alerts:
            st.success("No alerts.")
        for a in visible_alerts:
            with st.container(border=True):
                st.badge(f"{a['severity']} severity", color=SEVERITY_COLOR[a["severity"]],
                         icon=":material/notifications_active:")
                st.markdown(f"**{a['status'].title()}** · {a['message']}")
                st.caption(f"Why: {a['reason']} ({a['certainty']})")
                st.caption(f"Recommended: {tools.recommend_for_alert(a)}")
                if a["acknowledged_at"]:
                    st.caption(f"Acknowledged at {a['acknowledged_at']}")
                if a["resolved_at"]:
                    st.caption(f"Resolved at {a['resolved_at']}")
                if a["status"] == "open" and st.button(
                    "Acknowledge", key=f"ack-{run}-{a['id']}", icon=":material/done:"):
                    repo.transition_alert(a["id"], run, "acknowledged")
                    repo.db.commit()
                    st.rerun()
                if a["status"] in {"open", "acknowledged"} and st.button(
                    "Resolve", key=f"resolve-{run}-{a['id']}", icon=":material/check_circle:"):
                    repo.transition_alert(a["id"], run, "resolved")
                    repo.db.commit()
                    st.rerun()
                if st.toggle("Show evidence", key=f"ev{run}-{a['id']}"):
                    trace = repo.trace(a["id"], run_id=run)
                    st.dataframe(pd.DataFrame(trace).drop(columns=["image_path", "message"]), hide_index=True,
                                 alt=f"Evidence records for alert {a['id']} in run {run}.")
                    shots = [t for t in trace if t["image_path"] and Path(t["image_path"]).exists()]
                    for col, t in zip(st.columns(3), shots[-3:]):
                        col.image(t["image_path"], caption=f"{t['role']} · frame {t['frame_id']}",
                                  alt=f"{t['role']} evidence frame {t['frame_id']} for alert {a['id']}.")
    with tabs[1]:
        st.subheader("Frame review", icon=":material/video_library:")
        st.caption("Compare the source frame with detected objects, tracker IDs, and zone overlays.")
        if video_path and Path(video_path).exists():
            st.video(str(video_path), alt=f"Original uploaded video for run {run}.")
        if frames:
            det_counts = {
                r["id"]: r["cnt"]
                for r in repo.rows(
                    "SELECT f.id, COUNT(d.id) AS cnt FROM frames f "
                    "LEFT JOIN detections d ON d.frame_id=f.id AND d.run_id=f.run_id "
                    "WHERE f.run_id=? GROUP BY f.id",
                    (run,),
                )
            }
            det_positions = [idx for idx, row in enumerate(frames, start=1) if det_counts.get(row["id"], 0) > 0]
            nav_left, nav_right = st.columns([2, 1])
            if det_positions:
                det_ids = [frames[pos - 1]["id"] for pos in det_positions]
                preview_ids = ", ".join(str(fid) for fid in det_ids[:8]) + ("…" if len(det_ids) > 8 else "")
                nav_left.caption(
                    f"{len(frames)} sampled frame(s) · {len(det_positions)} frame(s) with detections "
                    f"(Frame IDs: {preview_ids})"
                )
                slider_key = f"fr{run}"
                if nav_right.button("Jump to next detection frame", key=f"jump-det-{run}", width="stretch"):
                    cur = st.session_state.get(slider_key, min(len(frames), len(frames) // 2 + 1))
                    next_pos = next((pos for pos in det_positions if pos > cur), det_positions[0])
                    st.session_state[slider_key] = next_pos
            else:
                nav_left.caption(f"{len(frames)} sampled frame(s) · 0 detections recorded in this run.")
            i = st.slider("Sampled frame", 1, len(frames), min(len(frames), len(frames) // 2 + 1), key=f"fr{run}")
            f = frames[i - 1]
            frame_view = st.segmented_control(
                "Frame view", ["Annotated", "Original"], default="Annotated",
                key=f"frame-view-{run}", width="content")
            is_airlock = info.get("telemetry_provenance") == "airlock_uav_telemetry"
            show_zones = not is_airlock
            left, right = st.columns([2, 1])
            if f["image_path"] and Path(f["image_path"]).exists():
                boxes = repo.rows(
                    "SELECT d.*, t.tracker_id FROM detections d JOIN tracks t ON t.id=d.track_id "
                    "WHERE d.frame_id=? AND d.run_id=? AND t.run_id=? ORDER BY d.id",
                    (f["id"], run, run),
                )
                display_image = (
                    _annotate(f["image_path"], boxes, cfg, show_zones=show_zones)
                    if frame_view == "Annotated"
                    else f["image_path"]
                )
                left.image(
                    display_image,
                    caption=(
                        f"Frame ID {f['id']} (#{f['number']}) · t = {f['video_time']:.2f} s · "
                        f"{tools.clock(f['event_time'])} · {frame_view.lower()}"
                    ),
                    alt=f"{frame_view} video frame {f['number']} with tracked detections.",
                )
                if boxes:
                    right.dataframe(
                        pd.DataFrame(boxes, columns=["tracker_id", "class", "confidence"]),
                        hide_index=True,
                        alt=f"Object classes, confidence scores, and tracker IDs for frame {f['number']}.",
                    )
                else:
                    right.info("No objects detected in this frame.")
            shift_txt = f" · shift {f['camera_shift']:.1%}" if f.get("camera_shift") is not None else ""
            right.caption(
                f"Run #{run} · Frame ID {f['id']} (source #{f['number']}) · t = {f['video_time']:.2f} s · "
                f"{tools.clock(f['event_time'])} · telemetry {f['sync_status']}{shift_txt}"
            )
            if is_airlock:
                right.caption("Fixed security-zone overlays hidden for moving UAV footage.")
            if info.get("telemetry_provenance") == "airlock_uav_telemetry":
                frame_tel = tools.get_frame_details(f["id"])
                if frame_tel and frame_tel.get("drone_lat") is not None:
                    right.caption(
                        f"Real Drone GPS: `{frame_tel['drone_lat']:.6f}, {frame_tel['drone_lon']:.6f}` · "
                        f"Alt: `{frame_tel['drone_altitude_m']:.1f} m` · Object GPS: unavailable"
                    )
            if f["zone_suppression_reason"]:
                right.caption(f["zone_suppression_reason"])
            if f["description"]:
                right.info(f"{f['description']}\n\n_Model-generated by {f['description_source']}_")
    with tabs[2]:
        st.subheader("Event timeline", icon=":material/timeline:")
        st.caption("Recorded events and sampled object detections across the active run.")
        rows = tools.get_events()
        if rows:
            df = pd.DataFrame(rows)
            df["start"] = pd.to_datetime(df["start_time"], format="ISO8601")
            df["end"] = pd.to_datetime(df["end_time"], format="ISO8601") + pd.Timedelta(seconds=2)
            df["event"] = df["rule_id"].str.replace("_", " ")
            tz = tools.tz
            df["start"], df["end"] = df["start"].dt.tz_convert(tz), df["end"].dt.tz_convert(tz)
            fig = px.timeline(
                df, x_start="start", x_end="end", y="event", color="severity",
                hover_data=["class", "colour", "certainty"],
                color_discrete_map={
                    "High": "#e5484d", "Medium": "#f5a623", "Low": "#4c9aff",
                    "Info": "#8b95a5", "Review": "#9b6dff",
                },
            )
            st.plotly_chart(fig, width="stretch", alt="Timeline of recorded events by start and end time.")
        counts = repo.rows(
            "SELECT f.video_time AS seconds, d.class, COUNT(*) AS objects FROM detections d "
            "JOIN frames f ON f.id=d.frame_id AND f.run_id=d.run_id WHERE d.run_id=? GROUP BY 1,2",
            (run,),
        )
        if counts:
            st.plotly_chart(
                px.scatter(pd.DataFrame(counts), x="seconds", y="objects", color="class",
                           title="Objects in view over time"),
                width="stretch",
                alt="Sampled object detection counts over video time, split by class.",
            )
    with tabs[3]:
        st.subheader("Tracked objects", icon=":material/track_changes:")
        st.caption("Tracker IDs are temporary labels within a processing run, not real-world identities.")
        rows = tools.get_tracks()
        if rows:
            display = [
                {
                    "tracker_id": r["tracker_id"],
                    "class": r["class_name"],
                    "colour": r["colour"],
                    "first_seen": r["first_seen_clock"],
                    "last_seen": r["last_seen_clock"],
                    "duration_s": r["duration_s"],
                    "detections": r["observation_count"],
                }
                for r in rows
            ]
            st.dataframe(pd.DataFrame(display), hide_index=True, width="stretch",
                         alt="Tracked objects with class, estimated colour, first and last seen, and observation count.")
            selected_tracker = st.selectbox("Track history", [r["tracker_id"] for r in rows],
                                            key=f"track-history-{run}")
            history = tools.get_track_history(selected_tracker)
            if history:
                st.caption(
                    f"Track #{history['tracker_id']} is a per-run tracker label · "
                    f"{history['observation_count']} observations · {history['observed_duration_s']:.1f}s "
                    f"observed span · gap tolerance {history['gap_tolerance_s']:.1f}s"
                )
                if history["last_bbox"]:
                    st.json({
                        "last_seen": history["last_seen"],
                        "last_bbox_normalized": history["last_bbox"],
                        "tracking_gaps": history["tracking_gaps"],
                        "entry_timestamps": history["entry_timestamps"],
                        "exit_timestamps": history["exit_timestamps"],
                    })
                if history["zone_occupancy"]:
                    st.dataframe(pd.DataFrame(history["zone_occupancy"]), hide_index=True, width="stretch",
                                 alt=f"Recorded zone occupancy for tracker {history['tracker_id']}.")
                if history["events"]:
                    event_rows = [{k: e[k] for k in ("event_id", "rule_id", "severity", "certainty",
                                                       "start_time", "reason", "zone")}
                                  | {"evidence_frame_ids": sorted({row["frame_id"] for row in e["evidence_frames"]})}
                                  for e in history["events"]]
                    st.dataframe(pd.DataFrame(event_rows), hide_index=True, width="stretch",
                                 alt=f"Recorded event evidence for tracker {history['tracker_id']}.")
                observations = history["observations"][-100:]
                st.caption(f"Showing the most recent {len(observations)} observed sample(s) with evidence frame IDs.")
                st.dataframe(pd.DataFrame([
                    {"frame_id": o["frame_id"], "event_time": o["event_time"], "confidence": o["confidence"],
                     "bbox": [o[k] for k in ("x1", "y1", "x2", "y2")], "observed_zones": o["observed_zones"]}
                    for o in observations
                ]), hide_index=True, width="stretch",
                    alt=f"Recent detection observations for tracker {history['tracker_id']}.")
        else:
            st.info("No tracks recorded in this run.")
        st.caption("Tracker IDs are per run, not real identities. Zone occupancy is derived from sampled detections; colour is an estimate from pixels.")
    with tabs[4]:
        st.subheader("Telemetry provenance", icon=":material/sensors:")
        tel_data = tools.get_telemetry()
        quality = tel_data["sync_quality"]
        if tel_data["provenance"] == "airlock_uav_telemetry":
            st.info(
                "**Real AirLock+ UAV footage and telemetry** (`AirLock-WACV2026`). "
                "Latitude, longitude, and altitude below are real drone GPS measurements from the synchronized CSV. "
                "**Detected objects do not have verified GPS coordinates because camera pose / geospatial projection is not available.**"
            )
            cal = tel_data.get("calibration") or cfg.get("calibration")
            if cal:
                k = cal.get("camera_matrix") or [[None, None, None], [None, None, None]]
                st.caption(
                    f"Camera calibration (`dji_air2s_1080p.yaml`): `{cal.get('camera_name')}` "
                    f"{cal.get('image_width')}×{cal.get('image_height')} (`{cal.get('distortion_model')}`), "
                    f"fx={k[0][0]:.2f}, fy={k[1][1]:.2f}, cx={k[0][2]:.2f}, cy={k[1][2]:.2f} · "
                    "Intrinsics only (extrinsics/pose unavailable)."
                )
        elif tel_data["provenance"] == "external_provided" or not tel_data["is_simulated"]:
            st.info(
                f"**Telemetry provenance:** `{tel_data['provenance']}` — "
                "External telemetry supplied with this processing run."
            )
        elif tel_data["sample_count"] == 0:
            st.info(
                f"**Telemetry provenance:** `{tel_data['provenance']}` — "
                "No telemetry samples were recorded for this processing run."
            )
        else:
            st.info(
                f"**Telemetry provenance:** `{tel_data['provenance']}` — "
                "SIMULATED hovering-drone telemetry generated synthetically (`telemetry/simulator.py`). "
                "Not extracted from video metadata or real aircraft GPS, and never inferred from detections."
            )
        if quality:
            st.dataframe(pd.DataFrame([quality]), hide_index=True,
                         alt="Timestamp synchronization quality for telemetry samples.")
        tel = pd.DataFrame(tel_data["samples"])
        if not tel.empty:
            if not tel_data["is_simulated"]:
                mcol = st.columns(3, gap="small")
                mcol[0].metric("Start drone GPS", f"{tel.iloc[0]['lat']:.5f}, {tel.iloc[0]['lon']:.5f}", border=True)
                mcol[1].metric("End drone GPS", f"{tel.iloc[-1]['lat']:.5f}, {tel.iloc[-1]['lon']:.5f}", border=True)
                mcol[2].metric("Altitude range (m)", f"{tel['altitude_m'].min():.1f} – {tel['altitude_m'].max():.1f}", border=True)
                map_fig = px.line_map(
                    tel,
                    lat="lat",
                    lon="lon",
                    hover_data={"t": ":.2f", "altitude_m": ":.1f"},
                    zoom=14,
                    height=380,
                    title="Drone GPS Trajectory (Real UAV Telemetry)",
                )
                map_fig.update_layout(map_style="open-street-map", margin=dict(l=0, r=0, t=40, b=0))
                st.plotly_chart(map_fig, width="stretch", alt="Real UAV GPS trajectory on map.")
            alt_title = "Altitude (m) [Simulated]" if tel_data["is_simulated"] else "Drone Altitude (m) [Real AirLock+ Telemetry]"
            st.plotly_chart(
                px.line(tel, x="t", y="altitude_m", title=alt_title),
                width="stretch",
                alt="Drone altitude across the video timeline.",
            )
            st.dataframe(
                tel[["t", "lat", "lon", "altitude_m", "heading_deg", "speed_mps", "source", "is_simulated"]],
                hide_index=True,
                width="stretch",
                height=220,
                alt="Telemetry samples with timestamp, position, altitude, heading, speed, and provenance.",
            )
    with tabs[5]:
        st.subheader("Search recorded frames", icon=":material/search:")
        st.caption("Filter records in the selected run. Empty results mean no matching records were stored.")
        tracker_ids = [r["tracker_id"] for r in repo.rows(
            "SELECT DISTINCT tracker_id FROM tracks WHERE run_id=? ORDER BY tracker_id", (run,)
        )]
        f = st.columns(4)
        obj = f[0].selectbox("Object", ["any"] + CLASSES, key=f"search_obj_{run}")
        tracker = f[1].selectbox("Tracker ID", ["any"] + tracker_ids, key=f"search_tracker_{run}")
        zone = f[2].selectbox("Zone with an event", ["any"] + [z["name"] for z in cfg["zones"]["zones"]],
                              key=f"search_zone_{run}")
        dates = f[3].date_input("Date range", value=(), key=f"search_dates_{run}")
        g = st.columns(4)
        start = g[0].time_input("From time", value=None, step=60, key=f"search_from_{run}")
        end = g[1].time_input("To time", value=None, step=60, key=f"search_to_{run}")
        colour = g[2].text_input("Colour", key=f"search_colour_{run}")
        exact_timestamp = g[3].text_input("Exact timestamp (ISO 8601)", key=f"search_timestamp_{run}")
        h = st.columns(2)
        page_size = h[0].number_input("Page size", min_value=1, max_value=500, value=100, step=1,
                                      key=f"search_limit_{run}")
        offset = h[1].number_input("Result offset", min_value=0, value=0, step=100, key=f"search_offset_{run}")
        start_at = end_at = None
        if dates and len(dates) == 2:
            start_at = datetime.combine(dates[0], start or time.min).replace(tzinfo=tools.tz).isoformat()
            end_at = datetime.combine(dates[1], end or time.max).replace(tzinfo=tools.tz).isoformat()
        hits = tools.search_frames(
            None if obj == "any" else obj,
            colour.lower().strip() or None,
            None if zone == "any" else zone,
            start.strftime("%H:%M") if start else None,
            end.strftime("%H:%M") if end else None,
            tracker_id=None if tracker == "any" else tracker,
            timestamp=exact_timestamp.strip() or None,
            start_at=start_at,
            end_at=end_at,
            limit=page_size,
            offset=offset,
        )
        st.caption(f"{len(hits)} frame(s) in this page for Run #{run}. Clock-only time filters wrap past midnight.")
        st.dataframe(pd.DataFrame(hits, columns=["frame_id", "event_time", "video_time", "objects", "sync_status",
                                                 "zone_suppression_reason"]), hide_index=True, width="stretch",
                     alt=f"Search results for recorded frames in run {run}.")
        if hits:
            selected_id = st.selectbox("Retrieve frame details", [r["frame_id"] for r in hits],
                                       key=f"search_frame_detail_{run}")
            details = tools.get_frame_details(selected_id)
            if details:
                st.caption(f"Frame #{details['number']} · {tools.clock(details['event_time'])} · "
                           f"telemetry sync: {details['sync_status']}")
                if details.get("description"):
                    st.info(f"{details['description']}\n\n_Model-generated by {details['description_source']}_")
                if details["detections"]:
                    st.dataframe(pd.DataFrame(details["detections"]), hide_index=True, width="stretch",
                                 alt=f"Recorded detections in frame {details['number']}.")
                else:
                    st.info("No detections were recorded in this frame.")
                if details["events"]:
                    st.dataframe(pd.DataFrame(details["events"]), hide_index=True, width="stretch",
                                 alt=f"Recorded events linked to frame {details['number']}.")
    with tabs[6]:
        st.subheader("Run details and exports", icon=":material/fact_check:")
        st.json({
            "run_id": run,
            "run_type": info.get("run_type", info["kind"]),
            "video": info["video"],
            "kind": info["kind"],
            "licence": info.get("licence"),
            "attribution": info.get("attribution"),
            "status": info["status"],
            "model": info["model"],
            "tracker": info["tracker"],
            "rule_version": info["rule_version"],
            "telemetry_provenance": info.get("telemetry_provenance"),
            "weights_sha256": info["weights_sha256"],
            "started_at": info["started_at"],
            "finished_at": info["finished_at"],
        })
        st.subheader("Processing history", icon=":material/history:")
        history_rows = repo.list_runs()
        st.caption("Run records are persisted in SQLite; select a run from the sidebar to inspect its data.")
        st.dataframe(pd.DataFrame([
            {key: row.get(key) for key in (
                "run_id", "run_type", "status", "video", "frame_count", "track_count", "alert_count",
                "started_at", "finished_at",
            )}
            for row in history_rows
        ]), hide_index=True, width="stretch", alt="Recorded processing runs and their status and counts.")
        exports = build_csv_exports(repo, tools, run)
        cols = st.columns(3)
        for col, label in zip(cols, ("detections", "tracks", "alerts")):
            col.download_button(f"Download {label} CSV", exports[label],
                                file_name=f"run_{run}_{label}.csv", mime="text/csv", key=f"csv-{label}-{run}",
                                icon=":material/download:")
        if frames and any(f["image_path"] and Path(f["image_path"]).exists() for f in frames):
            if st.button("Prepare annotated video export", key=f"video-export-{run}",
                         icon=":material/video_file:"):
                import cv2
                paths = [f["image_path"] for f in frames if f["image_path"] and Path(f["image_path"]).exists()]
                export_dir = Path("data/processed")
                export_dir.mkdir(parents=True, exist_ok=True)
                fd = tempfile.NamedTemporaryFile(suffix=".mp4", dir=export_dir, delete=False)
                fd.close()
                first = cv2.imread(paths[0])
                h, w = first.shape[:2]
                fps = float(cfg["settings"]["video"]["sample_fps"])
                writer = cv2.VideoWriter(fd.name, cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
                show_zones = info.get("telemetry_provenance") != "airlock_uav_telemetry"
                for frame_row in frames:
                    path = frame_row["image_path"]
                    if not path or not Path(path).exists():
                        continue
                    boxes = repo.rows("SELECT d.*, t.tracker_id FROM detections d JOIN tracks t ON t.id=d.track_id "
                                      "WHERE d.frame_id=? AND d.run_id=? AND t.run_id=?", (frame_row["id"], run, run))
                    rgb = _annotate(path, boxes, cfg, show_zones=show_zones)
                    writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                writer.release()
                st.session_state[f"annotated-export-{run}"] = Path(fd.name).read_bytes()
                Path(fd.name).unlink(missing_ok=True)
            data = st.session_state.get(f"annotated-export-{run}")
            if data:
                st.download_button("Download annotated MP4", data, file_name=f"run_{run}_annotated.mp4",
                                   mime="video/mp4", key=f"download-video-{run}", icon=":material/download:")


def _annotate(path, boxes, cfg, show_zones: bool = True):
    import cv2
    import numpy as np
    img = cv2.imread(path)
    h, w = img.shape[:2]
    if show_zones:
        px_ = lambda pts: (np.array(pts) * [w, h]).astype(int)
        for z in cfg["zones"]["zones"]:
            if z["type"] != "protected":
                pts = px_(z["points"])
                cv2.polylines(img, [pts], True, (0, 200, 255), 1)
                cv2.putText(img, z["name"], tuple(int(v) for v in pts[0] + [3, 14]), 0, 0.45, (0, 200, 255), 1)
        a, b = px_(cfg["zones"]["gate_line"]["points"])
        cv2.line(img, tuple(int(v) for v in a), tuple(int(v) for v in b), (255, 0, 255), 2)
    for d in boxes:
        x1 = max(0, min(w - 1, round(float(d["x1"]) * w)))
        y1 = max(0, min(h - 1, round(float(d["y1"]) * h)))
        x2 = max(0, min(w - 1, round(float(d["x2"]) * w)))
        y2 = max(0, min(h - 1, round(float(d["y2"]) * h)))
        label = f"{d['class']} #{d['tracker_id']} {d['confidence']:.2f}"
        (tw, th), baseline = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.46, 1)
        ly = y1 - th - baseline - 5 if y1 >= th + baseline + 7 else min(h - th - baseline - 4, y1 + 2)
        lx = max(0, min(w - tw - 6, x1))
        cv2.rectangle(img, (lx, ly), (lx + tw + 6, ly + th + baseline + 4), (0, 120, 30), -1)
        cv2.putText(img, label, (lx + 3, ly + th + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (255, 255, 255), 1, cv2.LINE_AA)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 60), 2)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
