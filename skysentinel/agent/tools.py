"""The agent's tools. Each one is a parameterised query strictly scoped to one processing run."""
import json
from datetime import datetime, timezone
from statistics import median

VEHICLES = ("car", "truck", "bus", "motorcycle")


def _class_filter(column: str, obj: str | None) -> tuple[str, list]:
    if not obj:
        return "", []
    if obj == "vehicle":
        marks = ",".join("?" * len(VEHICLES))
        return f" AND {column} IN ({marks})", list(VEHICLES)
    return f" AND {column}=?", [obj]


class Tools:
    def __init__(self, repo, run_id: int, tz):
        self.repo, self.run_id, self.tz = repo, run_id, tz

    def clock(self, iso: str) -> str:
        return datetime.fromisoformat(iso).astimezone(self.tz).strftime("%H:%M:%S")

    def _in_window(self, rows, field, start, end):
        if not (start and end):
            return rows
        out = []
        for r in rows:
            c = self.clock(r[field])[:5]
            if (start <= c < end) if start <= end else (c >= start or c < end):
                out.append(r)
        return out

    @staticmethod
    def _utc_timestamp(value):
        if value is None:
            return None
        stamp = datetime.fromisoformat(value[:-1] + "+00:00" if value.endswith("Z") else value)
        if stamp.tzinfo is None:
            raise ValueError("Timestamp filters must include a timezone, for example +00:00 or Z.")
        return stamp.astimezone(timezone.utc).isoformat()

    def _sample_interval(self) -> float | None:
        times = [r["video_time"] for r in self.repo.rows(
            "SELECT video_time FROM frames WHERE run_id=? ORDER BY video_time", (self.run_id,)
        )]
        diffs = [b - a for a, b in zip(times, times[1:]) if b > a]
        return float(median(diffs)) if diffs else None

    def _track_gap_tolerance(self) -> float:
        run = self.repo.get_run(self.run_id) or {}
        cfg = json.loads(run["config_json"]) if run.get("config_json") else {}
        tracking = cfg.get("settings", {}).get("tracking", {})
        if "gap_tolerance_s" in tracking:
            return max(0.0, float(tracking["gap_tolerance_s"]))
        rule_gaps = [float(rule["max_gap_s"]) for rule in cfg.get("rules", {}).values()
                     if isinstance(rule, dict) and "max_gap_s" in rule]
        return max(rule_gaps, default=3.0)

    def get_tracks(self, object=None, colour=None, start=None, end=None, sort_by=None, limit=None) -> list[dict]:
        """Return unique tracked objects for this run with duration, frame IDs and observed sampling gaps."""
        sql = (
            "SELECT t.id AS track_db_id, t.tracker_id, t.class AS class_name, t.class, t.colour, "
            "t.first_seen, t.last_seen, COUNT(d.id) AS observation_count, "
            "MIN(f.video_time) AS first_video_time, MAX(f.video_time) AS last_video_time, "
            "GROUP_CONCAT(f.id) AS frame_ids_csv, GROUP_CONCAT(f.video_time) AS video_times_csv "
            "FROM tracks t "
            "JOIN detections d ON d.track_id=t.id AND d.run_id=t.run_id "
            "JOIN frames f ON f.id=d.frame_id AND f.run_id=t.run_id "
            "WHERE t.run_id=?"
        )
        args: list = [self.run_id]
        clause, cargs = _class_filter("t.class", object)
        sql += clause
        args.extend(cargs)
        if colour:
            sql += " AND t.colour=?"
            args.append(colour)
        rows = self.repo.rows(sql + " GROUP BY t.id ORDER BY t.tracker_id", args)
        rows = self._in_window(rows, "first_seen", start, end)

        gap_tolerance = self._track_gap_tolerance()
        out = []
        for r in rows:
            frame_ids = sorted({int(x) for x in (r.pop("frame_ids_csv") or "").split(",") if x})
            vtimes = sorted(float(x) for x in (r.pop("video_times_csv") or "").split(",") if x)
            gaps = [round(b - a, 2) for a, b in zip(vtimes, vtimes[1:])
                    if (b - a) > gap_tolerance]
            duration = round(max(0.0, (r["last_video_time"] or 0.0) - (r["first_video_time"] or 0.0)), 2)
            out.append({
                **r,
                "first_seen_clock": self.clock(r["first_seen"]),
                "last_seen_clock": self.clock(r["last_seen"]),
                "duration_s": duration,
                "frame_ids": frame_ids,
                "gap_count": len(gaps),
                "max_gap_s": max(gaps) if gaps else 0.0,
                "gap_tolerance_s": gap_tolerance,
                "gaps_recorded": True,
            })
        if sort_by == "duration":
            out.sort(key=lambda r: (-r["duration_s"], -r["observation_count"], r["tracker_id"]))
        if limit:
            out = out[:int(limit)]
        return out

    def get_track_history(self, tracker_id: int) -> dict | None:
        """Return observations and event/zone history for one per-run ByteTrack ID.

        Zone occupancy is reconstructed from observed detection footpoints and saved run polygons;
        its span is a sample interval, not proof of uninterrupted physical presence.
        """
        tracks = self.repo.rows(
            "SELECT id AS track_db_id, tracker_id, class, colour, first_seen, last_seen FROM tracks "
            "WHERE run_id=? AND tracker_id=?",
            (self.run_id, int(tracker_id)),
        )
        if not tracks:
            return None
        track = tracks[0]
        observations = self.repo.rows(
            "SELECT d.id AS detection_id, f.id AS frame_id, f.number AS frame_number, f.event_time, "
            "f.video_time, d.class, d.confidence, d.x1, d.y1, d.x2, d.y2 "
            "FROM detections d JOIN frames f ON f.id=d.frame_id AND f.run_id=d.run_id "
            "WHERE d.run_id=? AND d.track_id=? ORDER BY f.video_time, f.id",
            (self.run_id, track["track_db_id"]),
        )
        zones = self.repo.rows(
            "SELECT name, type, points_json FROM security_zones WHERE run_id=? ORDER BY id",
            (self.run_id,),
        )
        from ..events.engine import inside
        import json as _json
        polygons = [(z["name"], _json.loads(z["points_json"])) for z in zones]
        zone_samples: dict[str, list[dict]] = {name: [] for name, _ in polygons}
        for item in observations:
            foot = ((item["x1"] + item["x2"]) / 2, item["y2"])
            item["observed_zones"] = []
            for name, polygon in polygons:
                if inside(foot, polygon):
                    item["observed_zones"].append(name)
                    zone_samples[name].append(item)

        tolerance = self._track_gap_tolerance()
        gaps = [{"from_frame_id": a["frame_id"], "to_frame_id": b["frame_id"],
                 "from_time": a["event_time"], "to_time": b["event_time"],
                 "gap_s": round(b["video_time"] - a["video_time"], 3)}
                for a, b in zip(observations, observations[1:])
                if b["video_time"] - a["video_time"] > tolerance]
        occupancy = []
        for name, samples in zone_samples.items():
            if samples:
                occupancy.append({
                    "zone": name,
                    "observed_samples": len(samples),
                    "first_observed_at": samples[0]["event_time"],
                    "last_observed_at": samples[-1]["event_time"],
                    "observed_span_s": round(samples[-1]["video_time"] - samples[0]["video_time"], 3),
                    "frame_ids": [sample["frame_id"] for sample in samples],
                })

        events = self.repo.rows(
            "SELECT e.id AS event_id, e.rule_id, e.severity, e.certainty, e.start_time, e.end_time, "
            "e.reason, z.name AS zone FROM events e LEFT JOIN security_zones z ON z.id=e.zone_id "
            "WHERE e.run_id=? AND e.track_id=? ORDER BY e.start_time, e.id",
            (self.run_id, track["track_db_id"]),
        )
        for event in events:
            event["evidence_frames"] = self.get_event_frames(event["event_id"])
        last_bbox = None
        if observations:
            latest = observations[-1]
            last_bbox = {key: latest[key] for key in ("x1", "y1", "x2", "y2")}
        return {
            "run_id": self.run_id,
            "tracker_id": track["tracker_id"],
            "class": track["class"],
            "colour": track["colour"],
            "first_seen": track["first_seen"],
            "last_seen": track["last_seen"],
            "observation_count": len(observations),
            "observed_duration_s": round(max(0.0, observations[-1]["video_time"] - observations[0]["video_time"]), 3)
            if observations else 0.0,
            "last_bbox": last_bbox,
            "gap_tolerance_s": tolerance,
            "tracking_gaps": gaps,
            "zone_occupancy": occupancy,
            "entry_timestamps": [e["start_time"] for e in events if e["rule_id"] == "entry"],
            "exit_timestamps": [e["start_time"] for e in events if e["rule_id"] == "exit"],
            "events": events,
            "observations": observations,
            "identity_note": "Tracker IDs are per processing run and do not establish persistent real-world identity.",
        }

    def count_detections(self, object=None, colour=None, start=None, end=None) -> dict:
        """Distinguish total detections, unique frames with detections, and unique tracked objects."""
        sql = (
            "SELECT d.id AS det_id, d.frame_id, d.track_id, d.class AS class_name, f.event_time "
            "FROM detections d "
            "JOIN frames f ON f.id=d.frame_id AND f.run_id=d.run_id "
            "JOIN tracks t ON t.id=d.track_id AND t.run_id=d.run_id "
            "WHERE d.run_id=?"
        )
        args: list = [self.run_id]
        clause, cargs = _class_filter("d.class", object)
        sql += clause
        args.extend(cargs)
        if colour:
            sql += " AND t.colour=?"
            args.append(colour)
        rows = self._in_window(self.repo.rows(sql, args), "event_time", start, end)

        by_class_sets: dict[str, dict] = {}
        frames_all, tracks_all = set(), set()
        for r in rows:
            frames_all.add(r["frame_id"])
            tracks_all.add(r["track_id"])
            bucket = by_class_sets.setdefault(
                r["class_name"], {"detections": 0, "frames": set(), "tracks": set()}
            )
            bucket["detections"] += 1
            bucket["frames"].add(r["frame_id"])
            bucket["tracks"].add(r["track_id"])

        by_class = [
            {
                "class_name": cls,
                "total_detections": b["detections"],
                "unique_frames": len(b["frames"]),
                "unique_tracks": len(b["tracks"]),
            }
            for cls, b in sorted(by_class_sets.items())
        ]
        return {
            "total_detections": len(rows),
            "unique_frames": len(frames_all),
            "unique_tracks": len(tracks_all),
            "by_class": by_class,
        }

    def count_object_observations(self, object=None, colour=None, start=None, end=None) -> dict:
        """Count persisted detection observations, frames, and unique run-local tracks."""
        return self.count_detections(object=object, colour=colour, start=start, end=end)

    def get_first_observation(self, object=None, colour=None, start=None, end=None) -> dict | None:
        """Return the earliest persisted detection observation matching the query."""
        sql = (
            "SELECT f.id AS frame_id, f.number AS frame_number, f.event_time, f.video_time, "
            "d.id AS detection_id, d.class, d.confidence, d.x1, d.y1, d.x2, d.y2, "
            "t.tracker_id, t.colour FROM detections d "
            "JOIN frames f ON f.id=d.frame_id AND f.run_id=d.run_id "
            "JOIN tracks t ON t.id=d.track_id AND t.run_id=d.run_id WHERE d.run_id=?"
        )
        args: list = [self.run_id]
        clause, cargs = _class_filter("d.class", object)
        sql += clause
        args.extend(cargs)
        if colour:
            sql += " AND t.colour=?"
            args.append(colour)
        rows = self._in_window(
            self.repo.rows(sql + " ORDER BY f.event_time, f.video_time, f.id, d.id", args),
            "event_time", start, end,
        )
        return rows[0] if rows else None

    def search_frames(self, object=None, colour=None, zone=None, start=None, end=None, frame_id=None, rule=None,
                      tracker_id=None, timestamp=None, start_at=None, end_at=None, limit=100, offset=0):
        """Search indexed frames in this run using object, tracker, clock, or absolute ISO timestamps.

        Timestamp filters must be timezone-aware. Results are ordered by event time, paginated,
        and capped at 500 rows per call. Clock-only `start`/`end` retain overnight-wrap behavior.
        """
        sql = (
            "SELECT f.id AS frame_id, f.event_time, f.video_time, f.image_path, f.sync_status, "
            "f.zone_suppression_reason, "
            "GROUP_CONCAT(COALESCE(t.colour||' ','')||d.class||' #'||t.tracker_id, ', ') AS objects "
            "FROM frames f "
            "LEFT JOIN detections d ON d.frame_id=f.id AND d.run_id=f.run_id "
            "LEFT JOIN tracks t ON t.id=d.track_id AND t.run_id=d.run_id "
            "WHERE f.run_id=?"
        )
        args: list = [self.run_id]
        clause, cargs = _class_filter("d.class", object)
        sql += clause
        args.extend(cargs)
        if colour:
            sql += " AND t.colour=?"
            args.append(colour)
        if frame_id is not None:
            sql += " AND f.id=?"
            args.append(int(frame_id))
        if tracker_id is not None:
            sql += " AND t.tracker_id=?"
            args.append(int(tracker_id))
        if timestamp is not None:
            sql += " AND f.event_time=?"
            args.append(self._utc_timestamp(timestamp))
        if start_at is not None:
            sql += " AND f.event_time>=?"
            args.append(self._utc_timestamp(start_at))
        if end_at is not None:
            sql += " AND f.event_time<=?"
            args.append(self._utc_timestamp(end_at))
        if zone:
            sql += (
                " AND d.track_id IN (SELECT e.track_id FROM events e JOIN security_zones z ON z.id=e.zone_id "
                "WHERE e.run_id=? AND z.name=?)"
            )
            args.extend([self.run_id, zone])
        if rule:
            sql += (
                " AND f.id IN (SELECT d2.frame_id FROM events e "
                "JOIN event_evidence ev ON ev.event_id=e.id AND ev.run_id=e.run_id "
                "JOIN detections d2 ON d2.id=ev.detection_id AND d2.run_id=e.run_id "
                "WHERE e.run_id=? AND e.rule_id=?)"
            )
            args.extend([self.run_id, rule])
        page_size = max(1, min(500, int(limit)))
        page_offset = max(0, int(offset))
        rows = self.repo.rows(sql + " GROUP BY f.id ORDER BY f.event_time, f.id LIMIT ? OFFSET ?",
                              [*args, page_size, page_offset])
        return self._in_window(rows, "event_time", start, end)

    def get_frame_details(self, frame_id: int) -> dict | None:
        """Return one frame and its run-scoped detections, evidence-linked events, and telemetry."""
        frames = self.repo.rows(
            "SELECT f.*, ta.t AS telemetry_t, ta.lat AS drone_lat, ta.lon AS drone_lon, "
            "ta.altitude_m AS drone_altitude_m, ta.is_simulated AS telemetry_is_simulated, "
            "ta.source AS telemetry_source FROM frames f LEFT JOIN telemetry ta "
            "ON ta.id=f.telemetry_id AND ta.run_id=f.run_id WHERE f.id=? AND f.run_id=?",
            (int(frame_id), self.run_id),
        )
        if not frames:
            return None
        frame = frames[0]
        frame["detections"] = self.repo.rows(
            "SELECT d.id AS detection_id, d.class, d.confidence, d.x1, d.y1, d.x2, d.y2, "
            "t.tracker_id, t.colour FROM detections d JOIN tracks t ON t.id=d.track_id AND t.run_id=d.run_id "
            "WHERE d.frame_id=? AND d.run_id=? ORDER BY t.tracker_id, d.id",
            (int(frame_id), self.run_id),
        )
        frame["events"] = self.repo.rows(
            "SELECT DISTINCT e.id AS event_id, e.rule_id, e.severity, e.certainty, e.start_time, e.reason "
            "FROM events e JOIN event_evidence ev ON ev.event_id=e.id AND ev.run_id=e.run_id "
            "JOIN detections d ON d.id=ev.detection_id AND d.run_id=ev.run_id "
            "WHERE e.run_id=? AND d.frame_id=? ORDER BY e.start_time, e.id",
            (self.run_id, int(frame_id)),
        )
        return frame

    def get_event_frames(self, event_id: int) -> list[dict]:
        """Return persisted evidence frames for one event in this run."""
        return self.repo.rows(
            "SELECT f.id AS frame_id, f.number, f.event_time, f.video_time, f.image_path, f.sync_status, "
            "ev.role AS evidence_role, d.id AS detection_id, d.class, d.confidence, d.x1, d.y1, d.x2, d.y2, "
            "t.tracker_id FROM events e JOIN event_evidence ev ON ev.event_id=e.id AND ev.run_id=e.run_id "
            "JOIN detections d ON d.id=ev.detection_id AND d.run_id=ev.run_id "
            "JOIN frames f ON f.id=d.frame_id AND f.run_id=d.run_id "
            "JOIN tracks t ON t.id=d.track_id AND t.run_id=d.run_id "
            "WHERE e.id=? AND e.run_id=? ORDER BY f.event_time, f.id, ev.role",
            (int(event_id), self.run_id),
        )

    def get_events(self, rule=None, object=None, start=None, end=None):
        sql = (
            "SELECT e.id, e.rule_id, e.start_time, e.end_time, e.certainty, e.severity, e.reason, z.name AS zone, "
            "t.class, t.colour, t.tracker_id, (SELECT d.frame_id FROM event_evidence v JOIN detections d "
            "ON d.id=v.detection_id AND d.run_id=v.run_id WHERE v.event_id=e.id AND v.run_id=e.run_id "
            "ORDER BY d.frame_id DESC LIMIT 1) AS frame_id "
            "FROM events e LEFT JOIN security_zones z ON z.id=e.zone_id "
            "LEFT JOIN tracks t ON t.id=e.track_id AND t.run_id=e.run_id "
            "WHERE e.run_id=?"
        )
        args: list = [self.run_id]
        if rule:
            sql += " AND e.rule_id=?"
            args.append(rule)
        clause, cargs = _class_filter("t.class", object)
        sql += clause
        args.extend(cargs)
        return self._in_window(self.repo.rows(sql + " ORDER BY e.start_time", args), "start_time", start, end)

    def get_alerts(self, severity=None, start=None, end=None, rule=None, status=None, limit=500, offset=0):
        sql = (
            "SELECT a.id, a.severity, a.message, a.status, a.acknowledged_at, a.resolved_at, "
            "e.reason, e.start_time, e.rule_id, e.certainty, "
            "(SELECT GROUP_CONCAT(DISTINCT d.frame_id) FROM event_evidence ev "
            "JOIN detections d ON d.id=ev.detection_id AND d.run_id=ev.run_id "
            "WHERE ev.event_id=e.id AND ev.run_id=a.run_id) AS evidence_frames "
            "FROM alerts a JOIN events e ON e.id=a.event_id AND e.run_id=a.run_id WHERE a.run_id=?"
        )
        args: list = [self.run_id]
        if severity:
            sql += " AND a.severity=?"
            args.append(severity)
        if rule:
            sql += " AND e.rule_id=?"
            args.append(rule)
        if status:
            sql += " AND a.status=?"
            args.append(status)
        page_size = max(1, min(1000, int(limit)))
        page_offset = max(0, int(offset))
        rows = self.repo.rows(sql + " ORDER BY e.start_time, a.id LIMIT ? OFFSET ?",
                              [*args, page_size, page_offset])
        return self._in_window(rows, "start_time", start, end)

    def get_missing_telemetry_frames(self, limit: int = 100) -> list[dict]:
        """Return indexed frames in this run whose telemetry synchronization status is 'missing'."""
        page_size = max(1, min(500, int(limit)))
        return self.repo.rows(
            "SELECT id AS frame_id, number, video_time, event_time, sync_status, sync_gap_ms "
            "FROM frames WHERE run_id=? AND sync_status='missing' ORDER BY video_time, id LIMIT ?",
            (self.run_id, page_size),
        )

    def get_telemetry(self, start=None, end=None, at=None) -> dict:
        run_info = self.repo.get_run(self.run_id) or {}
        samples = self.repo.rows(
            "SELECT t, time_utc, lat, lon, altitude_m, heading_deg, speed_mps, is_simulated, source "
            "FROM telemetry WHERE run_id=? ORDER BY t",
            (self.run_id,),
        )
        samples = self._in_window(samples, "time_utc", start, end)
        sync_q = json.loads(run_info["sync_quality"]) if run_info.get("sync_quality") else {}
        alts = [s["altitude_m"] for s in samples if s.get("altitude_m") is not None]
        nearest_sample = None
        if at and samples:
            target = at if len(at) == 8 else f"{at}:00"
            h, m, sec = (int(x) for x in target.split(":"))
            target_s = h * 3600 + m * 60 + sec

            def _clock_dist(row):
                c = self.clock(row["time_utc"])
                rh, rm, rs = (int(x) for x in c.split(":"))
                diff = abs((rh * 3600 + rm * 60 + rs) - target_s)
                return min(diff, 86400 - diff)

            best = min(samples, key=_clock_dist)
            nearest_sample = {**best, "clock": self.clock(best["time_utc"])}
        missing_count = self.repo.rows(
            "SELECT COUNT(*) n FROM frames WHERE run_id=? AND sync_status='missing'", (self.run_id,)
        )[0]["n"]
        calibration = json.loads(run_info["calibration_json"]) if run_info.get("calibration_json") else None
        return {
            "run_id": self.run_id,
            "run_type": run_info.get("run_type") or run_info.get("kind"),
            "video": run_info.get("video"),
            "dataset_source": run_info.get("dataset_source"),
            "provenance": run_info.get("telemetry_provenance", "simulated_hovering_drone"),
            "is_simulated": all(s["is_simulated"] == 1 for s in samples) if samples else True,
            "sync_quality": sync_q,
            "sample_count": len(samples),
            "samples": samples,
            "altitude_min_m": round(min(alts), 2) if alts else None,
            "altitude_max_m": round(max(alts), 2) if alts else None,
            "altitude_mean_m": round(sum(alts) / len(alts), 2) if alts else None,
            "nearest_sample": nearest_sample,
            "missing_telemetry_frames": missing_count,
            "calibration": calibration,
        }

    @staticmethod
    def recommend_for_alert(alert: dict) -> str:
        """Return a deterministic, rule-grounded operator action for a recorded alert."""
        rule = alert.get("rule_id")
        ev = alert.get("evidence_frames") or "recorded frames"
        actions = {
            "loitering": f"Dispatch a perimeter check or audio hail at the gate zone and inspect evidence frames {ev}.",
            "restricted_vehicle": f"Verify vehicle authorization in the restricted bay immediately and inspect frames {ev}.",
            "night_presence": f"Confirm after-hours property access authorization and review evidence frames {ev}.",
            "repeat_visit": f"Flag recurring vehicle pattern for operator review (probable match only; confirm visually in frames {ev}).",
            "model_observation": f"Perform immediate visual verification of the vision-model concern in frame {ev}.",
        }
        return actions.get(rule, f"Review alert evidence in frames {ev} and update alert status.")

    def get_recommendations(self) -> dict:
        """Generate evidence-grounded security and operational recommendations for this run."""
        summary = self.summarize_video()
        alerts = summary["alerts"]
        active = [a for a in alerts if a["status"] != "resolved"]
        recommendations = []
        for a in (active or alerts):
            recommendations.append({
                "alert_id": a["id"],
                "severity": a["severity"],
                "status": a["status"],
                "rule_id": a["rule_id"],
                "time": self.clock(a["start_time"]),
                "evidence_frames": a.get("evidence_frames"),
                "action": self.recommend_for_alert(a),
            })
        operational_notes = []
        if summary["telemetry_provenance"] == "airlock_uav_telemetry":
            operational_notes.append(
                "Moving UAV flight: verify drone trajectory in the Telemetry tab and add camera pose extrinsics before enabling fixed-zone alerts."
            )
        elif summary["unstable_frames"] > 0:
            operational_notes.append(
                f"Camera motion paused static zone rules in {summary['unstable_frames']} of {summary['total_frames']} frames; maintain a hovering/fixed mount or add ground-plane homography."
            )
        sq = summary.get("telemetry_sync_quality") or {}
        if sq.get("missing", 0) > 0:
            operational_notes.append(
                f"Telemetry sync reported {sq['missing']}% missing frames; inspect sensor dropout or widen tolerance_ms."
            )
        if not recommendations and not operational_notes:
            operational_notes.append("No active security alerts recorded; continue routine scheduled perimeter patrols.")
        return {
            "run_id": self.run_id,
            "active_alerts": len(active),
            "total_alerts": len(alerts),
            "recommendations": recommendations,
            "operational_notes": operational_notes,
        }

    def objects(self):
        return self.repo.rows(
            "SELECT COALESCE(colour||' ','')||class AS object, COUNT(*) AS tracks FROM tracks "
            "WHERE run_id=? GROUP BY 1 ORDER BY 2 DESC, 1",
            (self.run_id,),
        )

    def count_visits(self, object=None, colour=None):
        rows = self.get_events(rule="entry", object=object)
        return [r for r in rows if not colour or r["colour"] == colour]

    def summarize_video(self, start=None, end=None) -> dict:
        run_info = self.repo.get_run(self.run_id) or {}
        frame_rows = self._in_window(
            self.repo.rows(
                "SELECT event_time, camera_stable, camera_shift FROM frames WHERE run_id=? ORDER BY event_time",
                (self.run_id,),
            ),
            "event_time", start, end,
        )
        event_times = [frame["event_time"] for frame in frame_rows]
        shifts = [frame["camera_shift"] for frame in frame_rows if frame["camera_shift"] is not None]
        tracks = self.get_tracks(start=start, end=end)
        counts = self.count_object_observations(start=start, end=end)
        events = self.get_events(start=start, end=end)
        for event in events:
            evidence = self.get_event_frames(event["id"])
            event["evidence_frame_ids"] = sorted({row["frame_id"] for row in evidence})
        alerts = self.get_alerts(start=start, end=end)
        telemetry = self.get_telemetry(start=start, end=end)
        return {
            "run_id": self.run_id,
            "run_type": run_info.get("run_type") or run_info.get("kind"),
            "status": run_info.get("status"),
            "video": run_info.get("video"),
            "model": run_info.get("model"),
            "tracker": run_info.get("tracker"),
            "started_at": run_info.get("started_at"),
            "finished_at": run_info.get("finished_at"),
            "start_clock": self.clock(event_times[0]) if event_times else None,
            "end_clock": self.clock(event_times[-1]) if event_times else None,
            "start_time": event_times[0] if event_times else None,
            "end_time": event_times[-1] if event_times else None,
            "total_frames": len(frame_rows),
            "unstable_frames": sum(frame["camera_stable"] == 0 for frame in frame_rows),
            "max_camera_shift": max(shifts) if shifts else None,
            "tracks": tracks,
            "counts": counts,
            "events": events,
            "alerts": alerts,
            "telemetry_provenance": telemetry["provenance"],
            "telemetry_samples": telemetry["sample_count"],
            "telemetry_sync_quality": telemetry["sync_quality"],
        }

    def get_processing_run_summary(self) -> dict:
        """Return a database-backed summary and provenance for the active processing run."""
        return self.summarize_video()

    def summarize(self) -> str:
        data = self.get_processing_run_summary()
        run_label = f"Run #{self.run_id} ({str(data['run_type'] or 'unknown').upper()})"
        if not data["total_frames"]:
            if data.get("status") == "failed":
                return f"{run_label} failed before any frames were recorded, so no video activity can be summarized."
            return f"No frames were recorded for {run_label}, so detections, events, and alerts are unavailable."

        counts = data["counts"]
        class_tracks: dict[str, int] = {}
        for track in data["tracks"]:
            class_tracks[track["class_name"]] = class_tracks.get(track["class_name"], 0) + 1
        plural = {"person": "people", "bus": "buses", "bicycle": "bicycles"}
        class_text = ", ".join(
            f"{n} {cls if n == 1 else plural.get(cls, cls + 's')}" for cls, n in sorted(class_tracks.items())
        )
        if not class_text:
            class_text = "no tracked objects"
        opening = f"From {data['start_clock']} to {data['end_clock']}, {run_label}"
        parts = [
            f"{opening} recorded {counts['total_detections']} detection observation(s) "
            f"across {counts['unique_frames']} sampled frame(s) and {counts['unique_tracks']} unique track(s) "
            f"({class_text})"
        ]
        if data["telemetry_provenance"] == "airlock_uav_telemetry":
            parts.append("moving UAV flight mode (fixed-camera zone alerts not evaluated)")
            parts.append("real AirLock+ UAV telemetry")
        else:
            if data["events"]:
                event_types = sorted({
                    f"{event['class'].title()} {event['rule_id'].replace('_', ' ')}" if event.get("class")
                    else event["rule_id"].replace("_", " ") for event in data["events"]
                })
                parts.append(f"{len(data['events'])} recorded event(s): {', '.join(event_types)}")
            else:
                parts.append("no security events were recorded")
            if data["alerts"]:
                severities = sorted({alert["severity"] for alert in data["alerts"]})
                parts.append(f"{len(data['alerts'])} alert(s) with {', '.join(severities)} severity")
            else:
                parts.append("no alerts were recorded")
            if data["unstable_frames"]:
                parts.append(
                    f"zone rules were suppressed for camera motion in {data['unstable_frames']} of "
                    f"{data['total_frames']} sampled frame(s)"
                )
            telemetry = data["telemetry_provenance"] or "no telemetry provenance recorded"
            parts.append(f"telemetry provenance is {telemetry.replace('_', ' ')}")
        return "; ".join(parts) + "."
