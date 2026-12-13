import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

SCHEMA = (Path(__file__).parent / "schema.sql").read_text()


class Repository:
    def __init__(self, path=":memory:"):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        with self.lock:
            self.db.executescript(SCHEMA)
            self._migrate()

    def _columns(self, table: str) -> set[str]:
        return {r["name"] for r in self.db.execute(f"PRAGMA table_info({table})")}

    def _migrate(self) -> None:
        """Safely upgrade existing SQLite databases while preserving all historical records."""
        run_cols = self._columns("processing_runs")
        if "run_type" not in run_cols:
            self.db.execute(
                "ALTER TABLE processing_runs ADD COLUMN run_type TEXT NOT NULL DEFAULT 'simulated'"
            )
            self.db.execute(
                "UPDATE processing_runs SET run_type = COALESCE("
                "(SELECT v.kind FROM videos v WHERE v.id = processing_runs.video_id), 'simulated')"
            )
        if "telemetry_provenance" not in run_cols:
            self.db.execute(
                "ALTER TABLE processing_runs ADD COLUMN telemetry_provenance TEXT NOT NULL "
                "DEFAULT 'simulated_hovering_drone'"
            )
            self.db.execute(
                "UPDATE processing_runs SET telemetry_provenance = CASE "
                "WHEN EXISTS(SELECT 1 FROM telemetry t WHERE t.run_id = processing_runs.id AND t.is_simulated = 1) "
                "THEN 'simulated_hovering_drone' "
                "WHEN EXISTS(SELECT 1 FROM telemetry t WHERE t.run_id = processing_runs.id) "
                "THEN 'external_provided' "
                "ELSE 'none' END"
            )
        if "dataset_source" not in run_cols:
            self.db.execute("ALTER TABLE processing_runs ADD COLUMN dataset_source TEXT")
        if "source_duration_s" not in run_cols:
            self.db.execute("ALTER TABLE processing_runs ADD COLUMN source_duration_s REAL")
        if "calibration_json" not in run_cols:
            self.db.execute("ALTER TABLE processing_runs ADD COLUMN calibration_json TEXT")
        if "run_id" not in self._columns("security_zones"):
            self.db.execute("ALTER TABLE security_zones ADD COLUMN run_id INTEGER")
            self.db.execute(
                "UPDATE security_zones SET run_id = ("
                "SELECT MIN(r.id) FROM processing_runs r WHERE r.video_id = security_zones.video_id)"
            )
        if "source" not in self._columns("telemetry"):
            self.db.execute("ALTER TABLE telemetry ADD COLUMN source TEXT NOT NULL DEFAULT 'simulated'")
        if "camera_shift" not in self._columns("frames"):
            self.db.execute("ALTER TABLE frames ADD COLUMN camera_shift REAL")
        if "zone_suppression_reason" not in self._columns("frames"):
            self.db.execute("ALTER TABLE frames ADD COLUMN zone_suppression_reason TEXT")
        alert_cols = self._columns("alerts")
        if "acknowledged_at" not in alert_cols:
            self.db.execute("ALTER TABLE alerts ADD COLUMN acknowledged_at TEXT")
        if "resolved_at" not in alert_cols:
            self.db.execute("ALTER TABLE alerts ADD COLUMN resolved_at TEXT")
        self.db.execute("CREATE INDEX IF NOT EXISTS i_telemetry ON telemetry(run_id, t)")
        self.db.execute("CREATE INDEX IF NOT EXISTS i_summaries ON summaries(run_id)")
        self.db.commit()

    def insert(self, table: str, **values) -> int:
        # table and column names come only from our code; values are always bound parameters
        cols = ",".join(values)
        marks = ",".join("?" * len(values))
        with self.lock:
            return self.db.execute(f"INSERT INTO {table}({cols}) VALUES({marks})", list(values.values())).lastrowid

    def update(self, table: str, row_id: int, **values) -> None:
        sets = ",".join(f"{k}=?" for k in values)
        with self.lock:
            self.db.execute(f"UPDATE {table} SET {sets} WHERE id=?", [*values.values(), row_id])

    def transition_alert(self, alert_id: int, run_id: int, target: str, when: str | None = None) -> dict:
        """Move one run-scoped alert through open -> acknowledged -> resolved.

        Direct open -> resolved is allowed for triage. Resolved alerts are terminal;
        repeating the current state is idempotent.
        """
        if target not in {"acknowledged", "resolved"}:
            raise ValueError("Alert target must be 'acknowledged' or 'resolved'.")
        now = when or datetime.now(timezone.utc).isoformat()
        with self.lock:
            rows = self.db.execute(
                "SELECT id, run_id, status, acknowledged_at, resolved_at FROM alerts WHERE id=? AND run_id=?",
                (int(alert_id), int(run_id)),
            ).fetchall()
            if not rows:
                raise KeyError(f"Alert {alert_id} not found in run {run_id}.")
            row = dict(rows[0])
            current = row["status"]
            if current == target:
                return row
            if current == "resolved":
                raise ValueError("Resolved alerts are terminal and cannot be reopened.")
            if current not in {"open", "acknowledged"}:
                raise ValueError(f"Unsupported current alert status: {current}")
            if target == "acknowledged":
                self.db.execute(
                    "UPDATE alerts SET status='acknowledged', acknowledged_at=COALESCE(acknowledged_at, ?) "
                    "WHERE id=? AND run_id=?",
                    (now, int(alert_id), int(run_id)),
                )
            else:
                self.db.execute(
                    "UPDATE alerts SET status='resolved', resolved_at=COALESCE(resolved_at, ?) "
                    "WHERE id=? AND run_id=?",
                    (now, int(alert_id), int(run_id)),
                )
            return dict(self.db.execute(
                "SELECT id, run_id, status, acknowledged_at, resolved_at FROM alerts WHERE id=? AND run_id=?",
                (int(alert_id), int(run_id)),
            ).fetchone())

    def rows(self, sql: str, args=()) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args)]

    def close(self) -> None:
        with self.lock:
            self.db.close()

    def get_or_create_video(self, video: dict) -> int:
        """Reuse an existing videos record when checksum and kind match to avoid duplicate video rows."""
        checksum = video.get("checksum")
        kind = video.get("kind")
        with self.lock:
            if checksum and kind:
                existing = self.db.execute(
                    "SELECT id FROM videos WHERE checksum=? AND kind=? ORDER BY id LIMIT 1",
                    (checksum, kind),
                ).fetchall()
                if existing:
                    return int(existing[0]["id"])
            return self.insert("videos", **video)

    def find_completed_run(self, checksum: str | None, model: str, rule_version: str,
                           telemetry_provenance: str, duration_s: float) -> int | None:
        """Return an existing completed run ID if the identical video and configuration were already processed."""
        if not checksum:
            return None
        rows = self.rows(
            "SELECT r.id FROM processing_runs r JOIN videos v ON v.id=r.video_id "
            "WHERE v.checksum=? AND r.status='completed' AND r.model=? AND r.rule_version=? "
            "AND r.telemetry_provenance=? AND ABS(COALESCE(v.duration_s, 0) - ?) < 0.05 "
            "ORDER BY r.id DESC LIMIT 1",
            (checksum, model, rule_version, telemetry_provenance, float(duration_s)),
        )
        return int(rows[0]["id"]) if rows else None

    def list_runs(self) -> list[dict]:
        """Return all processing runs with video metadata and summary counts, newest first."""
        return self.rows("""
          SELECT r.id AS run_id, COALESCE(r.run_type, v.kind) AS run_type, v.name AS video, v.kind,
                 v.duration_s, r.status, r.model, r.tracker, r.rule_version, r.telemetry_provenance,
                 r.dataset_source, r.source_duration_s, r.started_at, r.finished_at, r.sync_quality,
                 (SELECT COUNT(*) FROM frames f WHERE f.run_id=r.id) AS frame_count,
                 (SELECT COUNT(*) FROM tracks t WHERE t.run_id=r.id) AS track_count,
                 (SELECT COUNT(*) FROM alerts a WHERE a.run_id=r.id) AS alert_count
          FROM processing_runs r JOIN videos v ON v.id=r.video_id
          ORDER BY r.id DESC""")

    def get_run(self, run_id: int) -> dict | None:
        rows = self.rows(
            "SELECT r.*, COALESCE(r.run_type, v.kind) AS run_type, v.name AS video, v.kind, "
            "v.licence, v.attribution, v.duration_s, v.fps, v.width, v.height "
            "FROM processing_runs r JOIN videos v ON v.id=r.video_id WHERE r.id=?",
            (run_id,),
        )
        return rows[0] if rows else None

    def trace(self, alert_id: int, run_id: int | None = None) -> list[dict]:
        """Alert -> event -> evidence detections -> frames -> telemetry -> run -> source video."""
        sql = """
          SELECT a.message, e.rule_id, r.rule_version, r.id AS run_id, v.name AS video, v.kind, v.licence,
                 ev.role, d.id AS detection_id, d.class, d.confidence, f.id AS frame_id, f.number, f.video_time,
                 f.image_path, f.sync_status, tm.lat AS drone_lat, tm.lon AS drone_lon, tm.is_simulated
          FROM alerts a
          JOIN events e ON e.id=a.event_id AND e.run_id=a.run_id
          JOIN processing_runs r ON r.id=a.run_id
          JOIN videos v ON v.id=r.video_id
          JOIN event_evidence ev ON ev.event_id=e.id AND ev.run_id=a.run_id
          JOIN detections d ON d.id=ev.detection_id AND d.run_id=a.run_id
          JOIN frames f ON f.id=d.frame_id AND f.run_id=a.run_id
          LEFT JOIN telemetry tm ON tm.id=f.telemetry_id AND tm.run_id=a.run_id
          WHERE a.id=?"""
        args: list = [alert_id]
        if run_id is not None:
            sql += " AND a.run_id=?"
            args.append(run_id)
        return self.rows(sql + " ORDER BY f.video_time", args)
