PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS videos(id INTEGER PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL
  CHECK(kind IN ('real','simulated')), source_url TEXT, licence TEXT, attribution TEXT, checksum TEXT,
  fps REAL, width INTEGER, height INTEGER, duration_s REAL);
CREATE TABLE IF NOT EXISTS processing_runs(id INTEGER PRIMARY KEY, video_id INTEGER NOT NULL REFERENCES videos(id),
  started_at TEXT NOT NULL, finished_at TEXT, status TEXT NOT NULL CHECK(status IN ('running','completed','failed')),
  run_type TEXT NOT NULL DEFAULT 'simulated' CHECK(run_type IN ('real','simulated')),
  dataset_source TEXT, source_duration_s REAL, calibration_json TEXT,
  code_version TEXT, model TEXT, weights_sha256 TEXT, tracker TEXT, rule_version TEXT NOT NULL,
  config_json TEXT NOT NULL, telemetry_seed INTEGER, telemetry_provenance TEXT NOT NULL DEFAULT 'simulated_hovering_drone',
  sync_quality TEXT, error TEXT);
CREATE TABLE IF NOT EXISTS security_zones(id INTEGER PRIMARY KEY, video_id INTEGER NOT NULL REFERENCES videos(id),
  run_id INTEGER REFERENCES processing_runs(id),
  name TEXT NOT NULL, type TEXT NOT NULL, points_json TEXT NOT NULL, config_version TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS telemetry(id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL REFERENCES processing_runs(id),
  t REAL NOT NULL, time_utc TEXT NOT NULL, lat REAL CHECK(lat BETWEEN -90 AND 90),
  lon REAL CHECK(lon BETWEEN -180 AND 180), altitude_m REAL, heading_deg REAL, speed_mps REAL,
  is_simulated INTEGER NOT NULL, source TEXT NOT NULL DEFAULT 'simulated', UNIQUE(id, run_id));
CREATE TABLE IF NOT EXISTS frames(id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL REFERENCES processing_runs(id),
  number INTEGER NOT NULL, video_time REAL NOT NULL, event_time TEXT NOT NULL, image_path TEXT,
  description TEXT, description_source TEXT, telemetry_id INTEGER REFERENCES telemetry(id),
  telemetry_id_next INTEGER REFERENCES telemetry(id), sync_status TEXT NOT NULL
  CHECK(sync_status IN ('matched','interpolated','missing')), sync_gap_ms REAL, camera_stable INTEGER NOT NULL,
  camera_shift REAL, zone_suppression_reason TEXT, UNIQUE(id, run_id), UNIQUE(run_id, number));
CREATE TABLE IF NOT EXISTS tracks(id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL REFERENCES processing_runs(id),
  tracker_id INTEGER NOT NULL, class TEXT NOT NULL, colour TEXT, first_seen TEXT, last_seen TEXT,
  UNIQUE(id, run_id), UNIQUE(run_id, tracker_id));
CREATE TABLE IF NOT EXISTS detections(id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL, frame_id INTEGER NOT NULL,
  track_id INTEGER NOT NULL, class TEXT NOT NULL, confidence REAL NOT NULL CHECK(confidence BETWEEN 0 AND 1),
  x1 REAL, y1 REAL, x2 REAL, y2 REAL, UNIQUE(id, run_id),
  FOREIGN KEY(frame_id, run_id) REFERENCES frames(id, run_id),
  FOREIGN KEY(track_id, run_id) REFERENCES tracks(id, run_id));
CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL REFERENCES processing_runs(id),
  rule_id TEXT NOT NULL, zone_id INTEGER REFERENCES security_zones(id), track_id INTEGER,
  start_time TEXT NOT NULL, end_time TEXT NOT NULL, certainty TEXT NOT NULL, severity TEXT NOT NULL,
  reason TEXT NOT NULL, UNIQUE(id, run_id), FOREIGN KEY(track_id, run_id) REFERENCES tracks(id, run_id));
CREATE TABLE IF NOT EXISTS event_evidence(event_id INTEGER NOT NULL, detection_id INTEGER NOT NULL,
  run_id INTEGER NOT NULL, role TEXT NOT NULL, PRIMARY KEY(event_id, detection_id, role),
  FOREIGN KEY(event_id, run_id) REFERENCES events(id, run_id),
  FOREIGN KEY(detection_id, run_id) REFERENCES detections(id, run_id));
CREATE TABLE IF NOT EXISTS alerts(id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL, event_id INTEGER NOT NULL,
  severity TEXT NOT NULL CHECK(severity IN ('Low','Medium','High','Review')), message TEXT NOT NULL,
  status TEXT NOT NULL DEFAULT 'open', acknowledged_at TEXT, resolved_at TEXT,
  dedup_key TEXT NOT NULL, UNIQUE(run_id, dedup_key),
  FOREIGN KEY(event_id, run_id) REFERENCES events(id, run_id));
CREATE TABLE IF NOT EXISTS summaries(id INTEGER PRIMARY KEY, run_id INTEGER NOT NULL REFERENCES processing_runs(id),
  text TEXT NOT NULL, generator TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE INDEX IF NOT EXISTS i_frames ON frames(run_id, event_time);
CREATE INDEX IF NOT EXISTS i_det ON detections(run_id, class);
CREATE INDEX IF NOT EXISTS i_det_track ON detections(track_id);
CREATE INDEX IF NOT EXISTS i_alerts ON alerts(run_id, severity);
