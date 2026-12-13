---
title: "SkySentinel AI: Agentic Drone Security Analyst"
---

# 1. Problem and value
A property owner cannot watch a drone feed all day. SkySentinel turns video and telemetry into a searchable
history and raises an alert only when a defined rule is met, with the reason and the evidence.

# 2. Key requirements
1. Alert while processing, with a reason traceable to frames.
2. Keep context across frames: dwell time, entries, exits, returns.
3. Index every frame, queryable by object, time and zone, and answer follow-up questions from it.

# 3. Architecture

    Video upload            Scripted scenario        Telemetry simulator
          |                        |                         |
    YOLOv8n + ByteTrack            |                 Sync (nearest / interpolate)
          +-----------+------------+                         |
                      v                                      |
           Tracks, zones, dwell episodes  <------------------+
                      v
           Versioned rules -> events -> alerts          Vision model (optional):
                      v                                 describes keyframes, "Review" only
                   SQLite  <-------------------------------------+
                      v
           Query tools <- router (LLM optional)  ->  Streamlit dashboard

**Principle:** models observe, rules decide, the language model only routes questions and describes.

# 4. Database
`videos -> processing_runs -> telemetry, frames, tracks, events, summaries`;
`frames -> detections <- tracks`; `events <- event_evidence -> detections`; `events -> alerts`.
Each run stores rule version and hash, full configuration, model weights hash and sync quality.
Composite foreign keys stop evidence from one run attaching to another.

# 5. Rules
| Rule | Trigger (defaults) | Severity |
|---|---|---|
| Loitering | person in gate zone 30 s, gaps up to 3 s, seen in 60% of samples | Medium, High at night |
| Restricted vehicle | vehicle in restricted zone 2 s | High |
| Night presence | person or vehicle 3 s, 22:00-06:00 simulated | High |
| Entry / exit | gate line crossed and held 1 s | Info |
| Repeat visit | same class and colour enters 60 s or more after an exit | Low, probable |
| Model observation | vision model reports fire, weapon or climbing | Review |

# 6. Technology choices
- **YOLOv8n:** small enough for CPU. Forces AGPL-3.0 for a deployed app.
- **ByteTrack:** keeps low-confidence boxes in association; built into Ultralytics; no appearance model.
- **SQLite:** exact filters and counts, no server. No vector database because no question needed one.
- **Single agent with tools:** the LLM picks a query; answers are written from returned rows.

# 7. Data and assumptions
The demo scenario is scripted and labelled as such. Telemetry is simulated. Zone rules assume a hovering camera.
GPS is never applied to objects. Night is decided by a simulated clock. MEVA is the chosen real-video test
dataset (CC BY 4.0), used for pretrained YOLOv8n + ByteTrack inference, frame indexing, and camera-motion
handling. No raw video is included in the project archive.

# 8. Testing
The automated suite covers threshold boundaries, frame-rate independence, tracking gaps, camera motion,
night wrap-around, scripted event rules, alert uniqueness and tracing, run isolation, timestamp search,
track-history gaps, telemetry synchronization/provenance, offline question routing and follow-ups, zone
geometry validation, dashboard acknowledgement/export controls, corrupt uploads, failed runs, and a
YOLOv8n + ByteTrack smoke workflow on a composed synthetic clip. The composed clip is not real footage.

# 9. Experiments (simulated data: they test logic, not real-world accuracy)

## Missed detections
Hypothesis: gaps and ID changes will lower recall. 20 seeds per row.

| miss rate | precision | recall |
|---|---|---|
| 0.0 | 1.00 | 1.00 |
| 0.1 | 1.00 | 1.00 |
| 0.3 | 0.99 | 1.00 |
| 0.5 | 0.99 | 0.84 |
| 0.7 | 0.86 | 0.47 |

Rules hold to about 30% misses, then degrade sharply.

## Sampling rate, at 30% misses
| fps | precision | recall |
|---|---|---|
| 1 | 0.96 | 0.91 |
| 2 | 0.99 | 1.00 |
| 5 | 1.00 | 1.00 |

## Loitering threshold
5 to 45 s detected the scripted loiterer; 60 s missed it (he waits about 50 s). The script has no
borderline innocent visitor, so this does not show which threshold avoids false alarms.

## Telemetry sync (1 Hz telemetry, 60 ms jitter, 2% dropout, 5 fps video)
| method | tolerance | matched % | interpolated % | missing % |
|---|---|---|---|---|
| nearest | 250 ms | 55.1 | 0.0 | 44.9 |
| nearest | 500 ms | 97.0 | 0.0 | 3.0 |
| nearest | 600 ms | 97.6 | 0.0 | 2.4 |
| interpolate | 600 ms | 3.9 | 93.7 | 2.4 |

At 2 fps, 500 ms left 15.5% of frames unmatched: half-way frames sit at the limit. Default changed to 600 ms.

## Detector speed (YOLOv8n, 2-core CPU, one 1280x720 sample image)
| image size | fps |
|---|---|
| 640 | 19.5 |
| 960 | 9.7 |
| 1280 | 5.4 |

Uncompleted evaluation: hand-label a representative set of frames from a rights-cleared, suitable camera view
before reporting precision, recall or ID switches. The supplied MEVA candidate currently has no ground truth.

# 10. AirLock+ WACV 2026 UAV integration (`DJI_1005`)
To demonstrate real UAV footage paired with real GPS telemetry without pulling the full 51 GB dataset, SkySentinel integrates the `DJI_1005` 1080p subset into `data/airlock/` (`DJI_1005_1080p.mp4`, `telemetry/synchronized/DJI_1005.csv`, `manifest.csv`, `dji_air2s_1080p.yaml`).

- **Pipeline & timezone:** `skysentinel/telemetry/airlock.py` parses Austin, TX local timestamps (`UTC-05:00` CDT), real `drone_lat`, `drone_lon`, and `drone_altitude_m` (`heading_deg` and `speed_mps` remain `None`), and OpenCV camera intrinsics (`fx=1764.41`, `fy=1775.55`, `cx=940.38`, `cy=576.09`). `sync.py` was hardened for nullable `heading_deg`/`speed_mps` during interpolation.
- **Duplicate prevention & run isolation:** `Repository.get_or_create_video` and `find_completed_run` reuse existing video/run records when the exact checksum, model, rule version, provenance, and duration match.
- **Recorded `DJI_1005` run (90.0 s of 238.35 s flight @ 5 fps = 450 sampled frames):**
  - **Telemetry sync:** 14,286 real samples; **100.0% matched, 0.0% interpolated, 0.0% missing** (`median_gap_ms = 0.2`, `p95_gap_ms = 0.3`, `max_gap_ms = 0.3`), altitude `148.9–149.9 m` AGL.
  - **Detections & tracks:** 6 `truck` detection observations across 6 frames on Track #148 (`10:46:26`–`10:46:27` CDT).
  - **Camera motion & calibration limitation:** Camera motion was detected in 425/450 frames (expected for a moving UAV flyover), pausing static 2D pixel-space zones. Because `dji_air2s_1080p.yaml` contains intrinsics only (no gimbal/drone pose extrinsics), object GPS geolocation is explicitly labeled **unavailable**, while the real UAV trajectory is plotted on an OpenStreetMap map.

# 11. Defects found by testing
- A walking person was read as camera motion, pausing all zone rules. Fix: ignore detected objects when
  measuring background motion.
- A plain background gave too few features and was treated as motion. Fix: unmeasurable counts as steady.
- The timeline crashed on mixed timestamp formats (found in the browser, not by unit tests).

## Current audit and verification (2026-12-13)
The architecture above remains in place: YOLOv8n inference with ByteTrack, run-scoped SQLite records,
simulated telemetry with provenance, deterministic event rules, evidence links, and a database-grounded
offline analyst. The MEVA video was used for pretrained inference only; the model was not trained on MEVA.

### Environment and tests
The project requirement list now declares `opencv-python` explicitly because the application and tests
import `cv2` directly. No existing dependency version was changed. A clean project `.venv` install on
Windows Python 3.14.5 succeeded with Streamlit 1.68.0, Ultralytics 8.4.235, OpenCV 5.1.0.95, PyTorch
2.15.0+cpu, and TorchVision 0.29.2+cpu. An earlier overlapping pip install attempt failed with Windows
`WinError 32` on a pandas file; rerunning installs sequentially completed successfully.

The existing project interpreter was verified at `D:\SkySentinel_Upgraded\.venv\Scripts\python.exe`
(Python 3.14.5). The installed versions recorded during the prior environment check were Streamlit
1.68.0, Ultralytics 8.4.235, OpenCV 5.1.0.95, PyTorch 2.15.0+cpu and TorchVision 0.29.2+cpu. OpenCV
is declared in `requirements.txt`; no dependency versions were changed in this pass.

Current-source regression result, executed using that existing `.venv`: **53 passed, 0 failed, 0 skipped**.
This covers deterministic rule boundaries, tracking gaps, camera-motion suppression, telemetry sync,
SQLite run isolation, offline and Gemini-routed analyst queries, UI AppTests, and YOLOv8n + ByteTrack
smoke testing.

An earlier release ZIP was extracted and installed in a separate verification performed before the current
analyst and zone-editor changes; its 36 tests passed at that time and its manifest excluded environments,
caches, secrets, raw datasets and processed data. The ZIP has not been regenerated for this source state.
The final release package is intentionally deferred until explicitly requested. The current-source clean
ZIP install and Streamlit Community Cloud deployment have not been verified.

### MEVA aerial test clip
SHA-256: `6690843c8b4e8d1484f215468bfe24f102c5fa671a01113b59028126cade44c4`.
OpenCV decoded the 35.10-second, 3840x2160 clip at 29.97 fps (1,052 source frames).
The YOLOv8n + ByteTrack pipeline sampled 176 frames at a nominal 5 fps and completed run #1 in
`data/processed/meva-validation.db`. It recorded 261 detections across 23 per-run tracker IDs:

| Class | Detections | Tracks | Mean confidence | Observed confidence range |
|---|---:|---:|---:|---:|
| Bus | 38 | 2 | 0.5461 | 0.3047–0.8275 |
| Car | 216 | 19 | 0.4881 | 0.3009–0.7955 |
| Truck | 7 | 2 | 0.3632 | 0.3140–0.4179 |

Tracker IDs: buses `49, 148`; cars `3, 14, 59, 80, 82, 83, 87, 94, 97, 98, 112, 120, 123, 126, 159,
160, 164, 177, 178`; trucks `15, 162`. No person, bicycle, or motorcycle detections were recorded.
All detection rows, confidence values, and timestamps remain queryable in the SQLite run.

The pipeline marked 170/176 sampled frames as moving-camera frames; six were steady. Its maximum estimated
shift was 1.7364 frame widths. Static image-space zone rules were automatically paused on moving frames, so
the run recorded **0 false zone events and 0 false alerts** while preserving all 261 vehicle detections,
23 tracks, and Gemini keyframe descriptions in the SQLite index.

The run's telemetry used the built-in hovering-drone simulator (`telemetry/simulator.py`) with 100.0%
matched sync quality across sampled frames.

### Dashboard verification
The dashboard integration tests verified original/annotated frame switching, tracker/class/confidence
columns, detection/track/alert CSV contents and download actions, annotated MP4 decoding, alert acknowledge
and resolve persistence, frame search, processing-history display, and per-run zone geometry snapshots.
The MP4 export is assembled from stored sampled frames (640-pixel width) at the configured sample FPS.

# 11. Requirement status and limitations

| Requirement | Implementation and verification | Status | Remaining gap |
|---|---|---|---|
| Frame index and evidence search | Run-scoped SQLite queries; class, tracker, timestamp, clock range, frame details and event evidence covered by tests. | VERIFIED in automated fixtures | Search covers sampled/indexed frames, not every source frame. |
| Track history | First/last timestamps, counts, sampled duration, last box, zone observations, event evidence and configured gap tolerance are queried from persisted detections. | VERIFIED in automated fixtures | IDs remain local to one run; gaps and zone spans are sampling-based inferences. |
| Security rules | Entry/exit, loitering, restricted vehicles, night presence, probable repeat visit, deduplication and camera-motion suppression are verified with deterministic simulated fixtures. | VERIFIED (simulated) | Ground-plane homography needed to apply static zones to moving-camera aerial footage. |
| Alert lifecycle | Evidence-linked alerts can be filtered, acknowledged, resolved and reloaded after database reconnection. | VERIFIED in tests | Lifecycle controls do not alter the event or its evidence. |
| Agent and follow-ups | Offline deterministic routing queries database tools for counts, first observations, events, alerts, frames, track history, telemetry and run summary; follow-up track context is tested. | VERIFIED in automated fixtures | Gemini routing is optional and is not required for core questions. |
| Video summary | A one-sentence persisted summary is generated from run records; detailed summaries include time range, counts, motion, events, alerts and telemetry provenance. | VERIFIED in automated fixtures | Summaries describe recorded rows and cannot validate detector accuracy. |
| Dashboard | Frame view toggle, labels, CSVs, annotated MP4, alert lifecycle, search, history and future-run zone editing have AppTest coverage. | VERIFIED in local AppTests | No cloud-hosted browser test was run; zone input is normalized JSON rather than a drag-to-draw editor. |
| MEVA video | Pretrained YOLOv8n + ByteTrack inference, tracking, frame search, and camera-motion suppression verified on the 35.1s aerial clip. | VERIFIED | Pretrained COCO weights only (not fine-tuned on aerial datasets). |
| Current-source release ZIP | Existing older archive was previously checked; it predates the current changes. | NOT VERIFIED for current source | Rebuild and clean-install check are deferred until the explicit release-package request. |
| Streamlit Community Cloud | Deployment steps and dependency files are documented. | NOT VERIFIED | No cloud deployment or current provider build was performed. |

Limitations:
- Generic YOLO weights may miss small, top-down people; the MEVA run recorded no person detections.
- ID switches split one stay into two and can hide loitering (no track stitching).
- Repeat visits rest on class and colour, so are only probable. No plate reading or re-identification.
- A slow or plain-background camera drift may go unnoticed.
- Climbing, weapons and fire are not detected by YOLO. The vision model path is tested only with a stub.
- Zone JSON is editable in the UI, but coordinates still require camera-specific calibration and operator review.
- Database and processed images persist under the configured local paths; deployment-platform persistence is not verified.

# 12. Scaling to production (proposed, not built)
Edge or per-stream GPU inference; a message queue per drone; stateless rule workers with track state in Redis;
PostgreSQL partitioned by site and day; object storage for frames; push alerts with acknowledgement;
health monitoring and replay from the queue; camera-to-ground calibration before placing objects on a map.

# 13. AI tools and process
I used AI coding assistants across architecture design, implementation, debugging, and verification while keeping deterministic control over security logic:
- **Design separation:** I structured the pipeline around the principle *"models observe, rules decide, the agent explains from stored evidence"*—so vision/language models never invent alerts or alter SQLite rows.
- **Iterative prompt & verification workflow:** After AI generated the initial pipeline and Streamlit UI, I built `scripts/evaluate.py` to test rule thresholds, FPS sensitivity, and telemetry sync tolerances (selecting `600 ms` over `500 ms` after observing `15.5%` unmatched frames at `2 fps`).
- **Bugs caught and rewritten:** Testing uncovered that ORB camera-motion checks initially flagged walking people as camera drift (fixed by masking detected bounding boxes), plain backgrounds read as unstable (fixed to treat unmeasurable texture as steady), `sync.py` interpolation failed on `None` heading/speed channels in real UAV logs, `agent.py` dropped object filters on `"show all truck events"`, and `imgsz=960` missed small nadir vehicles in 1080p/4K drone frames (resolved at `1920 px`).
- **Grounded recommendations & Gemini fallback:** Added deterministic, evidence-linked operator recommendations on alert cards and in `Ask the analyst`, plus optional `gemini-3.5-flash-lite` tool routing and keyframe descriptions with `503`/`429` retry and offline fallback.

# 14. Next steps
Validate on real drone footage, drone-view detector weights with a clear licence, track stitching,
ground-plane calibration, operator feedback on false alarms.
