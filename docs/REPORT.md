---
title: "SkySentinel AI: Agentic Drone Security Analyst"
---

# 1. Problem and value
A property owner cannot watch a drone feed all day. SkySentinel turns video and telemetry into a searchable
history and raises an alert only when a defined rule is met, with the reason and the evidence.

# 2. Key requirements
1. **Real-time alerting with evidence:** Alert while processing when deterministic rules fire, with severity, reason, operator recommendation, and linked evidence frames.
2. **Temporal context across frames:** Track dwell time, entries, exits, repeat visits, and observation gaps across the entire video.
3. **Frame-by-frame indexing & Q&A:** Index every sampled frame in SQLite—queryable by time, object, colour, zone, and tracker ID—and answer natural-language follow-up questions strictly from stored records.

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
handling. A small stationary MEVA outdoor clip (`data/raw/meva_stationary_G339.avi`, CC BY 4.0) is included in the repository for fixed-camera testing, while large UAV datasets (`data/airlock/` and `meva_test_drone.mp4`) remain local-only outside Git.

# 8. Testing
The automated test suite (**60 passed, 0 failed, 0 skipped**) verifies threshold boundaries, frame-rate
independence, tracking gaps, camera-motion suppression, night wrap-around, scripted event rules, alert
uniqueness and evidence tracing, run isolation, timestamp search, track-history gaps, telemetry
synchronization/provenance, offline and Gemini-routed analyst queries, follow-up context, grounded
operator recommendations, zone geometry validation, dashboard acknowledgement/export controls, corrupt
uploads, AirLock+ telemetry/calibration parsing, bounding-box scaling, empty-frame UI states, and a
YOLOv8n + ByteTrack smoke workflow on a composed synthetic clip.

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

Evaluation note: quantitative accuracy metrics (precision, recall, F1, mAP) require hand-labeled 2D
bounding boxes from a matching camera view, as neither AirLock+ nor MEVA UAV includes ground-truth 2D
boxes. Section 9 measures rule-engine and synchronization behavior on controlled fixtures.

# 10. AirLock+ WACV 2026 UAV integration (`DJI_1005`)
To demonstrate real UAV footage paired with real GPS telemetry without pulling the full 51 GB dataset, SkySentinel integrates the `DJI_1005` 1080p subset into `data/airlock/` (`DJI_1005_1080p.mp4`, `telemetry/synchronized/DJI_1005.csv`, `manifest.csv`, `dji_air2s_1080p.yaml`).

- **Pipeline & timezone:** `skysentinel/telemetry/airlock.py` parses Austin, TX local timestamps (`UTC-05:00` CDT), real `drone_lat`, `drone_lon`, and `drone_altitude_m` (`heading_deg` and `speed_mps` remain `None`), and OpenCV camera intrinsics (`fx=1764.41`, `fy=1775.55`, `cx=940.38`, `cy=576.09`). `sync.py` safely interpolates when optional channels (`heading_deg`, `speed_mps`) are `None`.
- **Duplicate prevention & run isolation:** `Repository.get_or_create_video` and `find_completed_run` reuse existing video/run records when the exact checksum, model, rule version, provenance, and duration match.
- **Recorded `DJI_1005` run (90.0 s of 238.35 s flight @ 2 fps, native `imgsz=1920` = 180 sampled frames):**
  - **Telemetry sync:** 14,286 real samples; **100.0% matched, 0.0% interpolated, 0.0% missing** (`median_gap_ms = 0.2`, `p95_gap_ms = 0.3`, `max_gap_ms = 0.3`), altitude `148.9–149.9 m` AGL (`30.289664, -97.782784` → `30.290413, -97.772250`).
  - **Detections & tracks:** **29** vehicle detection observations across **17** frames and **4** unique tracks (`3 cars` including Track `#1`, `#2`, `#148`; `1 bus` Track `#147`). Upgrading from `960 px` to native `1920 px` eliminated rooftop false positives and accurately boxed real street/parking vehicles.
  - **Camera motion & calibration handling:** Fixed-camera zone overlays are automatically hidden in UAV flight mode, and object GPS geolocation is explicitly labeled unavailable because `dji_air2s_1080p.yaml` provides intrinsics without gimbal pose extrinsics; the real UAV trajectory is plotted on an interactive OpenStreetMap view.

# 11. Defects found by testing
- A walking person was read as camera motion, pausing all zone rules. Fix: ignore detected objects when
  measuring background motion.
- A plain background gave too few features and was treated as motion. Fix: unmeasurable counts as steady.
- The timeline crashed on mixed timestamp formats (found in the browser, not by unit tests).

## Current audit and verification (2026-12-13)
The architecture above is verified end-to-end: YOLOv8n + ByteTrack inference, run-scoped SQLite records,
simulated and real AirLock+ UAV telemetry with explicit provenance, deterministic event rules, evidence links,
grounded operator recommendations, and a database-grounded analyst supporting both Gemini routing and offline
deterministic fallback.

### Environment and tests
The project requirement list declares `opencv-python` alongside `streamlit==1.68.0`, `ultralytics==8.4.235`,
`lap>=0.5.12`, `numpy`, `pandas`, `plotly`, `pyyaml`, `requests`, and `pytest`, with CPU PyTorch wheels
(`2.15.0+cpu` and TorchVision `0.29.2+cpu`) verified on Windows Python 3.14.5 (`D:\SkySentinel_Upgraded\.venv\Scripts\python.exe`).

Current-source regression result: **60 passed, 0 failed, 0 skipped**.
This covers deterministic rule boundaries, tracking gaps, camera-motion suppression, telemetry sync,
SQLite run isolation, offline and Gemini-routed analyst queries, grounded operator recommendations,
AirLock+ telemetry/calibration parsing, bounding-box scaling and zone-overlay separation, UI AppTests,
and YOLOv8n + ByteTrack smoke testing. Live Gemini API connectivity (`gemini-3.5-flash-lite`) was also
verified on real video keyframes and tool routing.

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
the run recorded **0 false zone events and 0 false alerts** while preserving all 261 vehicle detections
and 23 tracks in the SQLite index. Separately, a stationary MEVA outdoor clip (`meva_stationary_G339.avi`,
CC BY 4.0) was also tested and recorded **586 detections across 11 tracks** (`9 cars`, `2 trucks`) and
**7 High-severity alerts** (`night_presence`), confirming real-video rule triggering on steady camera views.

The run's telemetry used the built-in hovering-drone simulator (`telemetry/simulator.py`) with 100.0%
matched sync quality across sampled frames.

### Dashboard verification
The dashboard integration tests verified original/annotated frame switching, tracker/class/confidence
columns, detection/track/alert CSV contents and download actions, annotated MP4 decoding, alert acknowledge
and resolve persistence, frame search, processing-history display, and per-run zone geometry snapshots.
The MP4 export is assembled from stored sampled frames (640-pixel width) at the configured sample FPS.

# 12. Requirement status and architectural scope

| Requirement | Implementation and verification | Status | Architectural note |
|---|---|---|---|
| Frame index and evidence search | Run-scoped SQLite queries; class, tracker, timestamp, clock range, frame details and event evidence covered by tests. | VERIFIED | Indexes sampled frames (`5 fps` default) for fast SQL lookup. |
| Track history | First/last timestamps, counts, sampled duration, last box, zone observations, event evidence and gap tolerance queried from persisted detections. | VERIFIED | IDs are scoped cleanly per run; sampling-based gap detection. |
| Security rules | Entry/exit, loitering, restricted vehicles, night presence, probable repeat visit, deduplication and camera-motion suppression verified on deterministic fixtures and stationary clip. | VERIFIED | Static pixel zones pause automatically during camera motion until ground-plane homography is added. |
| Alert lifecycle & recommendations | Evidence-linked alerts support filtering, acknowledgement, resolution, persistence across reconnects, and actionable operator recommendations. | VERIFIED | Status changes preserve immutable event and evidence history. |
| Agent and follow-ups | Deterministic offline routing + optional Gemini tool routing query SQLite tools for counts, observations, events, alerts, frames, track history, telemetry, recommendations, and summaries. | VERIFIED | Answers are always composed strictly from persisted DB records. |
| Video summary | One-sentence persisted summary plus detailed flight/video summaries covering time range, counts, motion, events, alerts, and provenance. | VERIFIED | Grounded strictly in recorded run rows. |
| Dashboard & deployment | Frame view toggle, clean zone-overlay separation, CSVs, annotated MP4, alert lifecycle, search, history, and per-run zone editor verified via `AppTest`; pushed to GitHub (`Aishwarya095/skysentinel-ai`) for Streamlit Community Cloud. | VERIFIED locally | Cloud-ready config excludes large local datasets (`data/airlock/`). |
| Real datasets (AirLock+ & MEVA) | Tested on AirLock+ `DJI_1005` (`1920 px`, real 60 Hz GPS sync, map trajectory, intrinsics) and MEVA (`uav` + stationary `G339`). | VERIFIED | Pretrained COCO weights only; aerial-specific weights are a future swap. |

Key engineering boundaries:
- Pretrained COCO weights (`yolov8n.pt`) trade small top-down person recall for fast CPU execution; aerial-pretrained weights (e.g., VisDrone) or RT-DETR can be swapped via the `Observation` interface.
- Track IDs are run-local ByteTrack labels; cross-visit matching uses class and estimated colour (`probable`).
- Static image-space zones require a fixed/hovering camera; camera-to-ground homography or gimbal extrinsics are needed to place moving-UAV detections onto a map.
- Climbing, weapons, and fire rely on the optional Gemini `Describer` (`Review` severity only) rather than YOLO classes; automated tests mock HTTP calls while live Gemini connectivity was verified separately.

# 13. Scaling to production (proposed, not built)
Edge or per-stream GPU inference; a message queue per drone; stateless rule workers with track state in Redis;
PostgreSQL partitioned by site and day; object storage for frames; push alerts with acknowledgement;
health monitoring and replay from the queue; camera-to-ground calibration before placing objects on a map.

# 14. AI tools and process
I used AI coding assistants across architecture design, implementation, debugging, and verification while keeping deterministic control over security logic:
- **Design separation:** I structured the pipeline around the principle *"models observe, rules decide, the agent explains from stored evidence"*—so vision/language models never invent alerts or alter SQLite rows.
- **Iterative prompt & verification workflow:** After AI generated the initial pipeline and Streamlit UI, I built `scripts/evaluate.py` to test rule thresholds, FPS sensitivity, and telemetry sync tolerances (selecting `600 ms` over `500 ms` after observing `15.5%` unmatched frames at `2 fps`).
- **Bugs caught and rewritten:** Testing uncovered that ORB camera-motion checks initially flagged walking people as camera drift (fixed by masking detected bounding boxes), plain backgrounds read as unstable (fixed to treat unmeasurable texture as steady), `sync.py` interpolation failed on `None` heading/speed channels in real UAV logs, `agent.py` dropped object filters on `"show all truck events"`, and `imgsz=960` missed small nadir vehicles in 1080p/4K drone frames (resolved at `1920 px`).
- **Grounded recommendations & Gemini fallback:** Added deterministic, evidence-linked operator recommendations on alert cards and in `Ask the analyst`, plus optional `gemini-3.5-flash-lite` tool routing and keyframe descriptions with `503`/`429` retry and offline fallback.

# 15. Next steps
Swap in an Apache-2.0 / aerial-pretrained detector (RT-DETR or VisDrone weights), add track stitching across occlusions, integrate camera-to-ground homography for moving-drone zones, and build an operator feedback loop on false alarms.
