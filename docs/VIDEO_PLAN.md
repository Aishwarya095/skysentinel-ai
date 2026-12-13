# SkySentinel AI — seven-minute demo and video notes

## Verified video result

The supplied candidate `meva_test_drone.mp4` was opened and processed in the existing YOLOv8n + ByteTrack pipeline before this development pass. The recorded run is in `data/processed/meva-validation.db` (Run #1): 1,052 source frames, 35.10 seconds, 3840×2160 at 29.97 fps; 176 frames sampled at nominal 5 fps; 261 detection observations across 23 run-local tracker IDs.

| Class | Detection observations | Tracker IDs | Mean confidence | Observed range |
|---|---:|---|---:|---:|
| Bus | 38 | 49, 148 | 0.5461 | 0.3047–0.8275 |
| Car | 216 | 3, 14, 59, 80, 82, 83, 87, 94, 97, 98, 112, 120, 123, 126, 159, 160, 164, 177, 178 | 0.4881 | 0.3009–0.7955 |
| Truck | 7 | 15, 162 | 0.3632 | 0.3140–0.4179 |

The pipeline marked 170 of 176 sampled frames unstable; maximum estimated background shift was 1.7364 frame widths. Zone rules were suppressed on flagged frames. The run recorded no security events or alerts. The separate 18-frame validator measured a 0.4743 frame-width 95th-percentile shift and returned `REVIEW`. This clip demonstrates pretrained inference and camera-motion handling, not detector accuracy: it has not been hand-labeled, the model was not trained on MEVA, and the zones are not calibrated for this moving aerial view. The detector recorded no person, bicycle or motorcycle detections. See [DATASET.md](DATASET.md) for the hash, further methodology, rights notes and attribution.

Telemetry shown for that run is synthetic. Do not narrate it as aircraft GPS or flight-controller data. The candidate’s file-level provenance and redistribution rights still need review; do not include or publish the raw clip until that review is complete.

## Demo setup

Run the existing project environment:

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

The local candidate video is not bundled in the project. For the MEVA part of the demo, select the local authorized copy in **Analyse your own clip**. The dashboard’s default sample setting is 5 fps and upload processing is capped at 90 seconds. A video export is assembled from saved sampled frames, not every source frame.

## Seven-minute walkthrough (80% Demo / 20% Process)

| Time | Segment | Show | Explain |
|---|---|---|---|
| 0:00 | Demo (80%) | Live deployed app & simulated run banner | Problem & value: docked drone monitoring a property at midnight (`23:30`), generating real-time alerts, searchable frame index, and recommendations. |
| 0:45 | Demo (80%) | Alerts, evidence & recommendations | Inspect `loitering`, `restricted_vehicle`, `night_presence`, and `repeat_visit` alerts, evidence frames, operator recommendations, and Acknowledge/Resolve lifecycle. |
| 1:45 | Demo (80%) | Zone editor & Frames / Tracks | Show normalized polygon zone editing (saved per run), Original/Annotated frame toggling, track history (`first_seen`, `last_seen`, gaps), and Search filters. |
| 2:45 | Demo (80%) | Ask the analyst & follow-ups | Ask `"What objects were in the video?"`, `"Show all truck events"`, `"Which vehicle lasted the longest?"` → `"When was it first observed?"`, and `"What do you recommend?"` (grounded in SQLite, with optional Gemini routing). |
| 4:00 | Demo (80%) | Telemetry, exports & scaling | Show telemetry sync quality (`600 ms` tolerance), CSV & annotated MP4 exports, and the production scaling architecture (per-stream GPU, queue, Redis track state, partitioned Postgres, homography). |
| 5:15 | Process (20%) | Prompting, experiments & bugs caught | Walk through your initial problem breakdown, first prompt, `scripts/evaluate.py` ablations, bugs caught (ORB foreground masking, `imgsz=960` vs `1920` on aerial vehicles, `"truck events"` routing), and the passing `pytest` suite. |

## Claims to avoid

- Do not say the detector was trained on MEVA or that the clip proves precision, recall or ID-switch performance.
- Do not call generated telemetry real GPS or aircraft telemetry.
- Do not treat ByteTrack IDs as identities across runs or assert that class/colour proves a returning vehicle is the same vehicle.
- Do not claim zone rules were validated on this moving camera view; 170/176 sampled frames were flagged unstable.
- Do not describe the MP4 export as a full-rate reconstruction.
- Do not present the MEVA candidate as cleared for redistribution; rights review remains outstanding.

Security-rule unit fixtures use deterministic simulated observations. Those tests validate rule mechanics and evidence links only, not real-world security performance.
