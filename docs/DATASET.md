# Dataset card

**Included sample clip:** `data/raw/meva_stationary_G339.avi` (~10.3 MiB, MEVA stationary G339 outdoor clip, CC BY 4.0) is included for reproducible fixed-camera testing. Large UAV files (`data/airlock/` and `meva_test_drone.mp4`) are excluded from the repository; the built-in demo uses scripted data.

## AirLock+ WACV 2026 UAV subset (`DJI_1005`, local `data/airlock/`)
- Source: https://huggingface.co/datasets/zhiyundeng/AirLock-WACV2026 (project: https://airlock-wacv2026.github.io/)
- Paper: *AirLock+: Scaling UAV-to-Satellite Image Registration for Target Geolocalization and Geospatial Augmented Reality* (Deng, Case, Sentis, WACV 2026).
- Licence: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) for AirLock+ flight video, telemetry, and calibration files. Basemap imagery in `reference-map/basemap/` (not downloaded in our minimal subset) carries separate provider terms (Mapbox, OpenStreetMap contributors, USDA NAIP).
- Exact files downloaded into `data/airlock/` (ignored by Git):
  - `uav-video/1080p/DJI_1005_1080p.mp4` (`385,206,106` bytes; 1920×1080 H.264, 59.94 fps, 238.35 s)
  - `telemetry/synchronized/DJI_1005.csv` (`2,232,018` bytes; 14,286 synchronized samples at ~60 Hz)
  - `telemetry/synchronized/manifest.csv` (`942` bytes)
  - `uav-video/calibration/dji_air2s_1080p.yaml` (`513` bytes; OpenCV intrinsics & `plumb_bob` distortion; no extrinsics/camera pose)
- Why `DJI_1005` was selected: lowest-altitude full-coverage 1080p sequence with both UAV and reference vehicle telemetry (`148.9–149.9 m` AGL, commercial strip & parking), keeping total download under 400 MB.
- Real vs unavailable fields: real drone `lat`, `lon`, `altitude_m` and Austin CDT timestamps (`UTC-05:00`) are stored (`is_simulated=0`, `source='airlock'`); drone heading/speed and camera extrinsics are absent (`NULL`), so object GPS coordinates are marked **unavailable**.

## MEVA aerial test clip
- Source: https://mevadata.org (S3 bucket `mevadata-public-01`)
- Licence: CC BY 4.0, http://mevadata.org/resources/MEVA-data-license.txt
- Actors gave informed consent (MEVA paper, arXiv 2012.00914); bystanders are not ruled out.
- Supplied clip: `meva_test_drone.mp4`, SHA-256 `6690843c8b4e8d1484f215468bfe24f102c5fa671a01113b59028126cade44c4`.
- Technical metadata: 35.10 seconds, 3840x2160, 29.97 fps, 1,052 decoded frames.
- Existing pipeline inference: 176 sampled frames, 261 detections (38 bus, 216 car, 7 truck), 23 tracker IDs.
- Separate validator at 2-second sampling: 18 frames, 67% with model detections, camera-shift p95 0.4743,
  automatic result `REVIEW`. The static-camera check failed. No people were detected at confidence >= 0.30.
- Rights/attribution are **not independently verified for this supplied file**. The MEVA website's general
  terms do not by themselves establish provenance of an arbitrary local clip. Obtain the file-level source
  and attribution before redistribution or publication.
- The contact sheet is `validation_meva_test_drone/contact_sheet.jpg`; detailed validator output is in
  `validation_meva_test_drone/report.json`. Inference rows are in `data/processed/meva-validation.db`.

Attribution to show once a clip is used:
> Video from the MEVA dataset by Kitware Inc. and IARPA, licensed under CC BY 4.0
> (http://creativecommons.org/licenses/by/4.0), provided without warranties. Source: mevadata.org.
> Changes: trimmed, resized and annotated. No endorsement is implied. Cite: Corona et al., WACV 2021.

For any redistributed clip, record its source key, duration, resolution, FPS, viewpoint, checksum, licence,
attribution, and manual validation result. The technical check above does not substitute for rights review.

## Rejected
VisDrone (non-commercial, academic use), VIRAT ground (redistribution limits), stock sites
(restrictions on showing identifiable people as wrongdoers).
