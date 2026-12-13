"""Dataset gate: is this clip suitable for SkySentinel?

Usage:  python validate_clip.py sample.mp4
Writes: validation_<name>/report.json and contact_sheet.jpg
Licence and consent are checked by a person, not by this script.
"""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}  # COCO ids
MIN_DURATION_S = 60
MAX_DRIFT = 0.01          # p95 camera shift as a fraction of frame width
MIN_PERSON_PX = 30        # median box height, in the original frame
MIN_FRAMES_WITH_OBJECT = 0.3


def read_samples(path, every_s):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"Cannot open {path}: missing, corrupted or unsupported.")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0:
        raise SystemExit("Video reports no frame rate.")
    step, i, out = max(1, round(fps * every_s)), 0, []
    while cap.grab():
        if i % step == 0:
            ok, frame = cap.retrieve()
            if ok:
                out.append((i / fps, frame))
        i += 1
    cap.release()
    if not out:
        raise SystemExit("No frames could be decoded.")
    h, w = out[0][1].shape[:2]
    return out, {"fps": round(fps, 3), "width": w, "height": h, "frames": i, "duration_s": round(i / fps, 2)}


def camera_shift(samples, boxes=None):
    """Background movement of each sample relative to the first, as a fraction of width.
    RANSAC ignores moving people and cars as long as most features are background."""
    orb = cv2.ORB_create(1500)
    matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    boxes = boxes or [[] for _ in samples]

    def features(frame, objects):          # mask out people and vehicles: only background shows camera motion
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        scale = 640 / gray.shape[1]
        mask = np.full(gray.shape, 255, np.uint8)
        for x1, y1, x2, y2 in objects:
            mask[max(0, y1 - 10):y2 + 10, max(0, x1 - 10):x2 + 10] = 0
        return orb.detectAndCompute(cv2.resize(gray, None, fx=scale, fy=scale),
                                    cv2.resize(mask, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST))

    k0, d0 = features(samples[0][1], boxes[0])
    centre = np.array([320, 320 * samples[0][1].shape[0] / samples[0][1].shape[1]])
    shifts, failed = [], 0
    for (_, frame), objects in zip(samples[1:], boxes[1:]):
        k, d = features(frame, objects)
        matches = matcher.match(d0, d) if d0 is not None and d is not None else []
        matrix = None
        if len(matches) >= 10:
            a = np.float32([k0[m.queryIdx].pt for m in matches])
            b = np.float32([k[m.trainIdx].pt for m in matches])
            matrix, _ = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3)
        if matrix is None:
            failed += 1
            continue
        moved = matrix[:, :2] @ centre + matrix[:, 2]
        corner = matrix[:, :2] @ np.zeros(2) + matrix[:, 2]      # catches rotation and zoom
        shifts.append(max(np.linalg.norm(moved - centre), np.linalg.norm(corner)) / 640)
    return shifts, failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("video", type=Path)
    ap.add_argument("--every", type=float, default=2.0, help="seconds between sampled frames")
    ap.add_argument("--conf", type=float, default=0.3)
    ap.add_argument("--imgsz", type=int, default=1280)
    ap.add_argument("--weights", default="yolov8n.pt")
    args = ap.parse_args()

    samples, meta = read_samples(args.video, args.every)
    out_dir = Path(f"validation_{args.video.stem}")
    out_dir.mkdir(exist_ok=True)

    model = YOLO(args.weights)
    heights, counts, hit_frames, tiles, all_boxes = {}, {}, 0, [], []
    for t, frame in samples:
        result = model.predict(frame, conf=args.conf, imgsz=args.imgsz, classes=list(CLASSES), verbose=False)[0]
        hit_frames += len(result.boxes) > 0
        all_boxes.append([tuple(map(int, b)) for b in result.boxes.xyxy.tolist()])
        canvas = frame.copy()
        for box in result.boxes:
            name = CLASSES[int(box.cls)]
            x1, y1, x2, y2 = map(int, box.xyxy[0])
            counts[name] = counts.get(name, 0) + 1
            heights.setdefault(name, []).append(y2 - y1)
            cv2.rectangle(canvas, (x1, y1), (x2, y2), (0, 255, 255), 2)
            cv2.putText(canvas, f"{name} {float(box.conf):.2f}", (x1, max(15, y1 - 4)), 0, 0.6, (0, 255, 255), 2)
        tile = cv2.resize(canvas, (640, int(640 * meta["height"] / meta["width"])))
        cv2.putText(tile, f"t={t:.0f}s", (8, 24), 0, 0.7, (0, 0, 255), 2)
        tiles.append(tile)

    pick = [tiles[i] for i in np.linspace(0, len(tiles) - 1, min(12, len(tiles))).astype(int)]
    pick += [np.zeros_like(pick[0])] * (-len(pick) % 3)
    cv2.imwrite(str(out_dir / "contact_sheet.jpg"), np.vstack([np.hstack(pick[i:i + 3]) for i in range(0, len(pick), 3)]))

    shifts, failed = camera_shift(samples, all_boxes)
    drift = float(np.percentile(shifts, 95)) if shifts else None
    median_h = {k: int(np.median(v)) for k, v in heights.items()}
    share = hit_frames / len(samples)
    checks = {
        "duration": meta["duration_s"] >= MIN_DURATION_S - 0.5,
        "camera_stable": drift is not None and drift <= MAX_DRIFT and failed <= 0.1 * len(samples),
        "objects_present": share >= MIN_FRAMES_WITH_OBJECT,
        "person_size": median_h.get("person", 0) >= MIN_PERSON_PX,
    }
    report = {"file": args.video.name, "sha256": hashlib.sha256(args.video.read_bytes()).hexdigest(), **meta,
              "sampled_frames": len(samples), "settings": {"conf": args.conf, "imgsz": args.imgsz, "weights": args.weights},
              "detections": counts, "median_box_height_px": median_h, "share_frames_with_objects": round(share, 2),
              "camera_shift_p95": None if drift is None else round(drift, 4), "shift_unmeasured_frames": failed,
              "checks": checks, "automatic_result": "PASS" if all(checks.values()) else "REVIEW",
              "manual_checks": ["licence and attribution", "consent / identifiable people",
                                "entrance or parking area visible", "boxes on contact sheet are correct"]}
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
