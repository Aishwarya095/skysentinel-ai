"""YOLO detection with ByteTrack. Tracker IDs are per-run labels, not real-world identities."""
from collections import Counter

import cv2
import numpy as np

from ..ingest import video
from ..models import Frame, Observation

COCO = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def colour_of(image, box) -> str | None:
    """Rough dominant colour of the middle of a vehicle box. An estimate, not an identification."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    crop = image[int(y1 + h * .3):int(y2 - h * .25), int(x1 + w * .2):int(x2 - w * .2)]
    if crop.size < 300:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    hue, sat, val = hsv[:, 0].astype(int), hsv[:, 1], hsv[:, 2]
    names = np.full(len(hsv), "grey", dtype=object)
    names[val > 180] = "white"
    names[val < 60] = "black"
    chroma = (sat > 80) & (val >= 60)
    for lo, hi, name in ((0, 10, "red"), (10, 22, "orange"), (22, 35, "yellow"), (35, 85, "green"),
                         (85, 135, "blue"), (135, 170, "purple"), (170, 181, "red")):
        names[chroma & (hue >= lo) & (hue < hi)] = name
    name, n = Counter(names).most_common(1)[0]
    return name if n / len(names) >= 0.4 else None


class YoloTracker:
    def __init__(self, cfg: dict):
        from ultralytics import YOLO   # imported late so the simulated demo starts without torch
        self.cfg = cfg["settings"]["detector"]
        self.video_cfg = cfg["settings"]["video"]
        self.model = YOLO(self.cfg["weights"])

    def frames(self, path):
        stability = video.Stability(self.video_cfg["max_camera_shift"])
        if self.model.predictor:       # reset tracker state between videos
            self.model.predictor = None
        for number, t, image in video.sample(path, self.video_cfg["sample_fps"], self.video_cfg["max_seconds"]):
            r = self.model.track(image, persist=True, tracker="bytetrack.yaml", conf=self.cfg["confidence"],
                                 imgsz=self.cfg["imgsz"], classes=list(COCO), verbose=False)[0]
            h, w = image.shape[:2]
            obs = []
            if r.boxes.id is not None:
                for xyxy, tid, cls, conf in zip(r.boxes.xyxy.tolist(), r.boxes.id.tolist(),
                                                r.boxes.cls.tolist(), r.boxes.conf.tolist()):
                    name = COCO[int(cls)]
                    colour = colour_of(image, xyxy) if name not in ("person", "bicycle") else None
                    x1, y1, x2, y2 = xyxy
                    obs.append(Observation(int(tid), name, float(conf), (x1 / w, y1 / h, x2 / w, y2 / h), colour))
            shift = stability.shift(image, [o.box for o in obs])
            stable = shift is None or shift <= self.video_cfg["max_camera_shift"]
            yield Frame(number, t, obs, image, stable, shift)
