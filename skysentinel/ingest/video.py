import shutil
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

ALLOWED_VIDEO_EXTENSIONS = (".mp4", ".avi", ".mov")


class VideoError(ValueError):
    pass


def validate_upload(upload, max_mb: int = 500) -> tuple[bool, str | None]:
    """Validate an uploaded video file before enabling analysis."""
    if upload is None:
        return False, None
    name = getattr(upload, "name", "") or ""
    suffix = Path(name).suffix.lower()
    if suffix not in ALLOWED_VIDEO_EXTENSIONS:
        return False, f"Unsupported format '{suffix or 'unknown'}'. Upload MP4, AVI, or MOV."
    size = getattr(upload, "size", None)
    if size is None and hasattr(upload, "getvalue"):
        size = len(upload.getvalue())
    if not size or size <= 0:
        return False, "Uploaded file is empty."
    if size > max_mb * 1024 * 1024:
        return False, f"File exceeds the {max_mb} MB upload limit."
    return True, None


def save_upload(upload, directory: Path) -> Path:
    """Persist an uploaded file-like object under a unique subdirectory, preserving its basename."""
    raw_name = Path(getattr(upload, "name", "") or "clip.mp4").name
    safe_name = raw_name if Path(raw_name).suffix else f"{raw_name}.mp4"
    run_dir = directory / f"upload_{datetime.now():%H%M%S%f}"
    run_dir.mkdir(parents=True, exist_ok=True)
    path = run_dir / safe_name
    if hasattr(upload, "seek") and hasattr(upload, "read"):
        upload.seek(0)
        with path.open("wb") as out:
            shutil.copyfileobj(upload, out)
    else:
        path.write_bytes(upload.getvalue())
    return path


def metadata(path) -> dict:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS)
    meta = {"fps": fps, "width": int(cap.get(3)), "height": int(cap.get(4))}
    ok = cap.isOpened() and fps and fps > 0 and cap.read()[0]
    meta["duration_s"] = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps if ok else 0
    cap.release()
    if not ok:
        raise VideoError(f"Cannot read video: {path}")
    return meta


def sample(path, sample_fps: float, max_seconds: float | None = None):
    """Yield (frame_number, video_time_s, image)."""
    fps = metadata(path)["fps"]
    step = max(1, round(fps / sample_fps))
    cap, i = cv2.VideoCapture(str(path)), 0
    try:
        while cap.grab():
            t = i / fps
            if max_seconds and t > max_seconds:
                break
            if i % step == 0:
                ok, image = cap.retrieve()
                if ok:
                    yield i, t, image
            i += 1
    finally:
        cap.release()


class Stability:
    """Has the background moved relative to the first frame? RANSAC ignores moving objects."""

    def __init__(self, max_shift: float):
        self.max_shift, self.ref = max_shift, None
        self.orb = cv2.ORB_create(1000)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    def shift(self, image, boxes=()) -> float | None:
        """boxes: normalised x1,y1,x2,y2 of detected objects, ignored so they are not mistaken for camera motion."""
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.resize(gray, (640, round(gray.shape[0] * 640 / gray.shape[1])))
        h_, w_ = gray.shape
        mask = np.full(gray.shape, 255, np.uint8)
        for x1, y1, x2, y2 in boxes:
            mask[max(0, int((y1 - .02) * h_)):int((y2 + .02) * h_), max(0, int((x1 - .02) * w_)):int((x2 + .02) * w_)] = 0
        kp, des = self.orb.detectAndCompute(gray, mask)
        if self.ref is None:
            self.ref = (kp, des, gray.shape)
            return 0.0
        k0, d0, (h, w) = self.ref
        matches = self.matcher.match(d0, des) if d0 is not None and des is not None else []
        if len(matches) < 10:
            return None
        a = np.float32([k0[m.queryIdx].pt for m in matches])
        b = np.float32([kp[m.trainIdx].pt for m in matches])
        m, _ = cv2.estimateAffinePartial2D(a, b, method=cv2.RANSAC, ransacReprojThreshold=3)
        if m is None:
            return None
        points = np.array([[0, 0], [w / 2, h / 2], [w, h]], float)
        return float(np.max(np.linalg.norm(points @ m[:, :2].T + m[:, 2] - points, axis=1)) / w)

    def stable(self, image, boxes=()) -> bool:
        s = self.shift(image, boxes)
        # None means too little background texture to judge. We then assume the drone is still hovering,
        # otherwise a plain surface would silently disable every alert.
        return s is None or s <= self.max_shift
