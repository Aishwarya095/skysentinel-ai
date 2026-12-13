"""AirLock+ WACV 2026 UAV dataset helpers (synchronized telemetry & camera intrinsics)."""
import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cv2

try:
    from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
except ImportError:  # pragma: no cover
    ZoneInfo = None
    ZoneInfoNotFoundError = Exception

AIRLOCK_DATASET_DIR = Path("data/airlock")
DEFAULT_SEQUENCE = "DJI_1005"


def austin_tz():
    """Return America/Chicago timezone when tzdata is available, else CDT (UTC-05:00)."""
    if ZoneInfo is not None:
        try:
            return ZoneInfo("America/Chicago")
        except ZoneInfoNotFoundError:
            pass
    return timezone(timedelta(hours=-5))


def sequence_paths(dataset_dir: Path = AIRLOCK_DATASET_DIR, sequence: str = DEFAULT_SEQUENCE) -> dict[str, Path]:
    root = Path(dataset_dir)
    return {
        "video": root / "uav-video" / "1080p" / f"{sequence}_1080p.mp4",
        "telemetry": root / "telemetry" / "synchronized" / f"{sequence}.csv",
        "manifest": root / "telemetry" / "synchronized" / "manifest.csv",
        "calibration": root / "uav-video" / "calibration" / "dji_air2s_1080p.yaml",
    }


def parse_timestamp(value: str) -> datetime:
    """Parse AirLock+ Austin local recording timestamp into a timezone-aware datetime."""
    dt = datetime.fromisoformat(value.strip())
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=austin_tz())
    return dt


def load_synchronized_csv(path: Path) -> tuple[list[dict], datetime]:
    """Parse AirLock+ synchronized telemetry CSV into drone telemetry samples and recording start time.

    Note: drone heading and drone speed are not present in AirLock+ UAV telemetry and remain None.
    Vehicle GPS is intentionally excluded here so drone position is never conflated with detected objects.
    """
    samples: list[dict] = []
    start_time: datetime | None = None
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            t = float(row["video_time_s"])
            if start_time is None and row.get("timestamp"):
                start_time = parse_timestamp(row["timestamp"]) - timedelta(seconds=t)
            lat_raw, lon_raw, alt_raw = row.get("drone_lat"), row.get("drone_lon"), row.get("drone_altitude_m")
            if not lat_raw or not lon_raw or not alt_raw:
                continue
            samples.append({
                "t": t,
                "lat": float(lat_raw),
                "lon": float(lon_raw),
                "altitude_m": float(alt_raw),
                "heading_deg": None,
                "speed_mps": None,
            })
    if not samples:
        raise ValueError(f"No valid drone telemetry rows found in {path}.")
    samples.sort(key=lambda item: item["t"])
    if start_time is None:
        start_time = datetime(2025, 8, 23, 0, 0, 0, tzinfo=austin_tz())
    return samples, start_time


def load_calibration_yaml(path: Path) -> dict | None:
    """Parse OpenCV FileStorage calibration YAML (intrinsics only; extrinsics/pose unavailable)."""
    path = Path(path)
    if not path.exists():
        return None
    fs = cv2.FileStorage(str(path), cv2.FILE_STORAGE_READ)
    if not fs.isOpened():
        return None
    try:
        k_node = fs.getNode("camera_matrix")
        d_node = fs.getNode("distortion_coefficients")
        k_mat = k_node.mat() if not k_node.empty() else None
        d_mat = d_node.mat() if not d_node.empty() else None
        return {
            "camera_name": fs.getNode("camera_name").string() or "DJI_Air_2S",
            "image_width": int(fs.getNode("image_width").real() or 1920),
            "image_height": int(fs.getNode("image_height").real() or 1080),
            "distortion_model": fs.getNode("distortion_model").string() or "plumb_bob",
            "camera_matrix": k_mat.tolist() if k_mat is not None else None,
            "distortion_coefficients": d_mat.flatten().tolist() if d_mat is not None else None,
            "extrinsics_available": False,
            "object_gps_available": False,
        }
    finally:
        fs.release()
