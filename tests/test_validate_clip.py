import cv2
import numpy as np
import pytest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from validate_clip import camera_shift, read_samples


def make_video(path, shake):
    rng = np.random.default_rng(0)
    background = cv2.resize(rng.integers(0, 255, (60, 90), np.uint8), (900, 600), interpolation=cv2.INTER_NEAREST)
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (640, 360))
    for i in range(50):
        dx = shake * (i // 10)
        frame = cv2.cvtColor(background[100:460, 100 + dx:740 + dx], cv2.COLOR_GRAY2BGR).copy()
        frame[150:250, 10 + i * 8:50 + i * 8] = (0, 0, 255)     # a moving object
        out.write(frame)
    out.release()


@pytest.mark.parametrize("shake,stable", [(0, True), (20, False)])
def test_camera_stability(tmp_path, shake, stable):
    make_video(tmp_path / "v.avi", shake)
    samples, meta = read_samples(tmp_path / "v.avi", 1.0)
    shifts, failed = camera_shift(samples)
    assert meta["duration_s"] == 5.0 and len(samples) == 5 and failed == 0
    assert (np.percentile(shifts, 95) <= 0.01) is np.bool_(stable)


def test_corrupted_video_is_rejected(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(SystemExit):
        read_samples(bad, 1.0)
