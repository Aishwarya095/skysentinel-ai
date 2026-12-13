"""Match video time to telemetry time, and report how good the match was."""
from bisect import bisect_left

import numpy as np

FIELDS = ("lat", "lon", "altitude_m", "heading_deg", "speed_mps")


def match(samples: list[dict], video_time: float, method="nearest", tolerance_ms=500, offset_ms=0) -> dict:
    """samples sorted by 't'. Returns status (matched | interpolated | missing), gap_ms and source indexes."""
    target = video_time + offset_ms / 1000
    missing = {"status": "missing", "gap_ms": None, "a": None, "b": None, "values": None}
    if not samples:
        return missing
    i = bisect_left([s["t"] for s in samples], target)
    near = min((j for j in (i - 1, i) if 0 <= j < len(samples)), key=lambda j: abs(samples[j]["t"] - target))
    gap = abs(samples[near]["t"] - target) * 1000
    if method == "interpolate" and 0 < i < len(samples) and gap > 1:
        s0, s1 = samples[i - 1], samples[i]
        if (s1["t"] - s0["t"]) * 1000 <= 2 * tolerance_ms:
            f = (target - s0["t"]) / (s1["t"] - s0["t"])
            values = {}
            for k in FIELDS:
                if k == "heading_deg":
                    continue
                v0, v1 = s0.get(k), s1.get(k)
                values[k] = None if v0 is None or v1 is None else v0 + f * (v1 - v0)
            h0, h1 = s0.get("heading_deg"), s1.get("heading_deg")
            values["heading_deg"] = (
                None if h0 is None or h1 is None
                else (h0 + f * ((h1 - h0 + 180) % 360 - 180)) % 360
            )
            return {"status": "interpolated", "gap_ms": gap, "a": i - 1, "b": i, "values": values}
    if gap > tolerance_ms:
        return {**missing, "gap_ms": gap}
    return {"status": "matched", "gap_ms": gap, "a": near, "b": None, "values": {k: samples[near].get(k) for k in FIELDS}}


def quality(matches: list[dict]) -> dict:
    n = len(matches) or 1
    gaps = [m["gap_ms"] for m in matches if m["status"] != "missing"]
    out = {s: round(100 * sum(m["status"] == s for m in matches) / n, 1) for s in ("matched", "interpolated", "missing")}
    for name, q in (("median_gap_ms", 50), ("p95_gap_ms", 95), ("max_gap_ms", 100)):
        out[name] = round(float(np.percentile(gaps, q)), 1) if gaps else None
    return out
