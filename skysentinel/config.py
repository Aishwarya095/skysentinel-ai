import hashlib
import json
import math
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def load(overrides: dict | None = None) -> dict:
    cfg = {n: yaml.safe_load((ROOT / "config" / f"{n}.yaml").read_text()) for n in ("settings", "rules", "zones")}
    for dotted, value in (overrides or {}).items():
        node = cfg
        *path, leaf = dotted.split(".")
        for key in path:
            node = node[key]
        node[leaf] = value
    return cfg


def validate_zone_config(value: dict) -> dict:
    """Validate editable normalized image-space zone polygons and gate-line settings."""
    if not isinstance(value, dict) or not isinstance(value.get("zones"), list) or not value["zones"]:
        raise ValueError("Zone configuration must contain a non-empty 'zones' list.")
    if not isinstance(value.get("gate_line"), dict):
        raise ValueError("Zone configuration must include a 'gate_line' object.")

    names = set()
    gate_count = 0
    for index, zone in enumerate(value["zones"], start=1):
        if not isinstance(zone, dict):
            raise ValueError(f"Zone {index} must be an object.")
        name, kind, points = zone.get("name"), zone.get("type"), zone.get("points")
        if not isinstance(name, str) or not name.strip() or name in names:
            raise ValueError(f"Zone {index} must have a unique, non-empty name.")
        names.add(name)
        if not isinstance(kind, str) or kind not in {"gate", "restricted", "protected"}:
            raise ValueError(f"Zone '{name}' type must be gate, restricted, or protected.")
        _validate_points(points, minimum=3, label=f"Zone '{name}' polygon")
        if kind == "gate":
            gate_count += 1
    if gate_count != 1:
        raise ValueError("Zone configuration must contain exactly one gate polygon for the configured gate line.")

    gate_line = value["gate_line"]
    _validate_points(gate_line.get("points"), minimum=2, maximum=2, label="Gate line")
    side = gate_line.get("inside_side")
    if not isinstance(side, int) or isinstance(side, bool) or side not in {-1, 1}:
        raise ValueError("Gate line 'inside_side' must be -1 or 1.")
    return value


def _validate_points(points, minimum: int, maximum: int | None = None, label="Geometry") -> None:
    if not isinstance(points, list) or len(points) < minimum or (maximum is not None and len(points) != maximum):
        requirement = f"exactly {maximum}" if maximum is not None else f"at least {minimum}"
        raise ValueError(f"{label} must contain {requirement} normalized [x, y] points.")
    parsed = []
    for point in points:
        if not isinstance(point, (list, tuple)) or len(point) != 2:
            raise ValueError(f"{label} points must be [x, y] pairs.")
        if any(isinstance(coordinate, bool) or not isinstance(coordinate, (int, float))
               or not math.isfinite(coordinate) or not 0 <= coordinate <= 1 for coordinate in point):
            raise ValueError(f"{label} coordinates must be finite numbers from 0 to 1.")
        parsed.append(tuple(point))
    if len(set(parsed)) < minimum:
        raise ValueError(f"{label} must contain at least {minimum} distinct points.")
    if maximum is None and len(parsed) >= 3:
        area2 = sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(parsed, parsed[1:] + parsed[:1]))
        if abs(area2) < 1e-9:
            raise ValueError(f"{label} must enclose a non-zero area.")


def rule_version(cfg: dict) -> str:
    """Declared version plus a hash, so an edited threshold can never hide behind an old version number."""
    blob = json.dumps([cfg["rules"], cfg["zones"], cfg["settings"].get("tracking", {})], sort_keys=True).encode()
    return f"{cfg['rules']['version']}+{hashlib.sha256(blob).hexdigest()[:8]}"
