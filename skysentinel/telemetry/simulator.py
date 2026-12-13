"""SIMULATED drone telemetry for a hovering drone. Not measurements from any aircraft."""
import random


def generate(duration_s: float, cfg: dict) -> list[dict]:
    rng = random.Random(cfg["seed"])
    step, out, i = 1.0 / cfg["rate_hz"], [], 0
    while i * step <= duration_s + step:
        t = i * step + rng.uniform(-cfg["jitter_ms"], cfg["jitter_ms"]) / 1000
        i += 1
        if rng.random() < cfg["dropout"]:
            continue
        out.append({"t": t, "lat": 15.36840 + rng.gauss(0, 2e-6), "lon": 75.12400 + rng.gauss(0, 2e-6),
                    "altitude_m": 30 + rng.gauss(0, 0.2), "heading_deg": (90 + rng.gauss(0, 0.5)) % 360,
                    "speed_mps": abs(rng.gauss(0, 0.05))})
    return out
