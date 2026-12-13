"""SIMULATED detections for demos and tests. No real footage is involved."""
import random

import cv2
import numpy as np

from ..models import Frame, Observation

SIZE = {"person": (0.04, 0.14), "car": (0.12, 0.10), "truck": (0.16, 0.13)}
# Each actor: class, colour, and paths as lists of (seconds, x, y) for the foot point.
ACTORS = [
    # blue truck: enters, waits, leaves, then a second visit
    ("truck", "blue", [[(5, .20, .80), (20, .70, .80), (35, .70, .80), (50, .20, .80)]]),
    ("truck", "blue", [[(130, .20, .80), (145, .70, .80), (160, .70, .80)]]),
    # a person waiting at the gate for 50 s
    ("person", None, [[(60, .15, .90), (70, .22, .80), (90, .25, .82), (110, .20, .85)]]),
    # a white car drives into the restricted bay
    ("car", "white", [[(150, .60, .60), (158, .80, .35), (175, .80, .35)]]),
    # a passer-by who only walks through the property
    ("person", None, [[(20, .90, .70), (32, .55, .65)]]),
]
# What a correct system should report for ACTORS with default thresholds at night.
EXPECTED = {("entry", "truck"): 2, ("exit", "truck"): 1, ("repeat_visit", "truck"): 1, ("loitering", "person"): 1,
            ("restricted_vehicle", "car"): 1}


def position(path, t):
    if not path[0][0] <= t <= path[-1][0]:
        return None
    for (t0, x0, y0), (t1, x1, y1) in zip(path, path[1:]):
        if t0 <= t <= t1:
            f = (t - t0) / (t1 - t0 or 1)
            return x0 + f * (x1 - x0), y0 + f * (y1 - y0)


def render(observations, t):
    img = np.full((360, 640, 3), 45, np.uint8)
    cv2.putText(img, f"SIMULATED SCENE  t={t:.0f}s", (10, 20), 0, 0.5, (0, 200, 255), 1)
    cv2.line(img, (288, 180), (288, 360), (200, 200, 200), 1)
    for o in observations:
        x1, y1, x2, y2 = (int(v * s) for v, s in zip(o.box, (640, 360, 640, 360)))
        fill = {"blue": (200, 90, 30), "white": (235, 235, 235)}.get(o.colour, (80, 170, 80))
        cv2.rectangle(img, (x1, y1), (x2, y2), fill, -1)
        cv2.putText(img, f"{o.cls} #{o.track_id}", (x1, y1 - 4), 0, 0.4, (255, 255, 255), 1)
    return img


def frames(duration=180, fps=2, dropout=0.0, seed=0, images=True, actors=ACTORS):
    """dropout: chance that an actor is missed in a frame. A miss longer than 3 s also gets a new ID."""
    rng = random.Random(seed)
    ids, missed, next_id = {}, {}, 0
    for n in range(int(duration * fps) + 1):
        t = n / fps
        obs = []
        for i, (cls, colour, paths) in enumerate(actors):
            p = position(paths[0], t)
            if p is None:
                continue
            if rng.random() < dropout:
                missed.setdefault(i, t)
                continue
            if i not in ids or (i in missed and t - missed[i] > 3):
                next_id += 1
                ids[i] = next_id
            missed.pop(i, None)
            w, h = SIZE[cls]
            x, y = p
            obs.append(Observation(ids[i], cls, 1.0, (x - w / 2, y - h, x + w / 2, y), colour))
        yield Frame(n, t, obs, render(obs, t) if images else None)
