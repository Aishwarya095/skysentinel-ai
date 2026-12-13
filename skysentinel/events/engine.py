"""Deterministic security rules over tracks. Durations come from timestamps, never frame counts."""
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, time

VEHICLES = {"car", "truck", "bus", "motorcycle"}


def inside(point, polygon) -> bool:
    x, y, hit = *point, False
    for (x1, y1), (x2, y2) in zip(polygon, polygon[1:] + polygon[:1]):
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            hit = not hit
    return hit


def side_of(point, line) -> int:
    """+1 / -1 for the two sides of the gate line, 0 if the point is beyond the segment's ends."""
    (x1, y1), (x2, y2) = line
    dx, dy = x2 - x1, y2 - y1
    along = ((point[0] - x1) * dx + (point[1] - y1) * dy) / (dx * dx + dy * dy)
    if not 0 <= along <= 1:
        return 0
    cross = dx * (point[1] - y1) - dy * (point[0] - x1)
    return -1 if cross > 0 else (1 if cross < 0 else 0)


def is_night(when: datetime, start: str, end: str) -> bool:
    a, b, t = time.fromisoformat(start), time.fromisoformat(end), when.time()
    return t >= a or t < b if a > b else a <= t < b


@dataclass
class Episode:
    start: float
    last: float
    seen: int = 1
    evidence: list = field(default_factory=list)   # (role, detection_key)
    event: dict | None = None


@dataclass
class Track:
    cls: str
    colours: Counter = field(default_factory=Counter)
    side: int = 0
    pending: tuple | None = None                   # (side, since, detection_key)

    @property
    def colour(self):
        return self.colours.most_common(1)[0][0] if self.colours else None


class Engine:
    def __init__(self, cfg: dict, sample_interval: float):
        self.rules, self.zones, self.line = cfg["rules"], cfg["zones"]["zones"], cfg["zones"]["gate_line"]
        self.gate_zone_name = next((zone["name"] for zone in self.zones if zone["type"] == "gate"), "main gate")
        self.interval = sample_interval
        self.tracks: dict[int, Track] = {}
        self.episodes: dict[tuple, Episode] = {}
        self.exits: list[dict] = []

    def update(self, t: float, when: datetime, observations: list, keys: list, stable: bool) -> list[dict]:
        """Returns newly raised events. `keys` identify the stored detections (the evidence)."""
        if not stable:                             # the view moved: image zones are no longer valid
            self.episodes.clear()
            for tr in self.tracks.values():
                tr.side, tr.pending = 0, None
            return []
        new = []
        night = is_night(when, **self.rules["night"])
        for o, key in zip(observations, keys):
            tr = self.tracks.setdefault(o.track_id, Track(o.cls))
            if o.colour:
                tr.colours[o.colour] += 1
            foot = ((o.box[0] + o.box[2]) / 2, o.box[3])
            for zone in self.zones:
                if not inside(foot, zone["points"]):
                    continue
                rule = None
                if zone["type"] == "gate" and o.cls == "person":
                    rule = "loitering"
                elif zone["type"] == "restricted" and o.cls in VEHICLES:
                    rule = "restricted_vehicle"
                elif zone["type"] == "protected" and night and (o.cls == "person" or o.cls in VEHICLES):
                    rule = "night_presence"
                if rule:
                    self._dwell(rule, zone, o, key, t, night, new)
            self._cross(tr, o, key, foot, t, new)
        return new

    def _dwell(self, rule, zone, o, key, t, night, new):
        p = self.rules[rule]
        k = (rule, zone["name"], o.track_id)
        ep = self.episodes.get(k)
        if ep is None or t - ep.last > p["max_gap_s"]:
            ep = self.episodes[k] = Episode(t, t, evidence=[("start", key)])
        else:
            ep.last, ep.seen = t, ep.seen + 1
        duration = ep.last - ep.start
        if ep.event:
            ep.event["end"] = t
            return
        ratio = ep.seen / (round(duration / self.interval) + 1)
        if duration + 1e-9 < p["seconds"] or ratio < p.get("min_observed_ratio", 0):
            return
        ep.evidence.append(("trigger", key))
        severity = {"loitering": "High" if night else "Medium", "restricted_vehicle": "High",
                    "night_presence": "High"}[rule]
        reason = {"loitering": f"In the {zone['name']} zone for {duration:.0f} s (threshold {p['seconds']} s), "
                               f"seen in {ratio:.0%} of sampled frames.",
                  "restricted_vehicle": f"Vehicle stayed {duration:.0f} s in the {zone['name']} zone.",
                  "night_presence": f"{o.cls.title()} present during night hours (simulated clock)."}[rule]
        ep.event = {"rule": rule, "zone": zone["name"], "track": o.track_id, "cls": o.cls, "start": ep.start,
                    "end": t, "severity": severity, "certainty": "observed", "reason": reason,
                    "evidence": list(ep.evidence)}
        new.append(ep.event)

    def _cross(self, tr, o, key, foot, t, new):
        side = side_of(foot, self.line["points"])
        if side == 0:
            tr.pending = None
            return
        if tr.side == side:
            tr.pending = None
            return
        if tr.pending is None or tr.pending[0] != side:
            tr.pending = (side, t, key)
        if t - tr.pending[1] < self.rules["line_crossing"]["confirm_s"]:
            return
        previous, tr.side, first_key = tr.side, side, tr.pending[2]
        tr.pending = None
        if previous == 0:                          # first sighting: we did not see it cross
            return
        kind = "entry" if side == self.line["inside_side"] else "exit"
        event = {"rule": kind, "zone": self.gate_zone_name, "track": o.track_id, "cls": o.cls, "start": t, "end": t,
                 "severity": "Info", "certainty": "observed", "reason": f"{o.cls.title()} crossed the gate line.",
                 "evidence": [("start", first_key), ("trigger", key)]}
        new.append(event)
        if o.cls not in VEHICLES:
            return
        if kind == "exit":
            self.exits.append({"cls": o.cls, "colour": tr.colour, "t": t})
            return
        earlier = [e for e in self.exits if e["cls"] == o.cls and e["colour"] and e["colour"] == tr.colour
                   and t - e["t"] >= self.rules["repeat_visit"]["min_gap_s"]]
        if earlier:
            new.append({**event, "rule": "repeat_visit", "severity": "Low", "certainty": "probable",
                        "reason": f"A {tr.colour} {o.cls} entered again after one left {t - earlier[-1]['t']:.0f} s "
                                  "earlier. Matching class and colour does not confirm it is the same vehicle."})
