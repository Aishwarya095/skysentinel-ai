from dataclasses import dataclass, field


@dataclass
class Observation:
    track_id: int
    cls: str
    confidence: float
    box: tuple            # x1, y1, x2, y2 normalised to the image: image space, never GPS
    colour: str | None = None


@dataclass
class Frame:
    number: int
    video_time: float     # seconds from the start of the video
    observations: list = field(default_factory=list)
    image: object = None  # BGR array, or None
    stable: bool = True
    camera_shift: float | None = None
