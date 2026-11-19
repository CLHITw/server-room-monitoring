"""Geometric rules that turn object detections into server-room activity events.

Thesis rules (section 3.4.2):
  * a person is detected                       -> "person entered the room"
  * a person stands in front of a server rack  -> "operating server"
  * a person overlaps a chair                  -> "using server" (sitting at the console)

COCO has no "server rack" class, so racks are configured as fixed regions of interest
(the camera is static). Chairs come from the detector (COCO class 56).
Pure functions only, so they are unit-tested without a GPU or a model.
"""
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

Box = Tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


def area(b: Box) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def intersection(a: Box, b: Box) -> float:
    return area((max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])))


def overlap_ratio(a: Box, b: Box) -> float:
    """Fraction of box `a` covered by box `b`."""
    return intersection(a, b) / area(a) if area(a) else 0.0


def feet_point(b: Box) -> Tuple[float, float]:
    """Bottom-centre of a person box: where the person stands on the floor."""
    return ((b[0] + b[2]) / 2, b[3])


def inside(point: Tuple[float, float], zone: Box) -> bool:
    return zone[0] <= point[0] <= zone[2] and zone[1] <= point[1] <= zone[3]


@dataclass(frozen=True)
class Detection:
    label: str
    box: Box
    confidence: float = 1.0
    track_id: int = -1


@dataclass(frozen=True)
class Event:
    kind: str       # "person_present" | "operating_server" | "using_server"
    track_id: int
    detail: str = ""


def classify(detections: Sequence[Detection], server_zones: Dict[str, Box],
             chair_overlap: float = 0.25) -> List[Event]:
    persons = [d for d in detections if d.label == "person"]
    chairs = [d for d in detections if d.label == "chair"]
    events: List[Event] = []
    for p in persons:
        events.append(Event("person_present", p.track_id))
        if any(overlap_ratio(c.box, p.box) >= chair_overlap for c in chairs):
            events.append(Event("using_server", p.track_id))
            continue
        for name, zone in server_zones.items():
            if inside(feet_point(p.box), zone):
                events.append(Event("operating_server", p.track_id, name))
                break
    return events


class EventDebouncer:
    """Emit an event only after it has been seen for `min_frames` consecutive frames
    and at most once per `cooldown_frames`, so a single noisy frame never raises an alarm."""

    def __init__(self, min_frames: int = 5, cooldown_frames: int = 250):
        self.min_frames = min_frames
        self.cooldown = cooldown_frames
        self.streak: Dict[Tuple[str, int], int] = {}
        self.last_fired: Dict[Tuple[str, int], int] = {}
        self.frame = 0

    def update(self, events: Iterable[Event]) -> List[Event]:
        self.frame += 1
        seen = {(e.kind, e.track_id): e for e in events}
        self.streak = {k: self.streak.get(k, 0) + 1 for k in seen}
        fired = []
        for key, event in seen.items():
            if (self.streak[key] >= self.min_frames
                    and self.frame - self.last_fired.get(key, -10 ** 9) >= self.cooldown):
                self.last_fired[key] = self.frame
                fired.append(event)
        return fired
