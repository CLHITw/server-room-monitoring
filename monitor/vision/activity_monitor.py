"""Server-room activity monitor: YOLOv8 detection + ByteTrack tracking + geometric rules.

Instead of storing hours of video, the monitor saves a snapshot and a warning record
only when something happens (person enters, operates a rack, sits at the console).

Usage:
    python -m monitor.vision.activity_monitor --source room.mp4 --zones zones.json --show
    python -m monitor.vision.activity_monitor --source 0            # webcam
    python -m monitor.vision.activity_monitor --source "<HLS url>"  # EZVIZ live stream

zones.json maps a rack name to a box in pixels, e.g. {"rack_A": [820, 180, 1180, 700]}.
"""
import argparse
import json
import logging
import os
from datetime import datetime
from typing import Dict

from monitor.vision.rules import Box, Detection, EventDebouncer, classify

log = logging.getLogger("activity")

MESSAGES = {
    "person_present": "person entered the server room",
    "operating_server": "person operating server {detail}",
    "using_server": "person using the server console",
}


def load_zones(path: str) -> Dict[str, Box]:
    if not path:
        return {}
    with open(path, encoding="utf-8") as fh:
        return {k: tuple(v) for k, v in json.load(fh).items()}


def main() -> None:
    parser = argparse.ArgumentParser(description="YOLOv8 server-room activity monitor")
    parser.add_argument("--source", default="0", help="video file, camera index or stream URL")
    parser.add_argument("--model", default="yolov8n.pt", help="any ultralytics detection model")
    parser.add_argument("--zones", default="", help="JSON file with server-rack regions")
    parser.add_argument("--conf", type=float, default=0.4)
    parser.add_argument("--snapshots", default="snapshots")
    parser.add_argument("--store", action="store_true", help="write warnings to MySQL")
    parser.add_argument("--show", action="store_true", help="display annotated video")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    import cv2
    from ultralytics import YOLO

    model = YOLO(args.model)
    zones = load_zones(args.zones)
    debouncer = EventDebouncer()
    os.makedirs(args.snapshots, exist_ok=True)
    source = int(args.source) if args.source.isdigit() else args.source

    # classes 0 = person, 56 = chair in COCO
    for result in model.track(source=source, stream=True, tracker="bytetrack.yaml",
                              classes=[0, 56], conf=args.conf, verbose=False):
        boxes = result.boxes
        ids = boxes.id.int().tolist() if boxes.id is not None else [-1] * len(boxes)
        detections = [
            Detection(result.names[int(c)], tuple(b), float(s), t)
            for b, c, s, t in zip(boxes.xyxy.tolist(), boxes.cls.tolist(),
                                  boxes.conf.tolist(), ids)
        ]
        frame = result.plot()
        for name, (x1, y1, x2, y2) in zones.items():
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 165, 255), 2)
            cv2.putText(frame, name, (int(x1), int(y1) - 6), cv2.FONT_HERSHEY_SIMPLEX,
                        0.6, (0, 165, 255), 2)

        for event in debouncer.update(classify(detections, zones)):
            now = datetime.now()
            message = MESSAGES[event.kind].format(detail=event.detail)
            snap = os.path.join(args.snapshots,
                                f"{now:%Y%m%d_%H%M%S}_{event.kind}_{event.track_id}.jpg")
            cv2.imwrite(snap, frame)
            log.info("%s (track %d) -> %s", message, event.track_id, snap)
            if args.store:
                from monitor import db
                db.insert_warning("camera", "info", message, f"{now:%Y-%m-%d %H:%M:%S}",
                                  snapshot=snap)

        if args.show:
            cv2.imshow("activity monitor", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break


if __name__ == "__main__":
    main()
