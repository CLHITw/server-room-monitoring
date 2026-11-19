"""Colour-based flame detection in HSV space.

A flame is reported only when bright red/orange pixels cover a minimum area for several
consecutive frames; this suppresses the false alarms that a single red LED or cable
would otherwise trigger. This is a heuristic baseline, not a substitute for a smoke
detector.

Usage:
    python -m monitor.vision.fire --source fire_test.mp4 --show
"""
import argparse
import logging

import numpy as np

log = logging.getLogger("fire")

LOWER = np.array([0, 120, 150])   # hue, saturation, value
UPPER = np.array([25, 255, 255])


def flame_fraction(frame_bgr: np.ndarray) -> float:
    import cv2

    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, LOWER, UPPER)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return float(np.count_nonzero(mask)) / mask.size


def main() -> None:
    import cv2

    parser = argparse.ArgumentParser(description="HSV flame detector")
    parser.add_argument("--source", default="0")
    parser.add_argument("--min-area", type=float, default=0.005, help="fraction of the frame")
    parser.add_argument("--min-frames", type=int, default=10)
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    streak = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        streak = streak + 1 if flame_fraction(frame) >= args.min_area else 0
        if streak == args.min_frames:
            log.warning("possible fire detected")
        if args.show:
            cv2.imshow("fire", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
