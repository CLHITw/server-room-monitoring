"""Lightweight scene-change alarm based on frame differencing (no model, runs on any CPU).

Useful as a first-stage trigger: only when the scene changes is the heavier YOLOv8
pipeline worth running.

Usage:
    python -m monitor.vision.motion --source room.mp4 --show
"""
import argparse
import logging

import numpy as np

log = logging.getLogger("motion")


def changed_fraction(prev_gray: np.ndarray, gray: np.ndarray, pixel_threshold: int = 25) -> float:
    """Fraction of pixels whose intensity changed by more than `pixel_threshold`."""
    import cv2

    diff = cv2.absdiff(prev_gray, gray)
    _, mask = cv2.threshold(diff, pixel_threshold, 255, cv2.THRESH_BINARY)
    return float(np.count_nonzero(mask)) / mask.size


def main() -> None:
    import cv2

    parser = argparse.ArgumentParser(description="Frame-difference scene-change alarm")
    parser.add_argument("--source", default="0")
    parser.add_argument("--fraction", type=float, default=0.01,
                        help="alarm when more than this fraction of pixels changes")
    parser.add_argument("--show", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    cap = cv2.VideoCapture(int(args.source) if args.source.isdigit() else args.source)
    prev = None
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        gray = cv2.GaussianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (21, 21), 0)
        if prev is not None:
            frac = changed_fraction(prev, gray)
            if frac > args.fraction:
                log.info("scene change: %.1f %% of pixels", 100 * frac)
        prev = gray
        if args.show:
            cv2.imshow("motion", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
