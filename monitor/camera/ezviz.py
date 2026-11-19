"""EZVIZ (Hikvision consumer cloud) Open API client: live-stream URL and clip recording.

The camera used in the thesis was an EZVIZ C6c. The flow is:
  1. POST /api/lapp/token/get             (AppKey + AppSecret -> accessToken, valid 7 days)
  2. POST /api/lapp/v2/live/address/get   (accessToken + device serial -> stream URL)
  3. OpenCV reads the stream, frames are downscaled and written to MP4
  4. ffmpeg re-encodes the clip to H.264 so browsers can play it on the dashboard

Usage:
    python -m monitor.camera.ezviz --seconds 10
"""
import argparse
import logging
import os
import shutil
import subprocess
import time
from typing import Optional

import requests

from monitor.config import CAMERA

log = logging.getLogger("ezviz")

API = "https://open.ys7.com/api/lapp"
HEADERS = {"Content-Type": "application/x-www-form-urlencoded"}


class EzvizError(RuntimeError):
    pass


def _post(path: str, data: dict) -> dict:
    resp = requests.post(f"{API}/{path}", data=data, headers=HEADERS, timeout=10)
    resp.raise_for_status()
    body = resp.json()
    if str(body.get("code")) != "200":
        raise EzvizError(f"{path}: {body.get('code')} {body.get('msg')}")
    return body["data"]


def get_access_token(app_key: str = CAMERA.app_key, app_secret: str = CAMERA.app_secret) -> str:
    if not app_key or not app_secret:
        raise EzvizError("EZVIZ_APP_KEY / EZVIZ_APP_SECRET are not set")
    return _post("token/get", {"appKey": app_key, "appSecret": app_secret})["accessToken"]


def get_stream_url(access_token: str, device_serial: str, protocol: int = 2) -> str:
    """protocol: 1 = ezopen, 2 = HLS, 3 = RTMP, 4 = FLV."""
    data = _post("v2/live/address/get", {
        "accessToken": access_token, "deviceSerial": device_serial,
        "protocol": protocol, "supportH265": 0,
    })
    return data["url"]


def record_clip(stream_url: str, out_path: str, seconds: float = 10, fps: int = 24,
                scale: float = 1 / 3) -> str:
    """Record `seconds` of the stream into `out_path` (downscaled to save storage)."""
    import cv2

    cap = cv2.VideoCapture(stream_url)
    if not cap.isOpened():
        raise EzvizError(f"cannot open stream {stream_url}")
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) * scale),
            int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) * scale))
    writer = cv2.VideoWriter(out_path, cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    start = time.time()
    try:
        while time.time() - start < seconds:
            ok, frame = cap.read()
            if ok:
                writer.write(cv2.resize(frame, size, interpolation=cv2.INTER_AREA))
    finally:
        writer.release()
        cap.release()
    return out_path


def to_browser_mp4(src: str, dst: str) -> Optional[str]:
    """Re-encode an OpenCV mp4v clip to H.264 so it plays in a <video> tag."""
    if shutil.which("ffmpeg") is None:
        log.warning("ffmpeg not found; keeping %s as is", src)
        return None
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", dst], check=True)
    return dst


def main() -> None:
    parser = argparse.ArgumentParser(description="Record a clip from the EZVIZ camera")
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--serial", default=CAMERA.device_serial)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    url = get_stream_url(get_access_token(), args.serial)
    os.makedirs(os.path.join(CAMERA.save_dir, "tmp"), exist_ok=True)
    stamp = str(int(time.time()))
    raw = record_clip(url, os.path.join(CAMERA.save_dir, "tmp", f"{stamp}.mp4"), args.seconds)
    final = to_browser_mp4(raw, os.path.join(CAMERA.save_dir, f"{stamp}.mp4")) or raw
    log.info("saved %s", final)


if __name__ == "__main__":
    main()
