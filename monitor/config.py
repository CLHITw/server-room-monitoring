"""Central configuration, read from environment variables (optionally a .env file).

Secrets never live in the source tree: copy `.env.example` to `.env` and fill it in.
"""
import os
from dataclasses import dataclass, field
from typing import List

try:  # python-dotenv is optional
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default)


def _env_list(name: str, default: str = "") -> List[str]:
    return [item.strip() for item in _env(name, default).split(",") if item.strip()]


@dataclass(frozen=True)
class DatabaseConfig:
    host: str = _env("DB_HOST", "localhost")
    port: int = int(_env("DB_PORT", "3306"))
    user: str = _env("DB_USER", "root")
    password: str = _env("DB_PASSWORD")
    database: str = _env("DB_NAME", "alarm")


@dataclass(frozen=True)
class SensorConfig:
    # Bluetooth MAC addresses of the Xiaomi thermometers, index = device id.
    mac_addresses: List[str] = field(default_factory=lambda: _env_list(
        "SENSOR_MACS",
        "a4:c1:38:12:28:46,a4:c1:38:88:d3:56,a4:c1:38:07:2e:2d,a4:c1:38:60:ec:ec",
    ))
    interval_s: float = float(_env("SENSOR_INTERVAL_S", "120"))
    reconnect_delay_s: float = float(_env("SENSOR_RECONNECT_S", "10"))
    connect_timeout_s: float = float(_env("SENSOR_TIMEOUT_S", "30"))


@dataclass(frozen=True)
class CameraConfig:
    app_key: str = _env("EZVIZ_APP_KEY")
    app_secret: str = _env("EZVIZ_APP_SECRET")
    device_serial: str = _env("EZVIZ_DEVICE_SERIAL")
    save_dir: str = _env("VIDEO_SAVE_DIR", "./recordings")


DB = DatabaseConfig()
SENSORS = SensorConfig()
CAMERA = CameraConfig()
