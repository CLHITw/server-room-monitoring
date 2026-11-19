"""Thin MySQL access layer shared by the sensor collector and the vision pipeline."""
import logging
from contextlib import contextmanager
from typing import Iterator, Optional

from monitor.config import DB, DatabaseConfig

log = logging.getLogger(__name__)


@contextmanager
def connect(cfg: DatabaseConfig = DB) -> Iterator["pymysql.connections.Connection"]:
    import pymysql  # imported lazily so the ML / vision code runs without MySQL

    conn = pymysql.connect(host=cfg.host, port=cfg.port, user=cfg.user,
                           password=cfg.password, database=cfg.database,
                           charset="utf8mb4", autocommit=False)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def insert_reading(temperature: float, humidity: float, device_id: int, time: str,
                   battery_mv: Optional[int] = None) -> None:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO digit (temperature, humidity, device_id, time, battery_mv) "
            "VALUES (%s, %s, %s, %s, %s)",
            (temperature, humidity, device_id, time, battery_mv),
        )


def insert_warning(source: str, level: str, message: str, time: str,
                   device_id: Optional[int] = None, snapshot: Optional[str] = None) -> None:
    with connect() as conn, conn.cursor() as cur:
        cur.execute(
            "INSERT INTO warning (source, level, message, time, device_id, snapshot_path) "
            "VALUES (%s, %s, %s, %s, %s, %s)",
            (source, level, message, time, device_id, snapshot),
        )
    log.info("warning stored: [%s/%s] %s", source, level, message)
