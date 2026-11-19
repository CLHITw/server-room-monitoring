"""Collect readings from several Xiaomi BLE thermometers concurrently and store them in MySQL.

Each sensor runs in its own asyncio task with automatic reconnection, so one sensor
dropping out (battery, range, interference) never stops the others.

Usage:
    python -m monitor.sensors.collector            # all configured sensors
    python -m monitor.sensors.collector 0 2        # only sensors 0 and 2
    python -m monitor.sensors.collector --dry-run  # print readings, do not write to MySQL
"""
import argparse
import asyncio
import logging
from datetime import datetime
from typing import Iterable

from monitor.config import SENSORS
from monitor.sensors.xiaomi import DATA_CHAR_UUID, decode

log = logging.getLogger("collector")


async def poll_sensor(mac: str, device_id: int, dry_run: bool = False) -> None:
    from bleak import BleakClient

    while True:
        try:
            async with BleakClient(mac, timeout=SENSORS.connect_timeout_s) as client:
                log.info("sensor %d (%s) connected", device_id, mac)
                while client.is_connected:
                    payload = await client.read_gatt_char(DATA_CHAR_UUID)
                    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                    try:
                        r = decode(bytes(payload))
                    except ValueError as exc:
                        log.warning("sensor %d: bad payload (%s)", device_id, exc)
                    else:
                        log.info("sensor %d: %.2f C, %d %%RH, battery %s mV",
                                 device_id, r.temperature, r.humidity, r.battery_mv)
                        if not dry_run:
                            from monitor import db
                            await asyncio.to_thread(db.insert_reading, r.temperature,
                                                    r.humidity, device_id, now, r.battery_mv)
                    await asyncio.sleep(SENSORS.interval_s)
        except Exception as exc:  # connection lost, device out of range, DB error ...
            log.warning("sensor %d disconnected: %s; retrying in %.0f s",
                        device_id, exc, SENSORS.reconnect_delay_s)
            await asyncio.sleep(SENSORS.reconnect_delay_s)


async def run(ids: Iterable[int], dry_run: bool) -> None:
    macs = SENSORS.mac_addresses
    await asyncio.gather(*(poll_sensor(macs[i], i, dry_run) for i in ids))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ids", nargs="*", type=int, help="sensor indices (default: all)")
    parser.add_argument("--dry-run", action="store_true", help="do not write to MySQL")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ids = args.ids or range(len(SENSORS.mac_addresses))
    asyncio.run(run(ids, args.dry_run))


if __name__ == "__main__":
    main()
