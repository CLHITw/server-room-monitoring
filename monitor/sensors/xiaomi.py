"""Decoding of the Xiaomi Mijia BLE thermometer (LYWSD03MMC) GATT payload."""
from dataclasses import dataclass
from typing import Optional

# Characteristic that returns temperature / humidity / battery voltage.
DATA_CHAR_UUID = "ebe0ccc1-7a0a-4b0c-8a1a-6ff2997da3a6"


@dataclass(frozen=True)
class Reading:
    temperature: float          # degrees Celsius
    humidity: int               # relative humidity, %
    battery_mv: Optional[int]   # battery voltage in millivolts, if present


def decode(payload: bytes) -> Reading:
    """Decode the 5-byte payload: int16 temp/100 (LE), uint8 humidity, uint16 mV (LE)."""
    if len(payload) < 3:
        raise ValueError(f"payload too short: {payload!r}")
    temperature = int.from_bytes(payload[0:2], "little", signed=True) / 100
    humidity = payload[2]
    battery = int.from_bytes(payload[3:5], "little") if len(payload) >= 5 else None
    if not -40 <= temperature <= 85 or not 0 <= humidity <= 100:
        raise ValueError(f"reading out of sensor range: {temperature} C, {humidity} %")
    return Reading(temperature, humidity, battery)
