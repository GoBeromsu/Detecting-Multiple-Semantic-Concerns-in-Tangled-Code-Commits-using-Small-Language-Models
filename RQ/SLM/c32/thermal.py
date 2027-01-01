"""Read driver-relative margins and thermal event counters from the existing XML."""

from __future__ import annotations

from typing import TypedDict
from xml.etree.ElementTree import Element

from .common import require


class Heat(TypedDict):
    limit: int
    operating: int
    slowdown: int
    shutdown: int
    fan: int
    sw: bool
    hw: bool
    sw_us: int
    hw_us: int


def read_heat(device: Element) -> Heat:
    def quantity(path: str, unit: str) -> int:
        value, symbol = device.findtext(path, "").split()
        require(symbol == unit, "invalid thermal unit")
        return int(value)

    def active(kind: str) -> bool:
        event = device.findtext(
            f"clocks_event_reasons/clocks_event_reason_{kind}_thermal_slowdown"
        )
        require(event in ("Active", "Not Active"), "unknown thermal event")
        return event == "Active"

    def counter(kind: str) -> int:
        return quantity(
            f"clocks_event_reasons_counters/clocks_event_reasons_counters_{kind}_therm_slowdown",
            "us",
        )

    return Heat(
        limit=quantity("temperature/gpu_temp_tlimit", "C"),
        operating=quantity("temperature/gpu_temp_max_gpu_tlimit_threshold", "C"),
        slowdown=quantity("temperature/gpu_temp_slow_tlimit_threshold", "C"),
        shutdown=quantity("temperature/gpu_temp_max_tlimit_threshold", "C"),
        fan=quantity("fan_speed", "%"),
        sw=active("sw"),
        hw=active("hw"),
        sw_us=counter("sw"),
        hw_us=counter("hw"),
    )


def thresholds(h: Heat) -> tuple[int, int, int]:
    return h["operating"], h["slowdown"], h["shutdown"]


def risk(h: Heat, degrees: int, previous: Heat | None) -> tuple[str, bool]:
    """Return an immediate stop reason and whether the low-margin band is active."""
    op, slow, off = thresholds(h)
    values = (degrees, h["fan"], h["sw_us"], h["hw_us"])
    if (
        not all(type(value) is int and value >= 0 for value in values)
        or not all(type(value) is int for value in (h["limit"], op, slow, off))
        or not off < slow < op
        or type(h["sw"]) is not bool
        or type(h["hw"]) is not bool
    ):
        return "invalid thermal telemetry", False
    if h["sw"] or h["hw"]:
        return "active thermal slowdown", False
    if previous is not None:
        if thresholds(previous) != thresholds(h):
            return "thermal thresholds changed", False
        if (h["sw_us"], h["hw_us"]) != (previous["sw_us"], previous["hw_us"]):
            return "thermal counters changed", False
    # Mirror the device-reported trip spans on the cool side of the operating limit.
    margin = h["limit"] - op
    reserve = op - off
    low = margin <= reserve + (op - slow)
    if h["fan"] == 0 and (degrees >= 82 or low):
        return "zero fan command under heat", low
    if margin <= reserve:
        return f"thermal margin {margin}C at reserve {reserve}C", low
    return "", low
