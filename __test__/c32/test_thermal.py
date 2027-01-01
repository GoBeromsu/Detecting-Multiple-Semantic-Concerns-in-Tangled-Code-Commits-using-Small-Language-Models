"""CPU fixtures for the same XML tags and units reported on Blackwell."""

from xml.etree import ElementTree as ET

import pytest

from RQ.SLM.c32.guard import Gate
from RQ.SLM.c32.thermal import read_heat, risk

from .test_guard import cool, sample


def test_thermal_xml() -> None:
    node = ET.fromstring("""<gpu>
        <fan_speed>30 %</fan_speed>
        <temperature>
            <gpu_temp_tlimit>27 C</gpu_temp_tlimit>
            <gpu_temp_max_gpu_tlimit_threshold>0 C</gpu_temp_max_gpu_tlimit_threshold>
            <gpu_temp_slow_tlimit_threshold>-2 C</gpu_temp_slow_tlimit_threshold>
            <gpu_temp_max_tlimit_threshold>-5 C</gpu_temp_max_tlimit_threshold>
        </temperature>
        <clocks_event_reasons>
            <clocks_event_reason_sw_thermal_slowdown>Not Active</clocks_event_reason_sw_thermal_slowdown>
            <clocks_event_reason_hw_thermal_slowdown>Not Active</clocks_event_reason_hw_thermal_slowdown>
        </clocks_event_reasons>
        <clocks_event_reasons_counters>
            <clocks_event_reasons_counters_sw_therm_slowdown>0 us</clocks_event_reasons_counters_sw_therm_slowdown>
            <clocks_event_reasons_counters_hw_therm_slowdown>0 us</clocks_event_reasons_counters_hw_therm_slowdown>
        </clocks_event_reasons_counters>
    </gpu>""")
    assert read_heat(node) == cool()
    for field in node.iter():
        if len(field):
            continue
        original = field.text
        field.text = "N/A"
        with pytest.raises((ValueError, RuntimeError)):
            read_heat(node)
        field.text = original
    active = node.find("clocks_event_reasons/clocks_event_reason_hw_thermal_slowdown")
    assert active is not None
    active.text = "Active"
    assert read_heat(node)["hw"]


def test_thermal_events_and_untrusted_evidence() -> None:
    normal = cool()
    for changes in (
        {"sw": True},
        {"hw": True},
        {"sw_us": 1},
        {"hw_us": 1},
        {"fan": 0},
        {"shutdown": -4},
        {"slowdown": 1},
        {"limit": 5},
        {"limit": -1},
    ):
        gate = Gate()
        assert gate.update(sample(0), 0)
        assert not gate.update(sample(1, temp=82, heat={**normal, **changes}), 1)
        assert gate.reason and gate.idle_from is None
    before = cool()
    before["sw_us"] = 1000
    assert "counters" in risk(normal, 70, before)[0]
    assert not risk(before, 70, before)[0]


def test_low_margin_must_be_sustained_and_is_device_relative() -> None:
    gate = Gate()
    data = cool()
    for step, margin in enumerate((10, 9, 8, 7, 6, 8, 7, 7, 6, 6)):
        data = data.copy()
        data["limit"] = margin
        ok = gate.update(sample(step, temp=82 if step < 3 else 83, heat=data), step)
        assert ok == (step < 9)
    assert gate.reason == "sustained low thermal margin"
    # Deliberately shift all reported limits. No absolute temperature is a trip point.
    changed = cool()
    changed.update(operating=2, shutdown=-4, slowdown=-1, limit=12)
    assert risk(changed, 83, None) == ("", False)
    changed["limit"] = 8
    assert risk(changed, 65, None)[0]
