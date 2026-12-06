"""An endless stream through a plan: each step handles each item once, as it arrives."""

import asyncio
import itertools
from collections.abc import AsyncIterator

from annchain import Plan, TypedPort, register_type, step

EVENTS = register_type("stream-tests:events-v1", lambda value: isinstance(value, AsyncIterator))
log: list[tuple[str, float]] = []


@step("tests:stream_sensor", inputs={}, outputs={"readings": TypedPort(EVENTS)}, impl="test")
def sensor(*, period=0.0):
    async def readings():
        for i in itertools.count():  # never ends
            await asyncio.sleep(period)  # wait for the next reading
            log.append(("read", i))
            yield i

    return readings()


@step(
    "tests:stream_calibrate",
    inputs={"readings": TypedPort(EVENTS)},
    outputs={"calibrated": TypedPort(EVENTS)},
    impl="test",
)
def calibrate(readings, *, offset=0.5):
    async def calibrated():
        async for r in readings:
            await asyncio.sleep(0)  # e.g. fetch a calibration table
            log.append(("calibrate", r))
            yield r + offset

    return calibrated()


@step(
    "tests:stream_alert", inputs={"calibrated": TypedPort(EVENTS)}, outputs={"alerts": TypedPort(EVENTS)}, impl="test"
)
def alert(calibrated, *, above=3):
    async def alerts():
        async for v in calibrated:
            log.append(("check", v))
            if v > above:
                yield v

    return alerts()


def test_an_endless_stream_flows_item_by_item_through_a_plan():
    log.clear()
    steps = [
        {"step": sensor, "inputs": {}},
        {"step": calibrate, "inputs": {"readings": "readings"}},
        {"step": alert, "inputs": {"calibrated": "calibrated"}},
    ]
    state = Plan({}, steps).run()
    assert log == []  # the plan only connects the steps; nothing is read until someone iterates

    async def first(n):
        out = []
        async for v in state["alerts"]:
            out.append(v)
            if len(out) == n:
                return out  # asyncio.run closes the generators when the loop ends

    assert asyncio.run(first(2)) == [3.5, 4.5]
    assert log[:3] == [("read", 0), ("calibrate", 0), ("check", 0.5)]  # one item at a time, through every step
    assert log[-3:] == [("read", 4), ("calibrate", 4), ("check", 4.5)]
    assert len(log) == 15  # five readings, each visited each step once; the sensor stopped when the reader did
