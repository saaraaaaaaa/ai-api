import asyncio

import pytest

from ai_api.services.admission import (
    InferenceAdmissionController,
    InferenceOverloadedError,
    InferenceQueueTimeoutError,
)


@pytest.mark.asyncio
async def test_rejects_when_waiting_queue_is_full():
    controller = InferenceAdmissionController(1, 1, 2)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def occupy_slot():
        async with controller.slot():
            entered.set()
            await release.wait()

    first = asyncio.create_task(occupy_slot())
    await entered.wait()
    second = asyncio.create_task(occupy_slot())

    try:
        while controller._waiting != 1:
            await asyncio.sleep(0)

        with pytest.raises(InferenceOverloadedError):
            async with controller.slot():
                pass
    finally:
        release.set()
        await asyncio.gather(first, second)


@pytest.mark.asyncio
async def test_rejects_when_queue_wait_times_out():
    controller = InferenceAdmissionController(1, 1, 0.02)

    async with controller.slot():
        with pytest.raises(InferenceQueueTimeoutError):
            async with controller.slot():
                pass


@pytest.mark.asyncio
async def test_releases_capacity_after_request_finishes():
    controller = InferenceAdmissionController(1, 0, 1)

    async with controller.slot():
        assert controller._active == 1

    assert controller._active == 0

    async with controller.slot():
        assert controller._active == 1


@pytest.mark.asyncio
async def test_cancelled_waiter_does_not_consume_queue_capacity():
    controller = InferenceAdmissionController(1, 1, 2)
    entered = asyncio.Event()
    release = asyncio.Event()

    async def occupy_slot():
        async with controller.slot():
            entered.set()
            await release.wait()

    first = asyncio.create_task(occupy_slot())
    await entered.wait()

    async def wait_for_slot():
        async with controller.slot():
            pass

    waiter = asyncio.create_task(wait_for_slot())

    try:
        while controller._waiting != 1:
            await asyncio.sleep(0)

        waiter.cancel()

        with pytest.raises(asyncio.CancelledError):
            await waiter

        assert controller._waiting == 0
    finally:
        release.set()
        await first

    async with controller.slot():
        assert controller._active == 1
