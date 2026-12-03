# -*- coding: utf-8 -*-
"""Test the inbox consumer lease with a manually driven heartbeat."""

import asyncio
from types import SimpleNamespace
from unittest import IsolatedAsyncioTestCase
from unittest.mock import AsyncMock, patch

from fakeredis.aioredis import FakeRedis

from agentscope.app import _bus_ops
from agentscope.app.message_bus import (
    InMemoryMessageBus,
    MessageBus,
    MessageBusKeys,
    RedisMessageBus,
)


_SID = "lease-test"
_NAMESPACE = MessageBusKeys.inbox_consumer(_SID)
_FIELD = MessageBusKeys.INBOX_CONSUMER_FIELD
_INBOX = MessageBusKeys.inbox(_SID)
_TTL = 4


class TestInboxConsumerLease(IsolatedAsyncioTestCase):
    """Exercise the hand-off against both message bus backends."""

    async def asyncSetUp(self) -> None:
        self.now = 1000.0
        self.ticks: asyncio.Queue[asyncio.Future[None]] = asyncio.Queue()
        self.heartbeat: asyncio.Task[None] | None = None
        self.enterContext(
            patch.object(
                MessageBusKeys,
                "SESSION_RUN_TTL_SECS",
                _TTL,
            ),
        )
        self.enterContext(
            patch.object(
                _bus_ops,
                "asyncio",
                SimpleNamespace(
                    sleep=self._wait_for_tick,
                    create_task=asyncio.create_task,
                    gather=asyncio.gather,
                ),
            ),
        )
        # Drive Redis command time without touching the event loop clock.
        self.enterContext(
            patch(
                "fakeredis._socket._base.time",
                SimpleNamespace(time=lambda: self.now),
            ),
        )
        self.redis = FakeRedis(decode_responses=True)
        self.addAsyncCleanup(self.redis.aclose)
        self.bus = RedisMessageBus()
        # pylint: disable=protected-access
        self.bus._client = self.redis

    async def _wait_for_tick(self, delay: float) -> None:
        """Suspend the heartbeat until a test advances the clock."""
        self.assertEqual(delay, _TTL / 2)
        self.heartbeat = asyncio.current_task()
        gate = asyncio.get_running_loop().create_future()
        self.ticks.put_nowait(gate)
        await gate

    async def _next_tick(self) -> asyncio.Future[None]:
        """Wait for the heartbeat to reach its next sleep."""
        return await asyncio.wait_for(self.ticks.get(), 1)

    async def _deliver(self, bus: MessageBus) -> None:
        await _bus_ops.deliver_to_inbox(
            bus,
            user_id="u",
            session_id=_SID,
            agent_id="a",
            payload={"type": "hint", "hint": "tool result"},
        )

    async def _wakeups(self, bus: MessageBus) -> list[dict]:
        return [
            payload
            for _, payload in await bus.queue_drain(
                MessageBusKeys.wakeup_queue(),
            )
        ]

    async def test_renews_through_multiple_lease_periods(self) -> None:
        """CAS refreshes the Redis TTL and deliveries do not wake a run."""
        async with _bus_ops.inbox_consumer_lease(self.bus, _SID):
            token = await self.bus.registry_get(_NAMESPACE, _FIELD)
            self.assertIsNotNone(token)
            gate = await self._next_tick()
            for _ in range(5):
                self.now += _TTL / 2
                self.assertEqual(await self.redis.ttl(_NAMESPACE), _TTL / 2)
                gate.set_result(None)
                gate = await self._next_tick()
                self.assertEqual(await self.redis.ttl(_NAMESPACE), _TTL)
                self.assertEqual(
                    await self.bus.registry_get(_NAMESPACE, _FIELD),
                    token,
                )
                await self._deliver(self.bus)
                self.assertEqual(await self._wakeups(self.bus), [])
            self.assertEqual(len(await self.bus.queue_drain(_INBOX)), 5)
            self.assertFalse(
                await _bus_ops.has_pending_inbox_or_release(self.bus, _SID),
            )
        self.assertTrue(self.heartbeat.cancelled())
        self.assertIsNone(await self.bus.registry_get(_NAMESPACE, _FIELD))
        await self._deliver(self.bus)
        self.assertEqual(len(await self._wakeups(self.bus)), 1)

    async def test_late_tick_cannot_recreate_or_refresh_successor(
        self,
    ) -> None:
        """Simulate ticks after release and after another run registers."""
        for successor in (False, True):
            with self.subTest(successor=successor):
                async with _bus_ops.inbox_consumer_lease(self.bus, _SID):
                    gate = await self._next_tick()
                    heartbeat = self.heartbeat
                    assert heartbeat is not None
                    self.assertFalse(
                        await _bus_ops.has_pending_inbox_or_release(
                            self.bus,
                            _SID,
                        ),
                    )
                    if successor:
                        await self.bus.registry_set(
                            _NAMESPACE,
                            _FIELD,
                            "next",
                            ttl_secs=60,
                        )
                    gate.set_result(None)
                    await asyncio.wait_for(heartbeat, 1)
                    self.assertEqual(
                        await self.bus.registry_get(_NAMESPACE, _FIELD),
                        "next" if successor else None,
                    )
                    self.assertEqual(
                        await self.redis.ttl(_NAMESPACE),
                        60 if successor else -2,
                    )

    async def test_cancelled_run_hands_off_pending_payload(self) -> None:
        """Reap the heartbeat before the abnormal hand-off on both buses."""
        for bus in (InMemoryMessageBus(), self.bus):
            with self.subTest(backend=type(bus).__name__):
                task = asyncio.create_task(self._run_until_cancelled(bus))
                try:
                    await self._next_tick()
                    await self._deliver(bus)
                    self.assertEqual(await self._wakeups(bus), [])
                finally:
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await asyncio.wait_for(task, 1)

                self.assertIsNone(await bus.registry_get(_NAMESPACE, _FIELD))
                self.assertEqual(len(await self._wakeups(bus)), 1)
                self.assertEqual(len(await bus.queue_drain(_INBOX)), 1)

    async def _run_until_cancelled(self, bus: MessageBus) -> None:
        """Model an interrupted consumer with pending work to hand off."""
        try:
            async with _bus_ops.inbox_consumer_lease(bus, _SID):
                await asyncio.Future()
        finally:
            self.assertTrue(self.heartbeat.cancelled())
            await _bus_ops.abandon_inbox_consumer(
                bus,
                user_id="u",
                session_id=_SID,
                agent_id="a",
            )

    async def test_unrenewed_redis_registration_expires(self) -> None:
        """Stopping renewal without hand-off leaves only a finite TTL."""
        async with _bus_ops.inbox_consumer_lease(self.bus, _SID):
            await self._next_tick()
        self.assertTrue(self.heartbeat.cancelled())
        self.assertIsNotNone(await self.bus.registry_get(_NAMESPACE, _FIELD))
        self.now += _TTL + 1
        self.assertIsNone(await self.bus.registry_get(_NAMESPACE, _FIELD))
        await self._deliver(self.bus)
        self.assertEqual(len(await self._wakeups(self.bus)), 1)

    async def test_transient_error_does_not_stop_heartbeat(self) -> None:
        """Log a failed renewal and retry on the next tick."""
        # Memory ignores TTL; isolate retry from an actual lease expiry.
        bus = InMemoryMessageBus()
        async with _bus_ops.inbox_consumer_lease(bus, _SID):
            gate = await self._next_tick()
            renew = AsyncMock(side_effect=[ConnectionError("temporary"), True])
            with (
                patch.object(bus, "registry_set_if", renew),
                patch.object(_bus_ops.logger, "warning") as warning,
            ):
                gate.set_result(None)
                gate = await self._next_tick()
                warning.assert_called_once()
                gate.set_result(None)
                await self._next_tick()
                self.assertEqual(renew.await_count, 2)
