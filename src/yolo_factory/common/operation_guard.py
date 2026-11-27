from __future__ import annotations

import threading
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

from sqlalchemy.exc import IntegrityError

from yolo_factory.registry.database import Registry, session_scope
from yolo_factory.registry.models import HeavyOperationLeaseRecord

LANE_COMPUTE = "compute"
LANE_IO = "io"
# The compute lane keeps the original "global" lease key so a lease written by
# the previous single-lane guard still blocks work during a rolling restart.
_LANE_KEYS = {LANE_COMPUTE: "global", LANE_IO: "io"}


class ActiveHeavyOperationError(RuntimeError):
    pass


class HeavyOperationLease:
    """A lane slot held until ``release()``, not just inside a ``with`` block.

    A training or inference run outlives the request that started it, so the
    executor keeps the lease (and its heartbeat) for the whole subprocess
    lifetime instead of dropping it the moment the subprocess is spawned.
    ``release()`` is idempotent: ``finally`` blocks, watchdogs and recovery
    paths may all try to free the same run.
    """

    def __init__(self, guard: "HeavyOperationGuard", *, operation: str, lane: str, key: str) -> None:
        self._guard = guard
        self.operation = operation
        self.lane = lane
        self._key = key
        self._released = False

    @property
    def released(self) -> bool:
        return self._released

    def release(self) -> None:
        if self._released:
            return
        self._released = True
        self._guard._release(self)

    def __enter__(self) -> "HeavyOperationLease":
        return self

    def __exit__(self, *exc_info) -> None:
        self.release()


class _HeldLease:
    def __init__(self, *, operation: str, lane: str, acquired_at: datetime) -> None:
        self.operation = operation
        self.lane = lane
        self.acquired_at = acquired_at
        self.stop: threading.Event | None = None
        self.heartbeat: threading.Thread | None = None


class HeavyOperationGuard:
    """One slot per lane instead of one slot for every heavy operation.

    ``compute`` covers everything that loads model weights (training, gates,
    inference, SAM, single-image detection, dataset publishing).  The 800 MB
    production host cannot hold two of those at once, so they stay serialised.
    ``io`` covers work that only touches disk and SQLite (database backup,
    training-cache cleanup): it runs beside a long gate instead of queueing
    behind it, and two io operations still take turns with each other.

    Jobs that outlive their request (training, inference, batch prelabel) call
    ``hold()`` and keep the returned lease until the subprocess exits, so the
    lane stays taken while the weights are actually in memory.
    """

    def __init__(self, registry: Registry | None = None, *, lease_seconds: float = 60) -> None:
        self._registry = registry
        self._lease_seconds = lease_seconds
        self._state_lock = threading.Lock()
        self._held: dict[str, _HeldLease] = {}
        self._locks = {lane: threading.Lock() for lane in _LANE_KEYS}
        self._local_operations: dict[str, str] = {}
        self._owner_id = uuid.uuid4().hex

    @property
    def active_operation(self) -> str | None:
        """The compute-lane operation, which is what blocks other work."""
        return self.active_operations().get(LANE_COMPUTE)

    def active_operations(self) -> dict[str, str | None]:
        if self._registry is None:
            return {lane: self._local_operations.get(lane) for lane in _LANE_KEYS}
        now = datetime.now(timezone.utc)
        with session_scope(self._registry) as session:
            operations: dict[str, str | None] = {}
            for lane, key in _LANE_KEYS.items():
                lease = session.get(HeavyOperationLeaseRecord, key)
                operations[lane] = (
                    lease.operation
                    if lease is not None and _as_utc(lease.expires_at) > now
                    else None
                )
            return operations

    def hold(self, operation: str, *, lane: str = LANE_COMPUTE) -> HeavyOperationLease:
        """Take a lane slot and keep it until the returned lease is released."""
        if lane not in _LANE_KEYS:
            raise ValueError(f"unknown heavy operation lane: {lane}")
        key = _LANE_KEYS[lane]
        with self._state_lock:
            existing = self._held.get(key)
            if existing is not None:
                raise ActiveHeavyOperationError(
                    _busy_message(existing.operation, existing.acquired_at)
                )
            held = self._start_hold(operation, lane=lane, key=key)
            self._held[key] = held
        return HeavyOperationLease(self, operation=operation, lane=lane, key=key)

    @contextmanager
    def acquire(self, operation: str, *, lane: str = LANE_COMPUTE):
        lease = self.hold(operation, lane=lane)
        try:
            yield lease
        finally:
            lease.release()

    def _start_hold(self, operation: str, *, lane: str, key: str) -> _HeldLease:
        acquired_at = datetime.now(timezone.utc)
        held = _HeldLease(operation=operation, lane=lane, acquired_at=acquired_at)
        if self._registry is None:
            if not self._locks[lane].acquire(blocking=False):
                raise ActiveHeavyOperationError(
                    f"heavy operation already active: {self._local_operations.get(lane)}"
                )
            self._local_operations[lane] = operation
            return held
        self._acquire_lease(operation, lane=lane, acquired_at=acquired_at)
        held.stop = threading.Event()
        held.heartbeat = threading.Thread(
            target=self._heartbeat_loop,
            args=(held.stop, key),
            name=f"lease-{key}",
            daemon=True,
        )
        held.heartbeat.start()
        return held

    def _release(self, lease: HeavyOperationLease) -> None:
        with self._state_lock:
            held = self._held.get(lease._key)
            if held is None:
                return
            del self._held[lease._key]
        if held.stop is not None:
            held.stop.set()
            if held.heartbeat is not None:
                held.heartbeat.join(timeout=2)
            self._release_lease(lease._key)
        else:
            self._local_operations.pop(held.lane, None)
            self._locks[held.lane].release()

    def _acquire_lease(
        self,
        operation: str,
        *,
        lane: str = LANE_COMPUTE,
        acquired_at: datetime | None = None,
    ) -> None:
        key = _LANE_KEYS[lane]
        now = acquired_at or datetime.now(timezone.utc)
        try:
            with session_scope(self._registry) as session:
                lease = session.get(HeavyOperationLeaseRecord, key)
                if lease is not None and _as_utc(lease.expires_at) > now:
                    raise ActiveHeavyOperationError(
                        _busy_message(lease.operation, _as_utc(lease.acquired_at), now)
                    )
                if lease is not None:
                    session.delete(lease)
                    session.flush()
                session.add(HeavyOperationLeaseRecord(
                    key=key,
                    operation=operation,
                    owner_id=self._owner_id,
                    acquired_at=now,
                    heartbeat_at=now,
                    expires_at=now + timedelta(seconds=self._lease_seconds),
                ))
        except IntegrityError as exc:
            raise ActiveHeavyOperationError("heavy operation already active") from exc

    def _heartbeat_loop(self, stop: threading.Event, key: str) -> None:
        interval = max(0.1, self._lease_seconds / 3)
        while not stop.wait(interval):
            now = datetime.now(timezone.utc)
            with session_scope(self._registry) as session:
                lease = session.get(HeavyOperationLeaseRecord, key)
                if lease is None or lease.owner_id != self._owner_id:
                    return
                lease.heartbeat_at = now
                lease.expires_at = now + timedelta(seconds=self._lease_seconds)

    def _release_lease(self, key: str) -> None:
        with session_scope(self._registry) as session:
            lease = session.get(HeavyOperationLeaseRecord, key)
            if lease is not None and lease.owner_id == self._owner_id:
                session.delete(lease)


def _as_utc(value: datetime) -> datetime:
    return value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)


def _busy_message(operation: str | None, acquired_at: datetime, now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    elapsed = _describe_elapsed(_as_utc(acquired_at), now) if acquired_at is not None else None
    message = f"heavy operation already active: {operation}"
    return f"{message} (running {elapsed})" if elapsed is not None else message


def _describe_elapsed(start: datetime, now: datetime) -> str:
    seconds = max(0, int((now - start).total_seconds()))
    if seconds < 60:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m{seconds:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"
