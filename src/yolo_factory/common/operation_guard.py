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


class HeavyOperationGuard:
    """One slot per lane instead of one slot for every heavy operation.

    ``compute`` covers everything that loads model weights (training, gates,
    inference, SAM, single-image detection).  The 800 MB production host
    cannot hold two of those at once, so they stay serialised.  ``io`` covers
    work that only touches disk and SQLite (database backup, training-cache
    cleanup): it runs beside a long gate instead of queueing behind it, and
    two io operations still take turns with each other.
    """

    def __init__(self, registry: Registry | None = None, *, lease_seconds: float = 60) -> None:
        self._registry = registry
        self._lease_seconds = lease_seconds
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

    @contextmanager
    def acquire(self, operation: str, *, lane: str = LANE_COMPUTE):
        if lane not in _LANE_KEYS:
            raise ValueError(f"unknown heavy operation lane: {lane}")
        if self._registry is None:
            if not self._locks[lane].acquire(blocking=False):
                raise ActiveHeavyOperationError(
                    f"heavy operation already active: {self._local_operations.get(lane)}"
                )
            self._local_operations[lane] = operation
            try:
                yield
            finally:
                self._local_operations.pop(lane, None)
                self._locks[lane].release()
            return

        key = _LANE_KEYS[lane]
        self._acquire_lease(operation, lane=lane)
        stop = threading.Event()
        heartbeat = threading.Thread(
            target=self._heartbeat_loop,
            args=(stop, key),
            name=f"lease-{key}",
            daemon=True,
        )
        heartbeat.start()
        try:
            yield
        finally:
            stop.set()
            heartbeat.join(timeout=2)
            self._release_lease(key)

    def _acquire_lease(self, operation: str, *, lane: str = LANE_COMPUTE) -> None:
        key = _LANE_KEYS[lane]
        now = datetime.now(timezone.utc)
        try:
            with session_scope(self._registry) as session:
                lease = session.get(HeavyOperationLeaseRecord, key)
                if lease is not None and _as_utc(lease.expires_at) > now:
                    raise ActiveHeavyOperationError(
                        f"heavy operation already active: {lease.operation}"
                        f" (running {_describe_elapsed(_as_utc(lease.acquired_at), now)})"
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


def _describe_elapsed(start: datetime, now: datetime) -> str:
    seconds = max(0, int((now - start).total_seconds()))
    if seconds < 60:
        return f"{seconds}s"
    minutes, seconds = divmod(seconds, 60)
    if minutes < 60:
        return f"{minutes}m{seconds:02d}s"
    hours, minutes = divmod(minutes, 60)
    return f"{hours}h{minutes:02d}m"
