import pytest
from pathlib import Path

from yolo_factory.common.operation_guard import (
    ActiveHeavyOperationError,
    HeavyOperationGuard,
    LANE_IO,
)
from yolo_factory.registry.database import create_registry


def test_heavy_operation_guard_rejects_overlapping_operation() -> None:
    guard = HeavyOperationGuard()
    with guard.acquire("training"):
        with pytest.raises(ActiveHeavyOperationError, match="training"):
            with guard.acquire("inference"):
                pass

    with guard.acquire("gates"):
        assert guard.active_operation == "gates"


def test_database_lease_rejects_operation_from_another_guard(tmp_path: Path) -> None:
    registry = create_registry(tmp_path / "factory.db")
    first = HeavyOperationGuard(registry, lease_seconds=30)
    second = HeavyOperationGuard(registry, lease_seconds=30)

    with first.acquire("training"):
        with pytest.raises(ActiveHeavyOperationError, match="training"):
            with second.acquire("model-gates"):
                pass

    with second.acquire("model-gates"):
        assert second.active_operation == "model-gates"


def test_io_lane_runs_beside_a_compute_operation() -> None:
    guard = HeavyOperationGuard()
    with guard.acquire("training"):
        with guard.acquire("database-backup", lane=LANE_IO):
            assert guard.active_operations() == {
                "compute": "training",
                "io": "database-backup",
            }
        assert guard.active_operation == "training"
    assert guard.active_operations() == {"compute": None, "io": None}


def test_io_lane_still_rejects_a_second_io_operation() -> None:
    guard = HeavyOperationGuard()
    with guard.acquire("database-backup", lane=LANE_IO):
        with pytest.raises(ActiveHeavyOperationError, match="database-backup"):
            with guard.acquire("training-resource-cleanup", lane=LANE_IO):
                pass


def test_held_lease_keeps_the_compute_lane_until_it_is_released() -> None:
    guard = HeavyOperationGuard()
    lease = guard.hold("training-run run-001")
    assert guard.active_operation == "training-run run-001"

    with pytest.raises(ActiveHeavyOperationError, match="run-001"):
        guard.hold("model-gates")

    lease.release()
    lease.release()  # idempotent: watchdogs and finally blocks may both free it

    with guard.acquire("model-gates"):
        assert guard.active_operation == "model-gates"


def test_held_lease_blocks_another_guard_through_the_database(tmp_path: Path) -> None:
    registry = create_registry(tmp_path / "factory.db")
    first = HeavyOperationGuard(registry, lease_seconds=30)
    second = HeavyOperationGuard(registry, lease_seconds=30)

    lease = first.hold("inference-run inference-001")
    with pytest.raises(ActiveHeavyOperationError, match="inference-001"):
        with second.acquire("model-gates"):
            pass
    lease.release()

    with second.acquire("model-gates"):
        assert second.active_operation == "model-gates"


def test_database_lease_keeps_io_and_compute_lanes_independent(tmp_path: Path) -> None:
    registry = create_registry(tmp_path / "factory.db")
    first = HeavyOperationGuard(registry, lease_seconds=30)
    second = HeavyOperationGuard(registry, lease_seconds=30)

    with first.acquire("model-gates"):
        with second.acquire("database-backup", lane=LANE_IO):
            assert second.active_operations() == {
                "compute": "model-gates",
                "io": "database-backup",
            }
        with pytest.raises(ActiveHeavyOperationError, match="model-gates"):
            with second.acquire("inference"):
                pass
