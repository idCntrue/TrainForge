import json
import subprocess
import threading
import time
from pathlib import Path

import pytest

from yolo_factory.models import executor as executor_module
from yolo_factory.models.executor import LocalModelGateExecutor, ModelGateCancelled, ModelGateError


def test_model_gate_timeout_terminates_the_runner(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class HungProcess:
        returncode = None
        terminated = False
        killed = False

        def wait(self, timeout=None):
            if not self.terminated:
                raise subprocess.TimeoutExpired("gate", timeout)
            self.returncode = -15
            return self.returncode

        def terminate(self):
            self.terminated = True

        def kill(self):
            self.killed = True
            self.returncode = -9

    process = HungProcess()
    monkeypatch.setattr(executor_module.subprocess, "Popen", lambda *args, **kwargs: process)
    executor = LocalModelGateExecutor(tmp_path, timeout_seconds=0.01)

    with pytest.raises(ModelGateError, match="timed out"):
        executor.run("model-001", {"model_id": "model-001"})

    assert process.terminated is True


def test_cancel_stops_the_runner_and_marks_the_attempt_as_cancelled(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    class BlockingProcess:
        returncode = None

        def __init__(self) -> None:
            self.released = threading.Event()

        def wait(self, timeout=None):
            self.released.wait(timeout)
            self.returncode = -15
            return self.returncode

        def terminate(self) -> None:
            self.returncode = -15
            self.released.set()

        def kill(self) -> None:
            self.returncode = -9
            self.released.set()

        def poll(self):
            return self.returncode

    process = BlockingProcess()
    monkeypatch.setattr(executor_module.subprocess, "Popen", lambda *args, **kwargs: process)
    executor = LocalModelGateExecutor(tmp_path, timeout_seconds=30)
    errors: list[BaseException] = []

    def run() -> None:
        try:
            executor.run("model-1", {"model_id": "model-1"})
        except BaseException as exc:  # noqa: BLE001 - the test asserts on it
            errors.append(exc)

    thread = threading.Thread(target=run)
    thread.start()
    deadline = time.time() + 5
    while time.time() < deadline and not executor.is_running("model-1"):
        time.sleep(0.01)

    assert executor.is_running("model-1") is True
    assert executor.cancel("model-1") is True
    thread.join(timeout=5)

    assert not thread.is_alive()
    assert isinstance(errors[0], ModelGateCancelled)
    attempts = list((tmp_path / "model-versions" / "model-1" / "gate-runs").iterdir())
    assert len(attempts) == 1
    marker = json.loads((attempts[0] / "cancelled.json").read_text(encoding="utf-8"))
    assert marker["reason"] == "user requested cancellation"
    assert not (attempts[0] / "result.json").exists()
    assert executor.is_running("model-1") is False


def test_cancel_without_a_running_gate_is_a_no_op(tmp_path: Path) -> None:
    executor = LocalModelGateExecutor(tmp_path)

    assert executor.is_running("model-1") is False
    assert executor.cancel("model-1") is False
