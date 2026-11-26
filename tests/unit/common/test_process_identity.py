import os
import subprocess
import sys
import time

import pytest

from yolo_factory.common import process_identity


def _sleeper() -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"])


def test_running_process_is_detected_without_signalling_it() -> None:
    process = _sleeper()
    try:
        assert process_identity.process_is_running(process.pid) is True
        # The probe must be read-only: the target has to still be alive.
        assert process.poll() is None
    finally:
        process.kill()
        process.wait()


def test_finished_process_is_not_running() -> None:
    process = _sleeper()
    process.kill()
    process.wait()
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and process_identity.process_is_running(process.pid):
        time.sleep(0.05)  # the kernel may need a moment to release the PID
    assert process_identity.process_is_running(process.pid) is False


def test_free_pid_is_not_running() -> None:
    assert process_identity.process_is_running(999_999) is False
    assert process_identity.process_is_running(0) is False


def test_creation_time_distinguishes_a_reused_pid() -> None:
    process = _sleeper()
    try:
        created = process_identity.process_creation_time(process.pid)
        assert created is not None
        assert process_identity.process_is_running(
            process.pid, expected_creation_time=created
        ) is True
        assert process_identity.process_is_running(
            process.pid, expected_creation_time=created + 1
        ) is False
    finally:
        process.kill()
        process.wait()


@pytest.mark.skipif(os.name != "nt", reason="the Windows probe is the one that matters")
def test_windows_probe_never_reaches_os_kill(monkeypatch: pytest.MonkeyPatch) -> None:
    """The regression: os.kill(pid, 0) terminates unowned processes on Windows."""

    def forbidden(*args, **kwargs):
        raise AssertionError("liveness must not signal the target process")

    monkeypatch.setattr(process_identity.os, "kill", forbidden)
    process = _sleeper()
    try:
        assert process_identity.process_is_running(process.pid, platform_name="nt") is True
        assert process.poll() is None
        assert process_identity.process_is_running(999_999, platform_name="nt") is False
    finally:
        process.kill()
        process.wait()
