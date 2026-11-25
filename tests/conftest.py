import os

import pytest

# Existing integration tests exercise business logic without a login round-trip.
# The auth switch is honoured only when YOLO_FACTORY_ENV=test (see api/app.py);
# tests/integration/test_auth.py builds apps with auth_enabled=True so the real
# authentication path is covered end to end.
os.environ.setdefault("YOLO_FACTORY_ENV", "test")
os.environ.setdefault("YOLO_FACTORY_AUTH_DISABLED", "1")
# PT inference refuses to run without a CUDA device on the small production
# host. Integration tests replace the executor with a fake, so the device
# guard would only make them depend on the developer's GPU.
os.environ.setdefault("YOLO_FACTORY_INFERENCE_DEVICE", "cpu")


@pytest.fixture(autouse=True)
def deterministic_training_disk_thresholds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TRAINING_MIN_FREE_DISK_GB", "1")
    monkeypatch.setenv("TRAINING_MIN_FREE_DISK_PERCENT", "1")
