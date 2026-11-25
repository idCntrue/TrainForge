import json
from pathlib import Path

from yolo_factory.training.manifest import write_manifest
from yolo_factory.training.models import TrainingRunSpec


def test_manifest_records_reproducible_environment_and_weight_hash(tmp_path: Path) -> None:
    weight = tmp_path / "base.pt"
    weight.write_bytes(b"base-weight")
    path = write_manifest(
        tmp_path / "manifest.json",
        "run-1",
        TrainingRunSpec("run", "detect", "release-1", str(weight), 10, 1, 320, "cpu"),
        engine="ultralytics",
        environment={"python": "3.10.0", "torch": "2.8.0", "ultralytics": "8.4.95"},
    )

    manifest = json.loads(path.read_text(encoding="utf-8"))

    assert manifest["environment"] == {"python": "3.10.0", "torch": "2.8.0", "ultralytics": "8.4.95"}
    assert manifest["inputs"]["dataset_release_id"] == "release-1"
    assert manifest["inputs"]["base_model"]["path"] == str(weight)
    assert len(manifest["inputs"]["base_model"]["sha256"]) == 64


def test_manifest_records_seed_and_deterministic_flags(tmp_path: Path) -> None:
    weight = tmp_path / "base.pt"
    weight.write_bytes(b"base-weight")
    path = write_manifest(
        tmp_path / "manifest.json",
        "run-1",
        TrainingRunSpec(
            "run", "detect", "release-1", str(weight), 10, 1, 320, "cpu",
            seed=7, deterministic=True,
        ),
        engine="ultralytics",
        environment={"python": "3.10.0"},
    )

    spec = json.loads(path.read_text(encoding="utf-8"))["spec"]

    assert spec["seed"] == 7
    assert spec["deterministic"] is True


def test_runtime_environment_carries_platform_and_git_sha(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("YOLO_FACTORY_GIT_SHA", "deadbeef" * 5)
    weight = tmp_path / "base.pt"
    weight.write_bytes(b"base-weight")

    path = write_manifest(
        tmp_path / "manifest.json",
        "run-1",
        TrainingRunSpec("run", "detect", "release-1", str(weight), 10, 1, 320, "cpu"),
        engine="ultralytics",
    )

    environment = json.loads(path.read_text(encoding="utf-8"))["environment"]

    assert environment["git_sha"] == "deadbeef" * 5
    assert environment["platform"]
    assert environment["python"].count(".") >= 1


def test_git_sha_falls_back_when_git_is_unavailable(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.delenv("YOLO_FACTORY_GIT_SHA", raising=False)
    from yolo_factory.training import manifest as manifest_module

    def explode(*args, **kwargs):
        raise OSError("no git here")

    monkeypatch.setattr(manifest_module.subprocess, "run", explode)

    assert manifest_module._git_sha() == ""
