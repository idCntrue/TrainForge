import json

import pytest

from yolo_factory.training.models import TrainingRunSpec
from yolo_factory.training.manifest import write_manifest
from yolo_factory.training.reproducibility import compare_runs


def make_run(path, *, metric="0.2", git="abc"):
    path.mkdir()
    spec = TrainingRunSpec(name="x", task_type="detect", dataset_release_id="r", base_model="yolo.pt", epochs=2, batch=1, image_size=640, device="cpu")
    write_manifest(path / "manifest.json", "id", spec, engine="test", environment={"git_sha": git, "python": "3", "torch": "2", "ultralytics": "8", "platform": "test"})
    result = path / "ultralytics" / "results.csv"
    result.parent.mkdir()
    result.write_text(f"epoch,time,train/box_loss,metrics/custom\n1,10,{metric},0.9\n", encoding="utf-8")
    return path


def test_comparison_and_drift(tmp_path):
    a, b = make_run(tmp_path / "a"), make_run(tmp_path / "b")
    assert compare_runs(a, b)["reproducible"] is True
    (b / "ultralytics" / "results.csv").write_text("epoch,time,train/box_loss,metrics/custom\n1,99,0.3,0.9\n")
    result = compare_runs(a, b)
    assert result["reproducible"] is False
    assert result["first_drift_epoch"] == 1
    assert result["max_abs_diff"] == pytest.approx(0.1)


def test_environment_mismatch(tmp_path):
    result = compare_runs(make_run(tmp_path / "a"), make_run(tmp_path / "b", git="other"))
    assert result["environment_match"] is False
    assert result["reason"] == "environment_mismatch"
