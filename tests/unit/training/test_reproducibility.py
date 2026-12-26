import json
import sqlite3
import subprocess
import sys
from pathlib import Path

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


def run_script(left, right):
    script = Path(__file__).resolve().parents[3] / "scripts" / "verify-training-reproducibility.py"
    return subprocess.run([sys.executable, str(script), str(left), str(right)], capture_output=True, text=True, encoding="utf-8")


def test_script_accepts_completed_directories(tmp_path):
    left, right = make_run(tmp_path / "a"), make_run(tmp_path / "b")
    for directory in (left, right):
        (directory / "progress.jsonl").write_text('{"status":"running"}\n{"status":"completed"}\n', encoding="utf-8")
    result = run_script(left, right)
    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result.stdout)["reproducible"] is True


@pytest.mark.parametrize("progress", [
    None,
    "",
    '{"status":"running"}\n',
    '{"status":"completed"}\n{"status":"failed"}\n',
    '{"status":"completed"}\n{"status":"cancelled"}\n',
    '{"status":"completed"}\n{"status":',
    '{"status":"completed"}\nnot-json\n',
    '{"status":"completed"}',
])
def test_script_rejects_unfinished_or_unverifiable_directory(tmp_path, progress):
    left, right = make_run(tmp_path / "a"), make_run(tmp_path / "b")
    (left / "progress.jsonl").write_text('{"status":"completed"}\n', encoding="utf-8")
    if progress is not None:
        (right / "progress.jsonl").write_text(progress, encoding="utf-8")
    result = run_script(left, right)
    assert result.returncode == 2
    assert "error" in json.loads(result.stdout)


def test_script_keeps_registry_status_check_for_run_ids(tmp_path):
    left, right = make_run(tmp_path / "a"), make_run(tmp_path / "b")
    database = tmp_path / "registry.db"
    with sqlite3.connect(database) as connection:
        connection.execute("CREATE TABLE training_runs (id TEXT, status TEXT, run_directory TEXT)")
        connection.executemany(
            "INSERT INTO training_runs VALUES (?, ?, ?)",
            [("left", "completed", str(left)), ("right", "completed", str(right))],
        )
    script = Path(__file__).resolve().parents[3] / "scripts" / "verify-training-reproducibility.py"
    command = [sys.executable, str(script), "left", "right", "--database", str(database)]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 0, result.stdout + result.stderr
    with sqlite3.connect(database) as connection:
        connection.execute("UPDATE training_runs SET status = 'running' WHERE id = 'right'")
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
    assert result.returncode == 2
    assert "not completed" in json.loads(result.stdout)["error"]
