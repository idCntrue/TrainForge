import importlib.util
import json
import sys
from pathlib import Path

import yaml

from yolo_factory.cli.app import _register_task
from yolo_factory.common.task_metadata import decode_task_classes, encode_task_classes
from yolo_factory.registry.database import create_registry, session_scope
from yolo_factory.registry.models import Task


def test_cli_register_preserves_names_and_accepts_legacy_contract(tmp_path: Path) -> None:
    config = tmp_path / "task.yaml"
    config.write_text(yaml.safe_dump({"task_id": "sample", "task_type": "detect", "annotation_format": "yolo-detect", "classes": ["defect"], "class_display_names": {"defect": "缺陷"}}, allow_unicode=True), encoding="utf-8")
    registry = create_registry(tmp_path / "registry.db")
    _register_task(config, registry)
    with session_scope(registry) as session:
        task = session.get(Task, "sample")
        assert decode_task_classes(task.classes_json) == (["defect"], {"defect": "缺陷"})
        task.classes_json = json.dumps(["defect"])
    _register_task(config, registry)
    with session_scope(registry) as session:
        session.get(Task, "sample").classes_json = encode_task_classes(["defect"], {"defect": "本地名称"})
    _register_task(config, registry)


def test_pull_register_preserves_names_and_accepts_existing_formats(tmp_path: Path, monkeypatch) -> None:
    script = Path(__file__).resolve().parents[3] / "scripts" / "pull-dataset.py"
    spec = importlib.util.spec_from_file_location("pull_dataset_test", script)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    monkeypatch.setattr("yolo_factory.datasets.reconciliation.register_orphan_release", lambda *_: None)
    storage = (tmp_path / "storage").resolve()
    release_dir = storage / "dataset-releases" / "sample" / "v1"
    release_dir.mkdir(parents=True)
    (release_dir / "data.yaml").write_text("names: [defect]\n", encoding="utf-8")
    release = module.RemoteRelease("dataset-sample-v1", "sample", "1", "sample", "sample/v1", 0, None)
    config = {"task_id": "sample", "task_type": "detect", "classes": ["defect"], "class_display_names": {"defect": "缺陷"}}
    args = (storage, tmp_path / "configs", config, release, {"annotation_import_id": "export-1"}, release_dir)
    module.register_locally(*args)
    registry = create_registry(storage / "registry" / "factory.db")
    with session_scope(registry) as session:
        task = session.get(Task, "sample")
        assert decode_task_classes(task.classes_json) == (["defect"], {"defect": "缺陷"})
    module.register_locally(*args)
    with session_scope(registry) as session:
        session.get(Task, "sample").classes_json = json.dumps(["defect"])
    module.register_locally(*args)
