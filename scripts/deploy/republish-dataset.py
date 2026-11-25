"""Republish a task's dataset release with the stratified split.

Runs inside the api container, reusing the annotation export that produced the
previous release. Only writes a new version directory + registry rows; the old
release is left untouched.

Usage (inside the container):
    python3.10 republish-dataset.py <task_id> <version> [<source_version>]
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, "/app/src")

import yaml  # noqa: E402

from yolo_factory.config.loader import load_task_config  # noqa: E402
from yolo_factory.datasets.release import release_dataset  # noqa: E402
from yolo_factory.integrations.dvc import DvcAdapter  # noqa: E402
from yolo_factory.registry.database import create_registry  # noqa: E402

ROOT = Path("/data")
DB = ROOT / "registry" / "factory.db"


def main() -> int:
    task_id = sys.argv[1]
    version = sys.argv[2]
    source_version = sys.argv[3] if len(sys.argv) > 3 else "0.1.0"

    connection = sqlite3.connect(DB)
    try:
        row = connection.execute(
            "select annotation_export_id, display_name, release_path from dataset_releases "
            "where task_id = ? and version = ?",
            (task_id, source_version),
        ).fetchone()
    finally:
        connection.close()
    if row is None:
        raise SystemExit(f"no {source_version} release for {task_id}")
    export_id, display_name, release_path = row

    source_manifest = yaml.safe_load((ROOT / release_path / "manifest.yaml").read_text(encoding="utf-8"))
    print(f"source: {release_path} export={export_id}")
    print(f"before: counts={source_manifest.get('split_counts')} positives={source_manifest.get('split_positive_counts', 'n/a')}")

    task = load_task_config(Path("/data/task-configs") / f"{task_id}.yaml")
    registry = create_registry(DB)
    result = release_dataset(
        task,
        export_id,
        version,
        ROOT,
        registry,
        DvcAdapter(ROOT),
        display_name=display_name,
        split_ratios={"train": 70, "val": 20, "test": 10},
        split_seed=42,
    )
    manifest = yaml.safe_load((result.release_path / "manifest.yaml").read_text(encoding="utf-8"))
    print(f"release: {result.release_id} status={result.status}")
    print(f"after:  counts={manifest.get('split_counts')} positives={manifest.get('split_positive_counts')}")
    print(f"path:   {result.release_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
