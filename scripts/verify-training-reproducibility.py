"""Compare two training directories, or IDs using a read-only registry."""
import argparse
import json
import sqlite3
import sys
from pathlib import Path

from yolo_factory.training.reproducibility import compare_runs


def require_completed_directory(path: Path) -> None:
    """Require the runner's final, fully written progress event to be completed."""
    progress = path / "progress.jsonl"
    last_event = None
    try:
        with progress.open("rb") as stream:
            for line in stream:
                if not line.strip():
                    continue
                if not line.endswith(b"\n"):
                    raise ValueError(f"incomplete progress event: {progress}")
                try:
                    event = json.loads(line.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise ValueError(f"invalid progress event: {progress}") from exc
                if not isinstance(event, dict) or not isinstance(event.get("status"), str):
                    raise ValueError(f"invalid progress event: {progress}")
                last_event = event
    except FileNotFoundError as exc:
        raise ValueError(f"cannot verify training completion: missing {progress}") from exc
    if not last_event or last_event["status"] != "completed":
        status = last_event["status"] if last_event else "unknown"
        raise ValueError(f"training run not completed: {path} (status: {status})")


def resolve_run(value: str, database: str | None) -> Path:
    path = Path(value)
    if path.is_dir():
        require_completed_directory(path)
        return path
    if not database:
        raise ValueError("run ID requires --database")
    uri = Path(database).resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        row = connection.execute("SELECT status, run_directory FROM training_runs WHERE id = ?", (value,)).fetchone()
    if not row or row[0] != "completed" or not row[1]:
        raise ValueError(f"run not found or not completed: {value}")
    return Path(row[1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left")
    parser.add_argument("right")
    parser.add_argument("--database", help="SQLite registry path for run IDs (read only)")
    args = parser.parse_args()
    try:
        result = compare_runs(resolve_run(args.left, args.database), resolve_run(args.right, args.database))
    except (OSError, ValueError, sqlite3.Error) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False))
        return 2
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["reproducible"] is True else 1


if __name__ == "__main__":
    sys.exit(main())
