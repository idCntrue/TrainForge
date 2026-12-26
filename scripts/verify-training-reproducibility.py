"""Compare two training directories, or IDs using a read-only registry."""
import argparse
import json
import sqlite3
import sys
from pathlib import Path

from yolo_factory.training.reproducibility import compare_runs


def resolve_run(value: str, database: str | None) -> Path:
    path = Path(value)
    if path.is_dir():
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
