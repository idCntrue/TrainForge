"""Copy a live SQLite database into a consistent snapshot.

The local API keeps writing to factory.db (WAL), so copying the file gives an
inconsistent image. This uses the online backup API instead.

Usage: python -I scripts/deploy/snapshot-db.py <source.db> <target.db>
"""

from __future__ import annotations

import sqlite3
import sys
from pathlib import Path


def main(argv: list[str]) -> int:
    if len(argv) != 3:
        print(__doc__)
        return 2
    source, target = Path(argv[1]), Path(argv[2])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.unlink(missing_ok=True)

    src = sqlite3.connect(f"file:{source.as_posix()}?mode=ro", uri=True)
    dst = sqlite3.connect(str(target))
    try:
        src.backup(dst)
    finally:
        dst.close()
        src.close()

    check = sqlite3.connect(f"file:{target.as_posix()}?mode=ro", uri=True)
    try:
        integrity = check.execute("pragma integrity_check").fetchone()[0]
        counts = {
            table: check.execute(f'select count(*) from "{table}"').fetchone()[0]
            for (table,) in check.execute(
                "select name from sqlite_master where type='table' order by name"
            )
        }
    finally:
        check.close()

    print(f"snapshot {target} {target.stat().st_size} bytes integrity={integrity}")
    for table, count in counts.items():
        print(f"  {table:32} {count}")
    return 0 if integrity == "ok" else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))
