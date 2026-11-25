"""List local files that are missing or truncated on the server.

A plain `tar | ssh` upload restarts from zero when the link drops, which on a
slow route costs more than it saves. This compares against what already landed
so the next `tar -T` only carries the difference.

Usage:
    python -I scripts/deploy/plan-upload.py <local_root> <remote_root> <subdir> <out_list>

<local_root>  e.g. D:/YOLO_DATA
<remote_root> e.g. /srv/yolo-factory/data
<subdir>      e.g. frame-batches (copied under both roots)
<out_list>    file receiving one relative path per line, for `tar -T`
"""

from __future__ import annotations

import os
import subprocess
import sys

HOST = os.environ.get("OMB_SSH_HOST", "188.239.20.49")
USER = os.environ.get("OMB_SSH_USER", "root")


def remote_sizes(remote_dir: str) -> dict[str, int]:
    command = f"find {remote_dir} -type f -printf '%s %P\\n' 2>/dev/null"
    result = subprocess.run(
        ["ssh", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=no", f"{USER}@{HOST}", command],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit(
            f"remote listing failed: rc={result.returncode} cmd={command!r} "
            f"stderr={result.stderr.strip()[:400]!r} stdout={result.stdout[:200]!r}"
        )
    sizes: dict[str, int] = {}
    for line in result.stdout.splitlines():
        if " " not in line:
            continue
        size, _, rel = line.partition(" ")
        if rel:
            sizes[rel] = int(size)
    return sizes


def main(argv: list[str]) -> int:
    if len(argv) != 5:
        print(__doc__)
        return 2
    local_root, remote_root, subdir, out_list = argv[1:5]
    local_dir = os.path.join(local_root.rstrip("/\\"), subdir)
    if not os.path.isdir(local_dir):
        raise SystemExit(f"local dir missing: {local_dir}")

    existing = remote_sizes(remote_root.rstrip("/") + "/" + subdir)

    missing: list[str] = []
    missing_bytes = 0
    total = 0
    for root, _dirs, names in os.walk(local_dir):
        for name in names:
            path = os.path.join(root, name)
            rel = os.path.relpath(path, local_root).replace("\\", "/")
            tail = rel[len(subdir) + 1 :]
            size = os.path.getsize(path)
            total += size
            if existing.get(tail) != size:
                missing.append(rel)
                missing_bytes += size

    with open(out_list, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(missing))
        if missing:
            handle.write("\n")

    print(
        f"{subdir}: total {total / 2**20:.1f} MB, "
        f"to send {len(missing)} files / {missing_bytes / 2**20:.1f} MB"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
