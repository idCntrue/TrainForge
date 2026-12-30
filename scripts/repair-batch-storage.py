"""Audit/repair batch file locations. Stop all writers before using --apply."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil
import sqlite3
import sys
from types import SimpleNamespace
import uuid
import yaml

# The script is runnable from a source checkout without installing the package.
sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from yolo_factory.frames.selection import _selection_files, batch_lock, managed_path, frame_hash_matches


def scan_batch(conn: sqlite3.Connection, root: Path, batch_id: str, task_id: str, apply: bool, referenced_paths: set[Path]) -> dict:
    batch_dir = managed_path(root, str(root / 'frame-batches' / task_id / batch_id))
    rows = list(conn.execute('SELECT id, stored_path, storage_key, status, rejection_reason, lifecycle_status, video_id, sha256 FROM frame_assets WHERE batch_id = ?', (batch_id,)))
    by_name = defaultdict(list)
    for row in rows:
        by_name[Path(row['stored_path']).name].append(row)
    locations = defaultdict(list)
    for path, status, reason in _selection_files(batch_dir):
        try:
            safe = managed_path(root, str(path), batch_dir)
        except ValueError:
            continue
        locations[path.name].append((safe, status, reason))
    repairs, orphans, ambiguous, missing, referenced_elsewhere = [], [], [], [], []
    for name in sorted(set(by_name) | set(locations)):
        frames, files = by_name[name], locations[name]
        if len(frames) > 1 or len(files) > 1:
            ambiguous.append(name)
            continue
        if not frames:
            for path, _, _ in files:
                if path in referenced_paths:
                    referenced_elsewhere.append(path.relative_to(batch_dir).as_posix())
                else:
                    orphans.append(path)
            continue
        frame = frames[0]
        try:
            current = managed_path(root, frame['stored_path'], batch_dir)
        except ValueError:
            ambiguous.append(name)
            continue
        if not current.is_file():
            if len(files) == 1 and frame['lifecycle_status'] == 'active' and frame_hash_matches(SimpleNamespace(sha256=frame['sha256']), files[0][0]):
                path, status, reason = files[0]
                repairs.append({'id': frame['id'], 'old_path': frame['stored_path'], 'path': path.relative_to(root).as_posix(), 'status': status, 'rejection_reason': reason, 'video_id': frame['video_id']})
            else:
                missing.append(frame['id'])
        elif frame['storage_key'] != current.relative_to(root).as_posix():
            repairs.append({'id': frame['id'], 'old_path': frame['stored_path'], 'path': current.relative_to(root).as_posix(), 'status': frame['status'], 'rejection_reason': frame['rejection_reason'], 'video_id': frame['video_id']})
    result = {'batch_id': batch_id, 'task_id': task_id, 'repairs': repairs, 'orphan_files': [path.relative_to(batch_dir).as_posix() for path in orphans], 'missing_frame_ids': missing, 'ambiguous_names': ambiguous, 'referenced_elsewhere': referenced_elsewhere}
    if not apply or not (repairs or orphans):
        return result
    destination_root = batch_dir / 'orphans' / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '-' + uuid.uuid4().hex[:8])
    moved = []
    report_path = destination_root / 'repair-manifest.json'
    selection_path = batch_dir / 'selection-manifest.yaml'
    old_selection = selection_path.read_bytes() if selection_path.is_file() else None
    selection_written = False
    try:
        conn.execute('BEGIN IMMEDIATE')
        for item in repairs:
            conn.execute('UPDATE frame_assets SET stored_path=?, storage_key=?, status=?, rejection_reason=? WHERE id=? AND batch_id=?', (item['path'], item['path'], item['status'], item['rejection_reason'], item['id'], batch_id))
            for table, field, lookup, identity in (('annotation_images', 'image_path', 'frame_id', item['id']), ('video_assets', 'stored_path', 'id', item['video_id'])):
                linked = conn.execute(f'SELECT {field} FROM {table} WHERE {lookup}=?', (identity,)).fetchone()
                if linked and linked[0]:
                    try:
                        if managed_path(root, linked[0]) == managed_path(root, item['old_path']):
                            new_value = managed_path(root, item['path']).as_posix() if field == 'image_path' else item['path']
                            conn.execute(f'UPDATE {table} SET {field}=? WHERE {lookup}=?', (new_value, identity))
                    except ValueError:
                        pass
        for path in orphans:
            dest = destination_root / path.relative_to(batch_dir)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(path), str(dest))
            moved.append((path, dest))
        destination_root.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
        active = list(conn.execute("SELECT id, stored_path, status, rejection_reason FROM frame_assets WHERE batch_id=? AND lifecycle_status='active' ORDER BY id", (batch_id,)))
        counts = Counter(row['status'] for row in active)
        manifest = {'batch_id': batch_id, 'frames': [{'id': row['id'], 'path': row['stored_path'], 'status': row['status'], 'rejection_reason': row['rejection_reason']} for row in active], 'summary': {name: counts[name] for name in ('candidate', 'selected', 'rejected', 'duplicate')}, 'orphan_count': None if ambiguous else 0}
        temporary = selection_path.with_name(f'.{selection_path.name}.{uuid.uuid4().hex}.tmp')
        try:
            temporary.write_text(yaml.safe_dump(manifest, allow_unicode=True, sort_keys=True), encoding='utf-8')
            temporary.replace(selection_path)
            selection_written = True
        finally:
            temporary.unlink(missing_ok=True)
        conn.commit()
        result['repair_manifest'] = str(report_path.relative_to(root))
    except Exception:
        conn.rollback()
        if selection_written:
            if old_selection is None:
                selection_path.unlink(missing_ok=True)
            else:
                selection_path.write_bytes(old_selection)
        for source, dest in reversed(moved):
            if dest.exists():
                source.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(str(dest), str(source))
        report_path.unlink(missing_ok=True)
        raise
    return result


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--storage-root', type=Path, required=True)
    parser.add_argument('--db', type=Path, required=True)
    parser.add_argument('--batch', help='optional single batch id')
    parser.add_argument('--apply', action='store_true', help='repair and quarantine; stop all writers first')
    args = parser.parse_args()
    root = args.storage_root.resolve()
    uri = args.db.resolve().as_uri() + ('?mode=rw' if args.apply else '?mode=ro')
    with sqlite3.connect(uri, uri=True) as conn:
        conn.row_factory = sqlite3.Row
        query = 'SELECT b.id, c.task_id FROM frame_batches b JOIN video_collections c ON c.id=b.collection_id'
        batches = list(conn.execute(query + (' WHERE b.id=?' if args.batch else ''), (args.batch,) if args.batch else ()))
        if args.batch and not batches:
            parser.error('batch not found')
        referenced_paths: set[Path] = set()
        for frame in conn.execute('SELECT stored_path, storage_key FROM frame_assets'):
            for value in frame:
                if value:
                    try:
                        referenced_paths.add(managed_path(root, value))
                    except ValueError:
                        continue
        for sql in ('SELECT stored_path FROM video_assets', 'SELECT image_path FROM annotation_images'):
            for record in conn.execute(sql):
                if record[0]:
                    try:
                        referenced_paths.add(managed_path(root, record[0]))
                    except ValueError:
                        continue
        results = []
        for row in batches:
            if args.apply:
                with batch_lock(root, row['id']):
                    results.append(scan_batch(conn, root, row['id'], row['task_id'], True, referenced_paths))
            else:
                results.append(scan_batch(conn, root, row['id'], row['task_id'], False, referenced_paths))
    print(json.dumps({'mode': 'apply' if args.apply else 'dry-run', 'batches': results}, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
