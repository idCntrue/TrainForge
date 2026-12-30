from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import nullcontext
from dataclasses import dataclass
import hashlib
import errno
import logging
import os
from pathlib import Path
import shutil
import threading
import time
from typing import Callable

from sqlalchemy import select

from yolo_factory.manifests.writer import write_manifest
from yolo_factory.registry.database import Registry, session_scope
from yolo_factory.registry.models import AnnotationImageRecord, FrameAsset, VideoAsset

IMAGE_EXTENSIONS = {'.jpg', '.jpeg', '.png', '.bmp', '.webp', '.tif', '.tiff'}
_LOG = logging.getLogger(__name__)
_locks_guard = threading.Lock()
_locks: dict[tuple[str, str], 'BatchLock'] = {}


class BatchLock:
    """Per-batch thread and process lock shared by API workers and jobs."""
    def __init__(self, root: Path, batch_id: str):
        self._thread_lock = threading.Lock()
        digest = hashlib.sha256(batch_id.encode('utf-8')).hexdigest()
        self._path = root / '.operations' / 'batch-locks' / f'{digest}.lock'
        self._file = None

    def acquire(self, blocking: bool = True) -> bool:
        if not self._thread_lock.acquire(blocking=blocking):
            return False
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            stream = self._path.open('a+b')
            stream.seek(0, os.SEEK_END)
            if stream.tell() == 0:
                stream.write(b'\0')
                stream.flush()
            while True:
                try:
                    stream.seek(0)
                    if os.name == 'nt':
                        import msvcrt
                        msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
                    else:
                        import fcntl
                        fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    self._file = stream
                    return True
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        stream.close()
                        raise
                    if not blocking:
                        stream.close()
                        self._thread_lock.release()
                        return False
                    time.sleep(0.1)
        except BaseException:
            self._thread_lock.release()
            raise

    def release(self) -> None:
        stream = self._file
        self._file = None
        try:
            if stream is not None:
                stream.seek(0)
                if os.name == 'nt':
                    import msvcrt
                    msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
                stream.close()
        finally:
            self._thread_lock.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *_):
        self.release()


def batch_lock(storage_root: Path, batch_id: str) -> BatchLock:
    key = (str(storage_root.resolve()), batch_id)
    with _locks_guard:
        return _locks.setdefault(key, BatchLock(storage_root.resolve(), batch_id))


def managed_path(root: Path, value: str, batch_dir: Path | None = None) -> Path:
    root = root.resolve()
    path = Path(value)
    resolved = (path if path.is_absolute() else root / path).resolve()
    if resolved == root or root not in resolved.parents:
        raise ValueError('frame path is outside storage root')
    if batch_dir is not None:
        batch = batch_dir.resolve()
        if resolved == batch or batch not in resolved.parents:
            raise ValueError('frame path is outside batch directory')
    return resolved


@dataclass(frozen=True)
class SelectionSummary:
    candidate: int
    selected: int
    rejected: int
    duplicate: int
    manifest_path: Path
    orphan_count: int = 0


def _selection_files(batch_dir: Path) -> list[tuple[Path, str, str | None]]:
    located = []
    for directory_name, status in (('candidates', 'candidate'), ('selected', 'selected')):
        directory = batch_dir / directory_name
        if directory.is_dir():
            located.extend((p, status, None) for p in sorted(directory.iterdir()) if p.is_file() and not p.is_symlink() and p.suffix.lower() in IMAGE_EXTENSIONS)
    rejected = batch_dir / 'rejected'
    if rejected.is_dir():
        for reason_dir in sorted(rejected.iterdir()):
            if reason_dir.is_dir() and not reason_dir.is_symlink():
                located.extend((p, 'rejected', reason_dir.name) for p in sorted(reason_dir.iterdir()) if p.is_file() and not p.is_symlink() and p.suffix.lower() in IMAGE_EXTENSIONS)
    return located


def _path_value(path: Path, root: Path | None) -> str:
    return path.resolve().relative_to(root.resolve()).as_posix() if root is not None else path.resolve().as_posix()


def _update_linked_paths(videos: dict, annotations: dict, frame: FrameAsset, old: str, new: str, root: Path | None) -> None:
    """Image imports may use the same file as both source asset and frame."""
    if root is None or old == new:
        return
    try:
        old_path = managed_path(root, old)
    except ValueError:
        return
    for row, field in ((videos.get(frame.video_id), 'stored_path'), (annotations.get(frame.id), 'image_path')):
        value = getattr(row, field, None)
        if value:
            try:
                if managed_path(root, value) == old_path:
                    setattr(row, field, managed_path(root, new).as_posix() if field == 'image_path' else new)
            except ValueError:
                continue


def frame_hash_matches(frame: FrameAsset, path: Path) -> bool:
    expected = (frame.sha256 or '').lower()
    if len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected):
        return False
    try:
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b''):
                digest.update(block)
        return digest.hexdigest() == expected
    except OSError:
        return False


def _reconcile(frames: list[FrameAsset], batch_dir: Path, root: Path | None) -> int:
    locations = _selection_files(batch_dir)
    by_name: dict[str, list[tuple[Path, str, str | None]]] = defaultdict(list)
    for path, status, reason in locations:
        by_name[path.name].append((path, status, reason))
    frame_names: dict[str, list[FrameAsset]] = defaultdict(list)
    for frame in frames:
        frame_names[Path(frame.stored_path).name].append(frame)
    matched: set[Path] = set()
    for frame in frames:
        if frame.lifecycle_status != 'active':
            continue
        if root is not None:
            managed_path(root, frame.stored_path, batch_dir)
        candidates = by_name.get(Path(frame.stored_path).name, [])
        if len(frame_names[Path(frame.stored_path).name]) != 1 or len(candidates) > 1:
            if candidates:
                _LOG.warning('ambiguous frame filename in batch %s: %s', batch_dir.name, Path(frame.stored_path).name)
                matched.update(path.resolve() for path, _, _ in candidates)
            continue
        if not candidates:
            continue
        path, status, reason = candidates[0]
        if root is not None:
            managed_path(root, str(path), batch_dir)
        current = managed_path(root, frame.stored_path, batch_dir) if root is not None else Path(frame.stored_path).resolve()
        if path.resolve() != current and not frame_hash_matches(frame, path):
            _LOG.warning('frame %s cannot be reconciled: candidate hash missing or mismatched', frame.id)
            continue
        matched.add(path.resolve())
        frame.stored_path = _path_value(path, root)
        frame.storage_key = frame.stored_path
        frame.status = status
        frame.rejection_reason = reason
    # A trashed record still owns its file and must not be classified as an orphan.
    for frame in frames:
        if frame.lifecycle_status != 'active':
            for path, _, _ in by_name.get(Path(frame.stored_path).name, []):
                matched.add(path.resolve())
    orphan_count = sum(path.resolve() not in matched for path, _, _ in locations)
    if orphan_count:
        _LOG.warning('batch %s has %d unregistered selection files', batch_dir.name, orphan_count)
    return orphan_count


def sync_selection(batch_id: str, batch_dir: Path, registry: Registry, *, storage_root: Path | None = None,
                   changes: dict[str, str] | None = None, filenames: dict[str, str] | None = None,
                   progress: Callable[[int, int], None] | None = None, lock_held: bool = False) -> SelectionSummary:
    """Reconcile and move registered frames as one rollback-capable operation."""
    root = storage_root.resolve() if storage_root is not None else None
    if root is not None:
        batch_dir = managed_path(root, str(batch_dir))
        parts = batch_dir.relative_to(root).parts
        if len(parts) != 3 or parts[0] != 'frame-batches' or parts[2] != batch_id:
            raise ValueError('invalid batch directory')
    lock_root = root or batch_dir.parent
    manifest_path = batch_dir / 'selection-manifest.yaml'
    moved: list[tuple[Path, Path]] = []
    with nullcontext() if lock_held else batch_lock(lock_root, batch_id):
        old_manifest = manifest_path.read_bytes() if manifest_path.exists() else None
        try:
            with session_scope(registry) as session:
                frames = list(session.scalars(select(FrameAsset).where(FrameAsset.batch_id == batch_id).order_by(FrameAsset.id)))
                videos = {row.id: row for row in session.scalars(select(VideoAsset).where(VideoAsset.id.in_({f.video_id for f in frames})))}
                annotations = {row.frame_id: row for row in session.scalars(select(AnnotationImageRecord).join(FrameAsset, AnnotationImageRecord.frame_id == FrameAsset.id).where(FrameAsset.batch_id == batch_id))}
                old_paths = {frame.id: frame.stored_path for frame in frames}
                orphan_count = _reconcile(frames, batch_dir, root)
                for frame in frames:
                    _update_linked_paths(videos, annotations, frame, old_paths[frame.id], frame.stored_path, root)
                active = [frame for frame in frames if frame.lifecycle_status == 'active']
                by_id = {frame.id: frame for frame in active}
                by_name: dict[str, list[FrameAsset]] = defaultdict(list)
                for frame in active:
                    by_name[Path(frame.stored_path).name].append(frame)
                location_counts = Counter(path.name for path, _, _ in _selection_files(batch_dir))
                requested = dict(changes or {})
                for name, status in (filenames or {}).items():
                    if Path(name).name != name:
                        raise ValueError('invalid frame filename')
                    candidates = by_name.get(name, [])
                    if len(candidates) > 1:
                        raise ValueError(f'ambiguous frame filename: {name}')
                    if candidates:
                        requested[candidates[0].id] = status
                total = len(requested)
                for index, (frame_id, target) in enumerate(requested.items(), 1):
                    frame = by_id.get(frame_id)
                    if frame is None:
                        raise ValueError(f'frame not found in batch: {frame_id}')
                    name = Path(frame.stored_path).name
                    if len(by_name[name]) > 1 or location_counts[name] > 1:
                        raise ValueError(f'ambiguous frame filename: {name}')
                    if target == 'rejected':
                        reason = frame.rejection_reason if frame.rejection_reason in {'blur', 'no-target', 'privacy', 'duplicate', 'other'} else 'other'
                        target = f'rejected/{reason}'
                    if target not in {'candidate', 'selected', 'rejected/blur', 'rejected/no-target', 'rejected/privacy', 'rejected/duplicate', 'rejected/other'}:
                        raise ValueError('invalid selection target')
                    source = managed_path(root, frame.stored_path, batch_dir) if root is not None else Path(frame.stored_path).resolve()
                    if not source.is_file():
                        raise ValueError(f'frame file missing: {source.name}')
                    reason = target.split('/', 1)[1] if target.startswith('rejected/') else None
                    folder = batch_dir / 'rejected' / reason if reason else batch_dir / ('selected' if target == 'selected' else 'candidates')
                    dest = (folder / source.name).resolve()
                    if root is not None:
                        managed_path(root, str(dest), batch_dir)
                    if source != dest:
                        if dest.exists():
                            raise ValueError(f'destination already exists: {dest.name}')
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        try:
                            shutil.move(str(source), str(dest))
                        except Exception:
                            if dest.exists() and not source.exists():
                                moved.append((source, dest))
                            raise
                        moved.append((source, dest))
                    old_path = frame.stored_path
                    frame.stored_path = _path_value(dest, root)
                    frame.storage_key = frame.stored_path
                    frame.status = 'rejected' if reason else target
                    frame.rejection_reason = reason
                    _update_linked_paths(videos, annotations, frame, old_path, frame.stored_path, root)
                    if progress:
                        progress(index, total)
                counts = {status: sum(frame.status == status for frame in active) for status in ('candidate', 'selected', 'rejected', 'duplicate')}
                write_manifest(manifest_path, {'batch_id': batch_id, 'frames': [{'id': f.id, 'path': f.stored_path, 'status': f.status, 'rejection_reason': f.rejection_reason} for f in active], 'summary': counts, 'orphan_count': orphan_count})
            return SelectionSummary(**counts, manifest_path=manifest_path, orphan_count=orphan_count)
        except Exception:
            for source, dest in reversed(moved):
                if dest.exists():
                    source.parent.mkdir(parents=True, exist_ok=True)
                    shutil.move(str(dest), str(source))
            if old_manifest is None:
                manifest_path.unlink(missing_ok=True)
            elif not manifest_path.exists() or manifest_path.read_bytes() != old_manifest:
                manifest_path.write_bytes(old_manifest)
            raise
