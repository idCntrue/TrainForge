from __future__ import annotations

from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
import shutil
from pathlib import Path
import uuid

from sqlalchemy import delete, func, select

from yolo_factory.registry.database import Registry, session_scope
from yolo_factory.registry.models import (
    AnnotationImageRecord, AnnotationShapeRecord, FrameAsset, FrameBatch, VideoAsset, VideoCollection,
)
from yolo_factory.storage.objects import LocalObjectStorage, ObjectStorage


@dataclass(frozen=True)
class PurgeResult:
    deleted_count: int
    released_bytes: int
    failed_keys: tuple[str, ...] = ()
    skipped_annotated_count: int = 0


@dataclass(frozen=True)
class RecycleSummary:
    item_count: int
    total_bytes: int
    earliest_purge_after: datetime | None


@dataclass(frozen=True)
class RejectedSummary:
    count: int
    total_bytes: int
    skipped_annotated_count: int
    skipped_annotated_bytes: int


def _annotated_frame_ids(session, frame_ids: list[str]) -> set[str]:
    if not frame_ids:
        return set()
    image_ids = session.scalars(
        select(AnnotationImageRecord.frame_id).where(AnnotationImageRecord.frame_id.in_(frame_ids))
    )
    shape_ids = session.scalars(
        select(AnnotationShapeRecord.frame_id).where(AnnotationShapeRecord.frame_id.in_(frame_ids))
    )
    return set(image_ids) | set(shape_ids)


class FrameRecycleBin:
    def __init__(self, registry: Registry, storage: ObjectStorage, *, retention_days: int = 7, operations_root: Path | None = None) -> None:
        self.registry = registry
        self.storage = storage
        self.retention = timedelta(days=retention_days)
        self.operations_root = operations_root
        if operations_root is not None:
            operations_root.mkdir(parents=True, exist_ok=True)

    def _operation_path(self, action: str, request_id: str) -> Path | None:
        if self.operations_root is None:
            return None
        digest = hashlib.sha256(f"{action}\0{request_id}".encode()).hexdigest()
        return self.operations_root / f"{digest}.json"

    def _load_operation(self, action: str, request_id: str | None) -> dict | None:
        if not request_id:
            return None
        path = self._operation_path(action, request_id)
        if path is None or not path.is_file():
            return None
        return json.loads(path.read_text(encoding="utf-8"))

    def _store_operation(self, action: str, request_id: str | None, result: dict) -> None:
        if not request_id:
            return
        path = self._operation_path(action, request_id)
        if path is None:
            return
        temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
        temporary.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        os.replace(temporary, path)

    @contextmanager
    def _lock_frame_batches(self, frame_ids: list[str]):
        from yolo_factory.frames.selection import batch_lock
        if not isinstance(self.storage, LocalObjectStorage) or not frame_ids:
            yield
            return
        with session_scope(self.registry) as session:
            batch_ids = sorted(set(session.scalars(select(FrameAsset.batch_id).where(FrameAsset.id.in_(frame_ids)))))
        with ExitStack() as stack:
            for batch_id in batch_ids:
                stack.enter_context(batch_lock(self.storage.root, batch_id))
            yield

    def _frame_batch_locations(self, frame_ids: list[str]) -> list[tuple[str, str]]:
        with session_scope(self.registry) as session:
            return list(session.execute(
                select(FrameBatch.id, VideoCollection.task_id)
                .join(VideoCollection, FrameBatch.collection_id == VideoCollection.id)
                .join(FrameAsset, FrameAsset.batch_id == FrameBatch.id)
                .where(FrameAsset.id.in_(frame_ids)).distinct()
            ))

    def _refresh_selection_manifests(self, locations: list[tuple[str, str]]) -> list[str]:
        if not isinstance(self.storage, LocalObjectStorage):
            return []
        from yolo_factory.frames.selection import sync_selection
        failed = []
        for batch_id, task_id in locations:
            relative = f'frame-batches/{task_id}/{batch_id}/selection-manifest.yaml'
            try:
                sync_selection(batch_id, self.storage.root / 'frame-batches' / task_id / batch_id,
                               self.registry, storage_root=self.storage.root, lock_held=True)
            except (OSError, ValueError):
                failed.append(relative)
        return failed

    def trash(self, frame_ids: list[str], *, now: datetime | None = None, request_id: str | None = None) -> int:
        with self._lock_frame_batches(frame_ids):
            locations = self._frame_batch_locations(frame_ids)
            result = self._trash_locked(frame_ids, now=now, request_id=request_id)
            failed = self._refresh_selection_manifests(locations)
            if failed:
                raise OSError(f"could not update selection manifests: {', '.join(failed)}")
            return result

    def _trash_locked(self, frame_ids: list[str], *, now: datetime | None = None, request_id: str | None = None) -> int:
        cached = self._load_operation("trash", request_id)
        if cached is not None:
            return int(cached["affected_count"])
        if not frame_ids:
            return 0
        timestamp = now or datetime.now(timezone.utc)
        with session_scope(self.registry) as session:
            frames = list(session.scalars(select(FrameAsset).where(FrameAsset.id.in_(frame_ids))))
            if len(frames) != len(set(frame_ids)):
                raise KeyError("frame not found")
            changed = 0
            for frame in frames:
                if frame.lifecycle_status == "trashed":
                    continue
                frame.pre_trash_status = frame.status
                frame.lifecycle_status = "trashed"
                frame.trashed_at = timestamp
                frame.purge_after = timestamp + self.retention
                changed += 1
        self._store_operation("trash", request_id, {"affected_count": changed})
        return changed

    def restore(self, frame_ids: list[str], *, request_id: str | None = None) -> int:
        with self._lock_frame_batches(frame_ids):
            locations = self._frame_batch_locations(frame_ids)
            result = self._restore_locked(frame_ids, request_id=request_id)
            failed = self._refresh_selection_manifests(locations)
            if failed:
                raise OSError(f"could not update selection manifests: {', '.join(failed)}")
            return result

    def _restore_locked(self, frame_ids: list[str], *, request_id: str | None = None) -> int:
        cached = self._load_operation("restore", request_id)
        if cached is not None:
            return int(cached["affected_count"])
        if not frame_ids:
            return 0
        with session_scope(self.registry) as session:
            frames = list(session.scalars(select(FrameAsset).where(FrameAsset.id.in_(frame_ids))))
            if len(frames) != len(set(frame_ids)):
                raise KeyError("frame not found")
            changed = 0
            for frame in frames:
                if frame.lifecycle_status != "trashed":
                    continue
                frame.status = frame.pre_trash_status or "candidate"
                frame.lifecycle_status = "active"
                frame.pre_trash_status = None
                frame.trashed_at = None
                frame.purge_after = None
                changed += 1
        self._store_operation("restore", request_id, {"affected_count": changed})
        return changed

    def purge(self, frame_ids: list[str], *, request_id: str | None = None) -> PurgeResult:
        with self._lock_frame_batches(frame_ids):
            locations = self._frame_batch_locations(frame_ids)
            result = self._purge_locked(frame_ids, request_id=request_id)
            failed = self._refresh_selection_manifests(locations)
            final = PurgeResult(result.deleted_count, result.released_bytes, result.failed_keys + tuple(failed), result.skipped_annotated_count)
            self._store_operation('purge', request_id, {'deleted_count': final.deleted_count, 'released_bytes': final.released_bytes, 'failed_keys': list(final.failed_keys)})
            return final

    def _purge_locked(self, frame_ids: list[str], *, request_id: str | None = None) -> PurgeResult:
        cached = self._load_operation("purge", request_id)
        if cached is not None:
            return PurgeResult(int(cached["deleted_count"]), int(cached["released_bytes"]), tuple(cached.get("failed_keys", [])))
        if not frame_ids:
            return PurgeResult(0, 0)
        failed: list[str] = []
        deleted_ids: list[str] = []
        released = 0
        with self._staged_deletions(failed) as staged, session_scope(self.registry) as session:
            frames = list(session.scalars(select(FrameAsset).where(FrameAsset.id.in_(frame_ids))))
            if len(frames) != len(set(frame_ids)):
                raise KeyError("frame not found")
            if any(frame.lifecycle_status != "trashed" for frame in frames):
                raise ValueError("permanent delete is limited to the recycle bin")
            references = self._reference_counts(session)
            for frame in frames:
                source = session.get(VideoAsset, frame.video_id)
                try:
                    frame_key = self._frame_key(frame)
                    source_is_frame = source is not None and self._normalized_key(source.stored_path) == frame_key
                except (OSError, ValueError):
                    source_is_frame = False
                failure, removed = self._delete_frame_file(references, frame, staged)
                if failure:
                    failed.append(failure)
                    continue
                released += int(frame.size_bytes or 0) if removed else 0
                deleted_ids.append(frame.id)
                session.execute(delete(AnnotationShapeRecord).where(AnnotationShapeRecord.frame_id == frame.id))
                session.execute(delete(AnnotationImageRecord).where(AnnotationImageRecord.frame_id == frame.id))
                video_id = frame.video_id
                session.delete(frame)
                session.flush()
                remaining = session.scalar(
                    select(func.count()).select_from(FrameAsset).where(FrameAsset.video_id == video_id)
                ) or 0
                if remaining == 0 and source_is_frame and source is not None:
                    session.delete(source)
        failed.extend(self._delete_thumbnails(deleted_ids))
        result = PurgeResult(len(deleted_ids), released, tuple(failed))
        self._store_operation("purge", request_id, {
            "deleted_count": result.deleted_count,
            "released_bytes": result.released_bytes,
            "failed_keys": list(result.failed_keys),
        })
        return result

    def _delete_stored_keys(self, keys: list[str]) -> tuple[str, ...]:
        failed: list[str] = []
        for key in keys:
            try:
                self.storage.delete(key)
            except ValueError:
                if not isinstance(self.storage, LocalObjectStorage):
                    failed.append(key)
                    continue
                try:
                    legacy_key = Path(key).resolve().relative_to(self.storage.root).as_posix()
                    self.storage.delete(legacy_key)
                except (OSError, ValueError):
                    failed.append(key)
            except OSError:
                failed.append(key)
        return tuple(failed)

    def _delete_thumbnails(self, frame_ids: list[str]) -> list[str]:
        failed: list[str] = []
        if isinstance(self.storage, LocalObjectStorage):
            for frame_id in frame_ids:
                digest = hashlib.sha256(frame_id.encode('utf-8')).hexdigest()
                for group in ('frames', 'annotations'):
                    path = self.storage.root / 'thumbnails' / group / f'{digest}.jpg'
                    try:
                        path.unlink(missing_ok=True)
                    except OSError:
                        failed.append(path.relative_to(self.storage.root).as_posix())
        return failed

    def _frame_key(self, frame: FrameAsset) -> str:
        """Prefer the current location; accept legacy absolute keys under root."""
        if not isinstance(self.storage, LocalObjectStorage):
            return frame.stored_path or frame.storage_key
        root = self.storage.root
        from yolo_factory.frames.selection import managed_path
        primary = managed_path(root, frame.stored_path)
        if not primary.is_file() and frame.storage_key:
            fallback = managed_path(root, frame.storage_key)
            if fallback.is_file():
                from yolo_factory.frames.selection import frame_hash_matches
                if not frame_hash_matches(frame, fallback):
                    raise FileNotFoundError('frame hash missing or does not match fallback')
                primary = fallback
        relative = primary.relative_to(root)
        parts = relative.parts
        if len(parts) < 5 or parts[0] != 'frame-batches' or parts[2] != frame.batch_id:
            raise ValueError('frame path is outside its batch directory')
        if not primary.is_file():
            from yolo_factory.frames.selection import _selection_files
            batch_dir = root.joinpath(*parts[:3])
            matches = [path for path, _, _ in _selection_files(batch_dir) if path.name == primary.name]
            if len(matches) != 1:
                raise FileNotFoundError('frame file is missing or its location is ambiguous')
            primary = managed_path(root, str(matches[0]), batch_dir)
            from yolo_factory.frames.selection import frame_hash_matches
            if not frame_hash_matches(frame, primary):
                raise FileNotFoundError('frame hash missing or does not match candidate')
            relative = primary.relative_to(root)
        return relative.as_posix()

    def _normalized_key(self, value: str) -> str:
        if not isinstance(self.storage, LocalObjectStorage):
            return value
        from yolo_factory.frames.selection import managed_path
        return managed_path(self.storage.root, value).relative_to(self.storage.root).as_posix()

    def _reference_counts(self, session) -> dict[str, set[str]]:
        references: dict[str, set[str]] = {}
        from yolo_factory.frames.selection import managed_path
        rows = [(frame_id, (stored_path, storage_key)) for frame_id, stored_path, storage_key in session.execute(select(FrameAsset.id, FrameAsset.stored_path, FrameAsset.storage_key))]
        shared_videos = set(session.scalars(select(FrameAsset.video_id).group_by(FrameAsset.video_id).having(func.count() > 1)))
        for identity, path in session.execute(select(VideoAsset.id, VideoAsset.stored_path)):
            rows.append((f'video:{identity}', (path,)))
            if identity in shared_videos:
                rows.append((f'video-shared:{identity}', (path,)))
        rows.extend((f'annotation:{identity}', (path,)) for identity, path in session.execute(select(AnnotationImageRecord.frame_id, AnnotationImageRecord.image_path)))
        for owner, values in rows:
            for value in values:
                if not value:
                    continue
                try:
                    key = managed_path(self.storage.root, value).relative_to(self.storage.root).as_posix() if isinstance(self.storage, LocalObjectStorage) else value
                except ValueError:
                    continue
                references.setdefault(key, set()).add(owner)
        return references

    @contextmanager
    def _staged_deletions(self, failed: list[str]):
        # A journal is written before each rename, so a crash leaves the original
        # location and staged file identifiable even before the database commits.
        if not isinstance(self.storage, LocalObjectStorage):
            raise ValueError('safe purge requires local storage')
        directory = self.storage.root / '.operations' / 'purge' / uuid.uuid4().hex
        entries: list[tuple[Path, Path]] = []
        def stage(key: str) -> None:
            original = self.storage.open_path(key)
            directory.mkdir(parents=True, exist_ok=True)
            target = directory / f'{uuid.uuid4().hex}.frame'
            entries.append((original, target))
            journal = directory / 'journal.json'
            temporary = directory / 'journal.tmp'
            with temporary.open('w', encoding='utf-8') as stream:
                json.dump([{'original': str(a), 'staged': str(b)} for a, b in entries], stream, ensure_ascii=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, journal)
            try:
                os.replace(original, target)
            except OSError:
                # A filesystem wrapper may report failure after completing the
                # rename. Never commit a row that still points at that file.
                if target.exists() and not original.exists():
                    try:
                        os.replace(target, original)
                    except OSError as exc:
                        raise RuntimeError('could not restore staged frame') from exc
                raise
        try:
            yield stage
        except BaseException:
            for original, target in reversed(entries):
                if target.exists():
                    original.parent.mkdir(parents=True, exist_ok=True)
                    os.replace(target, original)
            if directory.exists():
                shutil.rmtree(directory)
            raise
        else:
            for original, target in entries:
                try:
                    target.unlink(missing_ok=True)
                except OSError:
                    failed.append(str(target.relative_to(self.storage.root)))
            if directory.exists() and not any(target.exists() for _, target in entries):
                try:
                    shutil.rmtree(directory)
                except OSError:
                    failed.append(str(directory.relative_to(self.storage.root)))

    def _delete_frame_file(self, references: dict[str, set[str]], frame: FrameAsset, staged) -> tuple[str | None, bool]:
        try:
            key = self._frame_key(frame)
            own_references = {frame.id, f'video:{frame.video_id}', f'annotation:{frame.id}'}
            if references.get(key, set()) - own_references:
                references[key].difference_update(own_references)
                return None, False
            staged(key)
            return None, True
        except (OSError, ValueError):
            return frame.stored_path or frame.storage_key or frame.id, False

    def rejected_summary(self, batch_id: str) -> RejectedSummary:
        with session_scope(self.registry) as session:
            if session.get(FrameBatch, batch_id) is None:
                raise KeyError(batch_id)
            rows = list(session.execute(
                select(FrameAsset.id, FrameAsset.size_bytes).where(
                    FrameAsset.batch_id == batch_id,
                    FrameAsset.lifecycle_status == "active",
                    FrameAsset.status.in_(("rejected", "duplicate")),
                )
            ))
            annotated_ids = _annotated_frame_ids(session, [frame_id for frame_id, _ in rows])
            deletable = [(frame_id, size) for frame_id, size in rows if frame_id not in annotated_ids]
            skipped = [(frame_id, size) for frame_id, size in rows if frame_id in annotated_ids]
        return RejectedSummary(
            len(deletable),
            sum(int(size or 0) for _, size in deletable),
            len(skipped),
            sum(int(size or 0) for _, size in skipped),
        )

    def purge_rejected(self, batch_id: str, *, confirm_count: int, request_id: str | None = None) -> PurgeResult:
        from yolo_factory.frames.selection import batch_lock
        if isinstance(self.storage, LocalObjectStorage):
            with batch_lock(self.storage.root, batch_id):
                return self._purge_rejected_locked(batch_id, confirm_count=confirm_count, request_id=request_id)
        return self._purge_rejected_locked(batch_id, confirm_count=confirm_count, request_id=request_id)

    def _purge_rejected_locked(self, batch_id: str, *, confirm_count: int, request_id: str | None = None) -> PurgeResult:
        action = f"purge-rejected:{batch_id}"
        cached = self._load_operation(action, request_id)
        if cached is not None:
            return PurgeResult(
                int(cached["deleted_count"]),
                int(cached["released_bytes"]),
                tuple(cached.get("failed_keys", [])),
                int(cached.get("skipped_annotated_count", 0)),
            )
        failed: list[str] = []
        frame_ids: list[str] = []
        released = 0
        task_id: str | None = None
        with self._staged_deletions(failed) as staged, session_scope(self.registry) as session:
            batch = session.get(FrameBatch, batch_id)
            if batch is None:
                raise KeyError(batch_id)
            collection = session.get(VideoCollection, batch.collection_id)
            task_id = collection.task_id if collection is not None else None
            candidates = list(session.scalars(
                select(FrameAsset).where(
                    FrameAsset.batch_id == batch_id,
                    FrameAsset.lifecycle_status == "active",
                    FrameAsset.status.in_(("rejected", "duplicate")),
                )
            ))
            annotated_ids = _annotated_frame_ids(session, [frame.id for frame in candidates])
            frames = [frame for frame in candidates if frame.id not in annotated_ids]
            skipped_annotated_count = len(candidates) - len(frames)
            if confirm_count != len(frames):
                raise ValueError(f"confirmation count does not match: expected {len(frames)} rejected images without annotations")
            references = self._reference_counts(session)
            for frame in frames:
                source = session.get(VideoAsset, frame.video_id)
                try:
                    frame_key = self._frame_key(frame)
                    source_is_frame = source is not None and self._normalized_key(source.stored_path) == frame_key
                except (OSError, ValueError):
                    source_is_frame = False
                failure, removed = self._delete_frame_file(references, frame, staged)
                if failure:
                    failed.append(failure)
                    continue
                released += int(frame.size_bytes or 0) if removed else 0
                frame_ids.append(frame.id)
                session.execute(delete(AnnotationShapeRecord).where(AnnotationShapeRecord.frame_id == frame.id))
                session.execute(delete(AnnotationImageRecord).where(AnnotationImageRecord.frame_id == frame.id))
                session.delete(frame)
                session.flush()
                if source_is_frame and source is not None:
                    remaining = session.scalar(select(func.count()).select_from(FrameAsset).where(FrameAsset.video_id == source.id)) or 0
                    if remaining == 0:
                        session.delete(source)
            session.flush()
        failed.extend(self._delete_thumbnails(frame_ids))
        if isinstance(self.storage, LocalObjectStorage):
            if task_id:
                from yolo_factory.frames.selection import sync_selection
                try:
                    sync_selection(batch_id, self.storage.root / "frame-batches" / task_id / batch_id, self.registry, storage_root=self.storage.root, lock_held=True)
                except (OSError, ValueError):
                    failed.append(f"frame-batches/{task_id}/{batch_id}/selection-manifest.yaml")
        result = PurgeResult(len(frame_ids), released, tuple(failed), skipped_annotated_count)
        self._store_operation(action, request_id, {
            "deleted_count": result.deleted_count,
            "released_bytes": result.released_bytes,
            "failed_keys": list(result.failed_keys),
            "skipped_annotated_count": result.skipped_annotated_count,
        })
        return result

    def purge_expired(self, *, now: datetime | None = None, limit: int = 100) -> PurgeResult:
        timestamp = now or datetime.now(timezone.utc)
        with session_scope(self.registry) as session:
            frame_ids = list(session.scalars(
                select(FrameAsset.id)
                .where(
                    FrameAsset.lifecycle_status == "trashed",
                    FrameAsset.purge_after.is_not(None),
                    FrameAsset.purge_after <= timestamp,
                )
                .order_by(FrameAsset.purge_after, FrameAsset.id)
                .limit(limit)
            ))
        return self.purge(frame_ids)

    def summary(self) -> RecycleSummary:
        with session_scope(self.registry) as session:
            count, total, earliest = session.execute(
                select(func.count(), func.coalesce(func.sum(FrameAsset.size_bytes), 0), func.min(FrameAsset.purge_after))
                .where(FrameAsset.lifecycle_status == "trashed")
            ).one()
        return RecycleSummary(int(count), int(total), earliest)
