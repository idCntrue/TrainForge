import json
import shutil
import zipfile
import yaml
from dataclasses import dataclass
from pathlib import Path

from sqlalchemy import select

from yolo_factory.annotations.repository import AnnotationRepository
from yolo_factory.common.hashing import sha256_file
from yolo_factory.common.task_metadata import decode_task_classes
from yolo_factory.common.path_safety import resolve_within, validate_path_component
from yolo_factory.registry.database import Registry, session_scope
from yolo_factory.registry.models import AnnotationExport, FrameAsset, Task


@dataclass(frozen=True)
class NativeAnnotationExport:
    export_id: str
    extracted_root: Path
    sample_count: int
    duplicate_samples_skipped: int = 0


def export_reviewed_annotations(task_id: str, export_name: str, storage_root: Path, registry: Registry) -> NativeAnnotationExport:
    from yolo_factory.frames.selection import batch_lock
    with batch_lock(storage_root, f'task:{task_id}'):
        return _export_reviewed_annotations(task_id, export_name, storage_root, registry)


def _export_reviewed_annotations(task_id: str, export_name: str, storage_root: Path, registry: Registry) -> NativeAnnotationExport:
    validate_path_component(export_name, "export_name")
    storage_path = storage_root.resolve()
    root = resolve_within(
        storage_path,
        "annotation-exports",
        task_id,
        "native",
        export_name,
        field="annotation export path",
    )
    export_id = f"annotation-{task_id}-native-{export_name}"
    extracted = root / "extracted"
    with session_scope(registry) as session:
        task = session.get(Task, task_id)
        if task is None:
            raise KeyError(task_id)
        existing = session.get(AnnotationExport, export_id)
        if existing is not None:
            raise ValueError(f"native annotation export already exists: {export_id}; use a new export name")
        classes, _ = decode_task_classes(task.classes_json)
        task_type = task.task_type
    reviewed = AnnotationRepository(registry).list(task_id=task_id, status="reviewed")
    if not reviewed:
        raise ValueError("no reviewed annotations to export")
    shutil.rmtree(extracted, ignore_errors=True)
    images = extracted / "train" / "images"
    labels = extracted / "train" / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    source_index = []
    first_seen: dict[str, str] = {}
    skipped: list[dict[str, str]] = []
    for item in reviewed:
        source = Path(item.image_path)
        image_digest = sha256_file(source)
        if image_digest in first_seen:
            # Identical pixels under two frame ids (usually the same upload
            # imported twice) would trip the split hash-leakage check when
            # they land in different splits, and add no training signal.
            skipped.append({"frame_id": item.frame_id, "duplicate_of": first_seen[image_digest]})
            continue
        first_seen[image_digest] = item.frame_id
        shutil.copy2(source, images / source.name)
        rows = []
        for shape in item.shapes:
            if shape.status != "confirmed":
                # Rejected and still-draft proposals never reach a dataset.
                continue
            expected = "box" if item.task_type == "detect" else "polygon"
            if shape.shape_type != expected:
                raise ValueError(f"shape type mismatch for {item.frame_id}")
            rows.append(f"{shape.class_id} " + " ".join(f"{value:.6f}" for value in shape.coordinates))
        label_content = "\n".join(rows) + ("\n" if rows else "")
        (labels / f"{source.stem}.txt").write_text(label_content, encoding="utf-8")
        with session_scope(registry) as session:
            frame = session.get(FrameAsset, item.frame_id)
            source_group = frame.video_id if frame is not None else item.frame_id
        exported_image = images / source.name
        exported_label = labels / f"{source.stem}.txt"
        source_index.append({
            "frame_id": item.frame_id,
            "image_name": source.name,
            "source_group": source_group,
            "image_sha256": sha256_file(exported_image),
            "label_sha256": sha256_file(exported_label),
        })
    (extracted / "source-index.json").write_text(
        json.dumps(source_index, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (extracted / "classes.txt").write_text("\n".join(classes) + "\n", encoding="utf-8")
    if skipped:
        (extracted / "skipped-duplicates.json").write_text(
            json.dumps(skipped, ensure_ascii=False, indent=2), encoding="utf-8"
        )
    (extracted / "data.yaml").write_text(
        yaml.safe_dump({
            "path": ".",
            "train": "train/images",
            "val": "train/images",
            "nc": len(classes),
            "names": classes,
        }, allow_unicode=True, sort_keys=False),
        encoding="utf-8",
    )
    archive = root / "original.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(item for item in extracted.rglob("*") if item.is_file()):
            info = zipfile.ZipInfo(path.relative_to(extracted).as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o100644 << 16
            bundle.writestr(info, path.read_bytes())
    digest = sha256_file(archive)
    with session_scope(registry) as session:
        session.connection().exec_driver_sql('BEGIN IMMEDIATE')
        current_task = session.get(Task, task_id)
        if current_task is None or current_task.task_type != task_type:
            raise ValueError('任务类型已变化，请重新导出标注')
        session.add(AnnotationExport(id=export_id, task_id=task_id, provider_project="native", provider_version=export_name, zip_path=archive.relative_to(storage_path).as_posix(), sha256=digest))
    return NativeAnnotationExport(export_id, extracted, len(source_index), len(skipped))
