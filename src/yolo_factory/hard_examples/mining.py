"""Bounded, streaming low-confidence candidate selection."""
from __future__ import annotations

import heapq
import math
from pathlib import Path

from yolo_factory.evaluation.false_alarm import iter_result_items
from yolo_factory.hard_examples.service import add_example, evidence_hash, managed_source

VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.m4v'}


def mine(registry, root: Path, run: dict, task_id: str | None, actor: str,
         low: float, high: float, max_items: int) -> dict:
    path, _ = managed_source(root, run['result_path'])
    sources = run.get('sources') or []
    source_positions = {source: index for index, source in enumerate(sources)}
    frame_positions: dict[str, int] = {}
    candidates = []
    scanned = 0
    # nsmallest consumes the generator in bounded memory (max_items <= 200).
    def scan():
        nonlocal scanned
        for item in iter_result_items(path):
            scanned += 1
            source = item.get('source')
            if source not in source_positions:
                continue
            is_video = Path(source).suffix.lower() in VIDEO_EXTENSIONS
            frame_index = frame_positions.get(source, 0) if is_video else None
            if is_video:
                frame_positions[source] = frame_index + 1
            valid = []
            for detection in item.get('detections') or []:
                try:
                    score = float(detection.get('confidence'))
                except (TypeError, ValueError, AttributeError):
                    continue
                if math.isfinite(score) and 0 <= score <= 1:
                    valid.append((score, detection))
            selected = [(score, detection) for score, detection in valid if low <= score < high]
            if not selected:
                continue
            minimum, detection = min(selected, key=lambda row: row[0])
            selection_minimum = min(score for score, _ in selected)
            key = (minimum, source_positions[source], frame_index if frame_index is not None else -1, scanned)
            yield key, {'source': source, 'source_index': source_positions[source], 'frame_index': frame_index,
                        'media_type': 'video' if is_video else 'image', 'min_confidence': min(score for score, _ in valid),
                        'max_confidence': max(score for score, _ in valid), 'selection_confidence': selection_minimum,
                        'class_name': detection.get('class_name'), 'detections': [d for _, d in valid[:100]],
                        'detection_count': len(valid)}
    candidates = heapq.nsmallest(max_items, scan(), key=lambda row: row[0])
    digest_cache = {}
    created = duplicate = failed = 0
    failures = []
    for _, candidate in candidates:
        try:
            source, relative = managed_source(root, candidate['source'])
            if source not in digest_cache:
                digest_cache[source] = evidence_hash(source, frame_index=None)
            digest = evidence_hash(source, frame_index=candidate['frame_index'], source_digest=digest_cache[source])
            ref = {'inference_run_id': run['id'], 'source_index': candidate['source_index'],
                   'model_version_id': run.get('model_version_id'), 'imported_model_id': run.get('imported_model_id'),
                   'min_confidence': candidate['min_confidence'], 'max_confidence': candidate['max_confidence'],
                   'selection_confidence': candidate['selection_confidence'], 'detection_count': candidate['detection_count'],
                   'detections': candidate['detections']}
            _, exists = add_example(registry, task_id=task_id, source_type='low_confidence', source_ref=ref,
                media_type=candidate['media_type'], source_path=relative, frame_index=candidate['frame_index'],
                image_sha256=digest, class_name=candidate['class_name'], feedback_type='low_confidence', note=None, actor=actor)
            duplicate += int(exists)
            created += int(not exists)
        except (ValueError, OSError) as exc:
            failed += 1
            failures.append({'source_index': candidate['source_index'], 'frame_index': candidate['frame_index'], 'reason': str(exc)})
    return {'scanned': scanned, 'candidates': len(candidates), 'created': created,
            'duplicates': duplicate, 'failed': failed, 'failures': failures}
