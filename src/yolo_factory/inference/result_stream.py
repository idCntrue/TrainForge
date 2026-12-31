"""Bounded reads of mixed inference results, including legacy index arrays."""
from __future__ import annotations

import json
import re
from pathlib import Path

from yolo_factory.evaluation.false_alarm import iter_result_items

_INDEXES = re.compile(r'"item_indexes"\s*:\s*\[')
_MAX_METADATA = 4 * 1024 * 1024


def _tail_metadata(initial: str, stream) -> dict:
    """Discard potentially unbounded index arrays before parsing the tail."""
    output = ['{"_items":[]']
    size = 12
    pending = initial
    skipping = False
    while True:
        chunk = stream.read(65536)
        pending += chunk
        eof = not chunk
        while pending:
            if skipping:
                end = pending.find(']')
                if end < 0:
                    pending = ''
                    break
                pending = pending[end + 1:]
                output.append(']')
                skipping = False
            else:
                match = _INDEXES.search(pending)
                if match:
                    segment = pending[:match.end()]
                    output.append(segment)
                    size += len(segment)
                    pending = pending[match.end():]
                    skipping = True
                else:
                    take = len(pending) if eof else max(0, len(pending) - 64)
                    if not take:
                        break
                    output.append(pending[:take])
                    size += take
                    pending = pending[take:]
            if size > _MAX_METADATA:
                raise ValueError('inference result metadata is too large')
        if eof:
            if skipping:
                raise ValueError('inference result index array is incomplete')
            break
    try:
        value = json.loads(''.join(output))
    except (ValueError, TypeError) as exc:
        raise ValueError('inference result metadata is invalid') from exc
    return value


def summarize_mixed(path: Path, run: dict) -> dict:
    metadata: dict = {}
    def save_tail(initial, stream):
        metadata.update(_tail_metadata(initial, stream))

    count = detections = speed_count = 0
    speed_total = 0.0
    by_source: dict[str, dict] = {}
    for item in iter_result_items(path, tail_callback=save_tail, max_item_chars=16 * 1024 * 1024):
        source = str(item.get('source', ''))
        entry = by_source.setdefault(source, {'item_start': count, 'item_count': 0})
        entry['item_count'] += 1
        count += 1
        detections += len(item.get('detections') or [])
        value = (item.get('speed') or {}).get('inference')
        if isinstance(value, (float, int)):
            speed_total += value
            speed_count += 1
    sources = metadata.get('sources')
    if not isinstance(sources, list) or not all(isinstance(source, dict) for source in sources):
        raise ValueError('mixed inference result has no sources')
    names = [source.get('source') for source in sources]
    for source in sources:
        name = source.get('source')
        if not isinstance(source.get('item_start'), int) or not isinstance(source.get('item_count'), int):
            if names.count(name) > 1:
                raise ValueError('legacy result has ambiguous duplicate sources')
            source.update(by_source.get(name, {'item_start': 0, 'item_count': 0}))
        if source['item_start'] < 0 or source['item_count'] < 0 or source['item_start'] + source['item_count'] > count:
            raise ValueError('mixed inference source item range is invalid')
        source['item_indexes'] = []
    return {'run_id': run['id'], 'runtime': run['runtime'], 'mode': run['mode'],
            'items': [], 'items_truncated': True, 'item_count': count,
            'detection_count': detections, 'average_inference_ms': speed_total / speed_count if speed_count else None,
            'sources': sources, 'media': metadata.get('media') or []}
