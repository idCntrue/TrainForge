"""Bounded reads of mixed inference results, including legacy index arrays."""
from __future__ import annotations

import json
from io import StringIO
from pathlib import Path

from yolo_factory.evaluation.false_alarm import iter_result_items

_MAX_METADATA = 4 * 1024 * 1024


def _tail_metadata(initial: str, stream) -> dict:
    """Discard index arrays without interpreting characters inside strings."""
    output = StringIO()
    output.write('{"_items":[]')
    size = 12
    skipping = False
    in_string = False
    escaped = False
    key_matches = False
    key_length = 0
    field_state = 0  # 1: expect colon; 2: expect array opening bracket
    chunk = initial
    while True:
        position = 0
        while position < len(chunk):
            if skipping:
                end = chunk.find(']', position)
                stop = len(chunk) if end < 0 else end
                if any(char not in '0123456789-, \t\r\n' for char in chunk[position:stop]):
                    raise ValueError('inference result index array is invalid')
                if end < 0:
                    break
                output.write(']')
                size += 1
                position = end + 1
                skipping = False
                continue

            char = chunk[position]
            position += 1
            output.write(char)
            size += 1
            if in_string:
                if escaped:
                    escaped = False
                    key_matches = False
                elif char == '\\':
                    escaped = True
                    key_matches = False
                elif char == '"':
                    in_string = False
                    field_state = 1 if key_matches and key_length == len('item_indexes') else 0
                else:
                    if key_length >= len('item_indexes') or char != 'item_indexes'[key_length]:
                        key_matches = False
                    key_length += 1
            elif char == '"':
                in_string = True
                escaped = False
                key_matches = True
                key_length = 0
                field_state = 0
            elif field_state == 1:
                if char == ':':
                    field_state = 2
                elif char not in ' \t\r\n':
                    field_state = 0
            elif field_state == 2:
                if char == '[':
                    skipping = True
                    field_state = 0
                elif char not in ' \t\r\n':
                    field_state = 0
            if size > _MAX_METADATA:
                raise ValueError('inference result metadata is too large')
        chunk = stream.read(65536)
        if not chunk:
            break
    if skipping:
        raise ValueError('inference result index array is incomplete')
    try:
        value = json.loads(output.getvalue())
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
    allowed_sources = set(run.get('sources') or [])
    blocks: list[dict] = []
    for item in iter_result_items(path, tail_callback=save_tail, max_item_chars=16 * 1024 * 1024):
        if not isinstance(item, dict):
            raise ValueError('invalid inference result item')
        source = str(item.get('source', ''))
        if source not in allowed_sources:
            raise ValueError('inference result contains an unknown source')
        if not blocks or blocks[-1]['source'] != source:
            if len(blocks) >= len(run.get('sources') or []):
                raise ValueError('inference result source items are not contiguous')
            blocks.append({'source': source, 'start': count, 'count': 0})
        blocks[-1]['count'] += 1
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
    if len(sources) != len(run.get('sources') or []) or names != list(run.get('sources') or []):
        raise ValueError('inference result sources do not match the run')
    cursor = 0
    for source in sources:
        name = source.get('source')
        if not isinstance(source.get('item_start'), int) or not isinstance(source.get('item_count'), int):
            if names.count(name) > 1:
                raise ValueError('legacy result has ambiguous duplicate sources')
            source.update(by_source.get(name, {'item_start': 0, 'item_count': 0}))
        if source['item_start'] < 0 or source['item_count'] < 0 or source['item_start'] + source['item_count'] > count:
            raise ValueError('mixed inference source item range is invalid')
        if source['item_count'] and not any(block['source'] == name and block['start'] <= source['item_start'] and
                                            source['item_start'] + source['item_count'] <= block['start'] + block['count']
                                            for block in blocks):
            raise ValueError('mixed inference source item range is inconsistent')
        if source['item_count']:
            if source['item_start'] != cursor:
                raise ValueError('mixed inference source ranges overlap or are incomplete')
            cursor += source['item_count']
        source['item_indexes'] = []
    if cursor != count:
        raise ValueError('mixed inference source ranges are incomplete')
    return {'run_id': run['id'], 'runtime': run['runtime'], 'mode': run['mode'],
            'items': [], 'items_truncated': True, 'item_count': count,
            'detection_count': detections, 'average_inference_ms': speed_total / speed_count if speed_count else None,
            'sources': sources, 'media': metadata.get('media') or []}
