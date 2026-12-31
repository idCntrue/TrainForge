"""False-alarm statistics over an already-finished video inference run.

The runner stored per-frame detections in ``result.json``; this module applies
alarm semantics on top of them without touching a model:

* a class must be detected with confidence >= the analysis threshold for
  ``consecutive`` frames in a row before the first alarm fires;
* after an alarm, the same class stays silent for ``cooldown_seconds`` even
  while the target keeps being detected;
* a missing frame resets the streak, so isolated flickers never alarm.

The output answers "how many alarms per hour would this model raise on footage
that contains no target", plus the exact frames that triggered an alarm so they
can become negative samples.

Wulabel implements equivalent semantics in ``worker/xlabel_worker/fptest.py``;
this is an independent implementation.
"""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

_ITEMS_START = re.compile(r'"items"\s*:\s*\[')
DEFAULT_ALARM_FRAME_LIMIT = 200


def iter_result_items(path: Path | str, *, chunk_size: int = 1 << 20, tail_callback=None, max_item_chars: int | None = None) -> Iterator[dict[str, Any]]:
    """Stream the ``items`` array of an inference result without loading it all.

    A 3521-frame video result is ~60 MB; ``json.loads`` on it materialises
    hundreds of MB of Python objects, which is exactly what the 800 MB host
    cannot afford while a runner holds other state.  The file is produced by
    this project with a stable structure, so walking the array with
    ``JSONDecoder.raw_decode`` is safe and keeps only one frame in memory.
    """
    decoder = json.JSONDecoder()
    with Path(path).open("r", encoding="utf-8") as stream:
        buffer = stream.read(chunk_size)
        while True:
            match = _ITEMS_START.search(buffer)
            if match is not None:
                break
            chunk = stream.read(chunk_size)
            if not chunk:
                raise ValueError(f"result file has no items array: {path}")
            buffer = buffer[-64:] + chunk
        position = match.end()
        while True:
            while position < len(buffer) and buffer[position] in " \t\r\n,":
                position += 1
            if position < len(buffer):
                if buffer[position] == "]":
                    if tail_callback is not None:
                        tail_callback(buffer[position + 1:], stream)
                    return
                try:
                    item, end = decoder.raw_decode(buffer, position)
                except json.JSONDecodeError:
                    # The item straddles the chunk boundary: keep its start and
                    # read more instead of restarting from the array start.
                    chunk = stream.read(chunk_size)
                    if not chunk:
                        raise ValueError(f"result file ended inside an item: {path}") from None
                    buffer = buffer[position:] + chunk
                    if max_item_chars is not None and len(buffer) > max_item_chars:
                        raise ValueError('inference result item is too large')
                    position = 0
                    continue
                yield item
                position = end
                if position > chunk_size:
                    buffer = buffer[position:]
                    position = 0
                continue
            chunk = stream.read(chunk_size)
            if not chunk:
                raise ValueError(f"result file ended before the items array closed: {path}")
            buffer = buffer[position:] + chunk
            position = 0


def analyze_alarms(
    frames: Iterable[dict[str, Any]],
    *,
    fps: float,
    confidence: float,
    consecutive: int,
    cooldown_seconds: float,
    frame_count: int | None = None,
    alarm_frame_limit: int = DEFAULT_ALARM_FRAME_LIMIT,
    ordered_input: bool = False,
) -> dict[str, Any]:
    """Fold per-frame detections into alarm counts and alarm-frame records.

    ``frames`` yields ``{"index": int, "detections": [{"class_id",
    "class_name", "confidence"}]}`` in any order; they are sorted by index.
    """
    if consecutive < 1:
        raise ValueError("consecutive must be at least 1")
    if cooldown_seconds < 0:
        raise ValueError("cooldown_seconds must not be negative")
    if fps <= 0:
        raise ValueError("fps must be positive")

    state: dict[int, dict[str, Any]] = {}
    alarms: list[dict[str, Any]] = []
    frames_with_detections = 0
    ordered = frames if ordered_input else sorted(frames, key=lambda item: int(item["index"]))
    last_index = -1
    processed_frames = 0
    for frame in ordered:
        index = int(frame["index"])
        if ordered_input and index <= last_index:
            raise ValueError("ordered input must have strictly increasing frame indexes")
        if last_index >= 0 and index > last_index + 1:
            for stats in state.values():
                stats["streak"] = 0
        last_index = max(last_index, index)
        processed_frames += 1
        timestamp = index / fps
        present: dict[int, dict[str, Any]] = {}
        for detection in frame.get("detections") or ():
            score = float(detection.get("confidence", 0.0))
            if score < confidence:
                continue
            class_id = int(detection["class_id"])
            entry = present.get(class_id)
            if entry is None:
                present[class_id] = {
                    "class_id": class_id,
                    "class_name": str(detection.get("class_name", class_id)),
                    "max_confidence": score,
                    "count": 1,
                }
            else:
                entry["max_confidence"] = max(entry["max_confidence"], score)
                entry["count"] += 1
        if present:
            frames_with_detections += 1
        for class_id, entry in present.items():
            stats = state.setdefault(class_id, {
                "class_id": class_id,
                "class_name": entry["class_name"],
                "streak": 0,
                "last_alarm": None,
                "alarms": 0,
                "frames_detected": 0,
                "detections": 0,
            })
            stats["class_name"] = entry["class_name"]
            stats["streak"] += 1
            stats["frames_detected"] += 1
            stats["detections"] += entry["count"]
            if stats["streak"] < consecutive:
                continue
            last_alarm = stats["last_alarm"]
            if last_alarm is not None and timestamp - last_alarm < cooldown_seconds:
                continue
            stats["last_alarm"] = timestamp
            stats["alarms"] += 1
            if len(alarms) < alarm_frame_limit:
                alarms.append({
                    "frame_index": index,
                    "timestamp_ms": round(timestamp * 1000),
                    "class_id": class_id,
                    "class_name": entry["class_name"],
                    "confidence": round(entry["max_confidence"], 4),
                    "detection_count": entry["count"],
                })
        for class_id, stats in state.items():
            if class_id not in present:
                stats["streak"] = 0

    duration_frames = processed_frames
    duration_seconds = duration_frames / fps if duration_frames else 0.0
    per_class = [
        {
            "class_id": stats["class_id"],
            "class_name": stats["class_name"],
            "alarms": stats["alarms"],
            "frames_detected": stats["frames_detected"],
            "detections": stats["detections"],
        }
        for stats in sorted(state.values(), key=lambda item: (-item["alarms"], item["class_id"]))
    ]
    total_alarms = sum(item["alarms"] for item in per_class)
    return {
        "schema_version": 1,
        "kind": "false_alarm",
        "config": {
            "confidence": confidence,
            "consecutive": consecutive,
            "cooldown_seconds": cooldown_seconds,
        },
        "video": {
            "fps": round(fps, 4),
            "frame_count": duration_frames,
            "source_frame_count": frame_count,
            "incomplete": frame_count is not None and processed_frames < frame_count,
            "duration_seconds": round(duration_seconds, 3),
        },
        "totals": {
            "alarms": total_alarms,
            "alarms_per_hour": round(total_alarms / (duration_seconds / 3600), 3) if duration_seconds > 0 else None,
            # Count actual result frames; source metadata can overstate processed frames.
            "alarms_per_1000_frames": round(total_alarms * 1000 / processed_frames, 3) if processed_frames else None,
            "processed_frames": processed_frames,
            "frames_with_detections": frames_with_detections,
        },
        "per_class": per_class,
        "alarm_frames": alarms,
        "alarm_frames_truncated": total_alarms > len(alarms),
    }
