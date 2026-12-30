import json

import pytest

from yolo_factory.evaluation.false_alarm import analyze_alarms, iter_result_items


def frame(index: int, confidence: float | None = None, class_id: int = 0, class_name: str = "light") -> dict:
    detections = [] if confidence is None else [
        {"class_id": class_id, "class_name": class_name, "confidence": confidence}
    ]
    return {"index": index, "detections": detections}


def test_alarm_needs_consecutive_frames():
    frames = [frame(0, 0.9), frame(1, 0.9), frame(2, None), frame(3, 0.9), frame(4, 0.9)]
    analysis = analyze_alarms(frames, fps=10, confidence=0.5, consecutive=3, cooldown_seconds=0)
    assert analysis["totals"]["alarms"] == 0
    # The class was still seen, so it is reported with zero alarms rather than
    # silently dropped: "detected but never alarmed" is the useful reading.
    assert analysis["per_class"][0]["frames_detected"] == 4
    assert analysis["per_class"][0]["alarms"] == 0


def test_alarm_fires_on_nth_frame_and_respects_cooldown():
    frames = [frame(index, 0.9) for index in range(6)]
    analysis = analyze_alarms(frames, fps=1, confidence=0.5, consecutive=3, cooldown_seconds=2)
    # Alarms at t=2 (frames 0-2) and t=4 (cooldown elapsed while still present).
    assert analysis["totals"]["alarms"] == 2
    assert [item["frame_index"] for item in analysis["alarm_frames"]] == [2, 4]
    assert analysis["per_class"][0]["frames_detected"] == 6
    duration_hours = analysis["video"]["duration_seconds"] / 3600
    assert analysis["totals"]["alarms_per_hour"] == pytest.approx(2 / duration_hours, rel=1e-6)


def test_missing_frame_resets_the_streak():
    frames = [frame(0, 0.9), frame(1, 0.9), frame(2, None), frame(3, 0.9), frame(4, 0.9)]
    analysis = analyze_alarms(frames, fps=1, confidence=0.5, consecutive=3, cooldown_seconds=0)
    assert analysis["totals"]["alarms"] == 0


def test_detections_below_the_analysis_threshold_are_ignored():
    frames = [frame(index, 0.3) for index in range(5)]
    analysis = analyze_alarms(frames, fps=1, confidence=0.5, consecutive=3, cooldown_seconds=0)
    assert analysis["totals"]["alarms"] == 0
    assert analysis["totals"]["frames_with_detections"] == 0


def test_classes_are_counted_independently():
    frames = [
        {"index": 0, "detections": [
            {"class_id": 0, "class_name": "light", "confidence": 0.9},
            {"class_id": 1, "class_name": "fan", "confidence": 0.9},
        ]},
        {"index": 1, "detections": [
            {"class_id": 0, "class_name": "light", "confidence": 0.9},
        ]},
        {"index": 2, "detections": [
            {"class_id": 0, "class_name": "light", "confidence": 0.9},
        ]},
    ]
    analysis = analyze_alarms(frames, fps=1, confidence=0.5, consecutive=2, cooldown_seconds=60)
    by_class = {item["class_id"]: item for item in analysis["per_class"]}
    assert by_class[0]["alarms"] == 1
    assert by_class[1]["alarms"] == 0
    assert analysis["totals"]["alarms"] == 1


def test_alarm_frame_list_is_truncated_but_counts_stay_complete():
    frames = [frame(index, 0.9) for index in range(20)]
    analysis = analyze_alarms(
        frames, fps=1, confidence=0.5, consecutive=1, cooldown_seconds=0, alarm_frame_limit=5,
    )
    assert analysis["totals"]["alarms"] == 20
    assert len(analysis["alarm_frames"]) == 5
    assert analysis["alarm_frames_truncated"] is True


def test_iter_result_items_streams_across_tiny_chunks(tmp_path):
    payload = {
        "run_id": "inference-x",
        "mode": "video",
        "items": [
            {"index": 0, "source": "a.mp4", "detections": [{"class_id": 0, "confidence": 0.9}]},
            {"index": 1, "source": "a.mp4", "detections": []},
        ],
        "media": ["out.mp4"],
    }
    path = tmp_path / "result.json"
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    for chunk_size in (7, 64, 1 << 20):
        items = list(iter_result_items(path, chunk_size=chunk_size))
        assert items == payload["items"]


def test_iter_result_items_rejects_a_result_without_items(tmp_path):
    path = tmp_path / "result.json"
    path.write_text('{"media": []}', encoding="utf-8")
    with pytest.raises(ValueError):
        list(iter_result_items(path))


def test_alarm_rate_uses_processed_frames_not_metadata():
    frames = [{'index': i * 2, 'detections': [{'class_id': 0, 'class_name': 'x', 'confidence': 0.9}]} for i in range(4)]
    result = analyze_alarms(frames, fps=10, confidence=0.5, consecutive=1, cooldown_seconds=0, frame_count=1000)
    assert result['totals']['processed_frames'] == 4
    assert result['totals']['alarms_per_1000_frames'] == 1000
    assert result['totals']['alarms_per_hour'] == 36000
    assert result['video']['source_frame_count'] == 1000
    assert result['video']['incomplete'] is True
    assert analyze_alarms([], fps=10, confidence=0.5, consecutive=1, cooldown_seconds=0)['totals']['alarms_per_1000_frames'] is None


def test_ordered_stream_matches_unsorted_input_and_checks_order():
    frames = [frame(0, .9), frame(1, .9), frame(2)]
    kw = dict(fps=10, confidence=.5, consecutive=1, cooldown_seconds=0, frame_count=2)
    streamed = analyze_alarms(iter(frames), ordered_input=True, **kw)
    assert streamed == analyze_alarms(reversed(frames), **kw)
    assert streamed['video']['incomplete'] is False
    with pytest.raises(ValueError, match='increasing'):
        analyze_alarms(reversed(frames), ordered_input=True, **kw)


def test_video_result_spool_produces_compatible_json(tmp_path):
    from yolo_factory.inference.runner import _FrameResultSpool
    spool = _FrameResultSpool()
    items = [frame(0, .9), frame(1)]
    for item in items:
        spool.append(item)
    path = tmp_path / 'result.json'
    spool.publish(path, {'run_id': 'r', 'runtime': 'pt', 'mode': 'video'}, ['out.mp4'])
    assert list(iter_result_items(path, chunk_size=7)) == items
    assert json.loads(path.read_text(encoding='utf-8'))['media'] == ['out.mp4']
