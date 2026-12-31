import json
from io import StringIO

import pytest

from yolo_factory.inference.result_stream import _tail_metadata


class TinyChunks(StringIO):
    def read(self, size=-1):
        return super().read(min(size, 7) if size >= 0 else 7)


def test_tail_preserves_escaped_key_like_text_across_chunks():
    error = 'broken: "item_indexes":[1, 2] and escaped \\"quote\\" ] end'
    source = 'folder/"item_indexes":[nested]/video.mp4'
    metadata = {'media': ['preview]".mp4'], 'sources': [
        {'source': source, 'error': error, 'item_indexes': list(range(120000))},
        {'source': 'second', 'error': None, 'item_indexes': [120000]},
    ]}
    tail = ',' + json.dumps(metadata, ensure_ascii=False)[1:]
    result = _tail_metadata(tail[:3], TinyChunks(tail[3:]))
    assert result['media'] == metadata['media']
    assert result['sources'][0]['source'] == source
    assert result['sources'][0]['error'] == error
    assert [item['item_indexes'] for item in result['sources']] == [[], []]


def test_tail_rejects_incomplete_or_non_numeric_index_array():
    with pytest.raises(ValueError, match='incomplete'):
        _tail_metadata(',"sources":[{"item_indexes":[1,2', StringIO(''))
    with pytest.raises(ValueError, match='invalid'):
        _tail_metadata(',"sources":[{"item_indexes":["x]y"]}]}', StringIO(''))
