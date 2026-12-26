from pathlib import Path
from unittest.mock import patch
import subprocess

import pytest

from yolo_factory.training.weight_inspection import inspect_weight_classes


def test_inspects_torch_model_names_in_id_order(tmp_path: Path):
    torch = pytest.importorskip('torch')
    model = torch.nn.Linear(2, 2)
    model.names = {1: 'dog', 0: 'cat'}
    path = tmp_path / 'weights.pt'
    torch.save({'model': model}, path)
    assert inspect_weight_classes(path, timeout=30) == ['cat', 'dog']


def test_invalid_or_timeout_is_unknown(tmp_path: Path):
    path = tmp_path / 'bad.pt'
    path.write_bytes(b'invalid')
    with patch('yolo_factory.training.weight_inspection.subprocess.run', side_effect=subprocess.TimeoutExpired('worker', 1)):
        assert inspect_weight_classes(path) is None
    assert inspect_weight_classes(path, timeout=30) is None
