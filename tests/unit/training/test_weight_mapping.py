from yolo_factory.training.weight_mapping import check_weight_mapping


def test_mapping_requires_confirmation_unless_exact():
    assert not check_weight_mapping(['a', 'b'], ['a', 'b'])['requires_confirmation']
    assert check_weight_mapping(['a', 'b'], ['b', 'a'])['requires_confirmation']
    assert check_weight_mapping(None, ['a'])['status'] == 'unknown'
    result = check_weight_mapping(['a', 'b'], ['b', 'c'])
    assert result['matched'] == ['b']
    assert result['new_classes'] == ['c']
    assert result['unused_classes'] == ['a']
