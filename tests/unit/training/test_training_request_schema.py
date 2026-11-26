from yolo_factory.api.schemas import TrainingRunCreateRequest
from pydantic import ValidationError
import pytest


def test_server_preset_request_uses_safe_defaults_for_overridden_parameters() -> None:
    request = TrainingRunCreateRequest.model_validate(
        {
            "name": "test",
            "task_type": "segment",
            "dataset_release_id": "dataset-1",
            "base_model": "yolo26s-seg.pt",
            "selected_classes": ["sign"],
            "preset_id": "cpu-balanced",
        }
    )

    assert request.device == "cpu"
    assert request.epochs == 100
    assert request.batch == 1
    assert request.image_size == 320


def test_training_request_rejects_image_size_that_is_not_stride_aligned() -> None:
    with pytest.raises(ValidationError, match="multiple of 32"):
        TrainingRunCreateRequest.model_validate(
            {
                "name": "invalid-size",
                "task_type": "detect",
                "dataset_release_id": "dataset-1",
                "base_model": "yolo11n.pt",
                "selected_classes": ["sign"],
                "image_size": 650,
            }
        )


def test_finetune_request_accepts_explicit_learning_rate() -> None:
    request = TrainingRunCreateRequest.model_validate(
        {
            "name": "finetune",
            "task_type": "segment",
            "dataset_release_id": "dataset-1",
            "base_model": "yolo26s-seg.pt",
            "optimizer": "AdamW",
            "lr0": 0.0001,
        }
    )

    assert request.lr0 == 0.0001


def test_learning_rate_requires_an_explicit_optimizer() -> None:
    with pytest.raises(ValidationError, match="auto overrides lr0"):
        TrainingRunCreateRequest.model_validate(
            {
                "name": "finetune",
                "task_type": "segment",
                "dataset_release_id": "dataset-1",
                "base_model": "yolo26s-seg.pt",
                "lr0": 0.0001,
            }
        )


def test_reproducibility_flags_default_to_a_fixed_seed_and_deterministic_math() -> None:
    request = TrainingRunCreateRequest.model_validate(
        {
            "name": "reproducible",
            "task_type": "detect",
            "dataset_release_id": "dataset-1",
            "base_model": "yolo11n.pt",
        }
    )

    assert request.seed == 42
    # deterministic=True is ultralytics' own default, so this preserves the
    # behaviour of runs made before the flag existed.
    assert request.deterministic is True


def test_deterministic_math_can_be_switched_off_per_run() -> None:
    request = TrainingRunCreateRequest.model_validate(
        {
            "name": "fast",
            "task_type": "detect",
            "dataset_release_id": "dataset-1",
            "base_model": "yolo11n.pt",
            "deterministic": False,
        }
    )

    assert request.deterministic is False


def test_reproducibility_flags_are_accepted_from_the_client() -> None:
    request = TrainingRunCreateRequest.model_validate(
        {
            "name": "reproducible",
            "task_type": "detect",
            "dataset_release_id": "dataset-1",
            "base_model": "yolo11n.pt",
            "seed": 20261126,
            "deterministic": True,
        }
    )

    assert request.seed == 20261126
    assert request.deterministic is True


def test_seed_must_fit_in_an_unsigned_32_bit_integer() -> None:
    with pytest.raises(ValidationError, match="seed"):
        TrainingRunCreateRequest.model_validate(
            {
                "name": "reproducible",
                "task_type": "detect",
                "dataset_release_id": "dataset-1",
                "base_model": "yolo11n.pt",
                "seed": 4_294_967_296,
            }
        )
