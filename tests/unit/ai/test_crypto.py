from __future__ import annotations

from pathlib import Path

import pytest
from cryptography.fernet import Fernet

from yolo_factory.ai.crypto import SecretBox, SecretBoxError, last_four, load_or_create_key


def test_secret_box_roundtrip() -> None:
    box = SecretBox(Fernet.generate_key())
    ciphertext = box.encrypt("sk-very-secret")
    assert ciphertext != "sk-very-secret"
    assert box.decrypt(ciphertext) == "sk-very-secret"


def test_secret_box_rejects_another_key() -> None:
    box = SecretBox(Fernet.generate_key())
    other = SecretBox(Fernet.generate_key())
    with pytest.raises(SecretBoxError):
        other.decrypt(box.encrypt("sk-very-secret"))


def test_key_file_is_created_once_and_stays_stable(tmp_path: Path) -> None:
    path = tmp_path / "registry" / "ai_secret.key"
    first = load_or_create_key(path, environ={})
    assert path.is_file()
    second = load_or_create_key(path, environ={})
    assert first == second
    SecretBox(second).decrypt(SecretBox(first).encrypt("value"))


def test_environment_key_wins(tmp_path: Path) -> None:
    path = tmp_path / "ai_secret.key"
    configured = Fernet.generate_key().decode("ascii")
    key = load_or_create_key(path, environ={"YOLO_FACTORY_AI_SECRET_KEY": configured})
    assert key.decode("ascii") == configured
    assert not path.exists()


def test_invalid_environment_key_is_rejected(tmp_path: Path) -> None:
    with pytest.raises(SecretBoxError):
        load_or_create_key(
            tmp_path / "ai_secret.key",
            environ={"YOLO_FACTORY_AI_SECRET_KEY": "not-a-fernet-key"},
        )


def test_last_four() -> None:
    assert last_four("sk-123456") == "3456"
    assert last_four("ab") == ""
