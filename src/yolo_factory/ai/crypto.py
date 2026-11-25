from __future__ import annotations

import os
import uuid
from pathlib import Path

from cryptography.fernet import Fernet, InvalidToken


class SecretBoxError(Exception):
    """The stored API key cannot be read back."""


def _read_key_file(path: Path) -> bytes:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        raise SecretBoxError(f"AI 密钥文件为空：{path}")
    return raw.encode("ascii")


def _write_key_file(path: Path, key: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    temporary.write_text(key.decode("ascii"), encoding="utf-8")
    try:
        os.chmod(temporary, 0o600)
    except OSError:
        # Windows only honours a subset of POSIX modes; the storage directory
        # is already owner-only in the Docker deployment.
        pass
    temporary.replace(path)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def load_or_create_key(path: Path, environ=os.environ) -> bytes:
    """Resolve the encryption key.

    ``YOLO_FACTORY_AI_SECRET_KEY`` wins when set (useful when the database and
    the key file live apart). Otherwise a key file is created next to the
    registry database, so a plain backup of the data volume still restores
    working connections.
    """
    configured = (environ.get("YOLO_FACTORY_AI_SECRET_KEY") or "").strip()
    if configured:
        key = configured.encode("ascii", "ignore")
        try:
            Fernet(key)
        except (ValueError, TypeError) as exc:
            raise SecretBoxError(
                "YOLO_FACTORY_AI_SECRET_KEY 不是有效的 Fernet 密钥（需 32 字节 base64）"
            ) from exc
        return key
    if path.is_file():
        key = _read_key_file(path)
        try:
            Fernet(key)
        except (ValueError, TypeError) as exc:
            raise SecretBoxError(f"AI 密钥文件内容无效：{path}") from exc
        return key
    key = Fernet.generate_key()
    _write_key_file(path, key)
    return key


class SecretBox:
    def __init__(self, key: bytes) -> None:
        self._fernet = Fernet(key)

    def encrypt(self, plaintext: str) -> str:
        return self._fernet.encrypt(plaintext.encode("utf-8")).decode("ascii")

    def decrypt(self, ciphertext: str) -> str:
        try:
            return self._fernet.decrypt(ciphertext.encode("ascii")).decode("utf-8")
        except (InvalidToken, ValueError) as exc:
            raise SecretBoxError(
                "保存的 API Key 已无法解密（密钥文件可能丢失或更换），请重新填写"
            ) from exc


def last_four(api_key: str) -> str:
    cleaned = api_key.strip()
    return cleaned[-4:] if len(cleaned) >= 4 else ""
