from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import string

SCRYPT_N = 16384
SCRYPT_R = 8
SCRYPT_P = 1
SALT_BYTES = 16
DERIVED_KEY_BYTES = 32
SCRYPT_MAXMEM = 96 * 1024 * 1024

PASSWORD_MIN_LENGTH = 8
PASSWORD_MAX_LENGTH = 128

COMMON_PASSWORDS = frozenset(
    {
        "12345678",
        "123456789",
        "password",
        "passw0rd",
        "qwerty123",
        "11111111",
        "abc12345",
        "iloveyou",
        "admin@123",
        "admin1234",
    }
)

TEMPORARY_PASSWORD_ALPHABET = (
    "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz23456789"
)


class PasswordPolicyError(ValueError):
    pass


def _b64encode(value: bytes) -> str:
    return base64.b64encode(value).decode("ascii")


def _b64decode(value: str) -> bytes:
    return base64.b64decode(value.encode("ascii"))


def hash_password(
    password: str,
    *,
    n: int = SCRYPT_N,
    r: int = SCRYPT_R,
    p: int = SCRYPT_P,
) -> str:
    salt = secrets.token_bytes(SALT_BYTES)
    derived = hashlib.scrypt(
        password.encode("utf-8"),
        salt=salt,
        n=n,
        r=r,
        p=p,
        dklen=DERIVED_KEY_BYTES,
        maxmem=SCRYPT_MAXMEM,
    )
    return f"scrypt${n}${r}${p}${_b64encode(salt)}${_b64encode(derived)}"


def verify_password(stored: str, password: str) -> bool:
    try:
        algorithm, n_raw, r_raw, p_raw, salt_raw, hash_raw = stored.split("$")
        if algorithm != "scrypt":
            return False
        n = int(n_raw)
        r = int(r_raw)
        p = int(p_raw)
        salt = _b64decode(salt_raw)
        expected = _b64decode(hash_raw)
    except (ValueError, TypeError):
        return False
    try:
        derived = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=n,
            r=r,
            p=p,
            dklen=len(expected),
            maxmem=SCRYPT_MAXMEM,
        )
    except (ValueError, MemoryError):
        return False
    return hmac.compare_digest(derived, expected)


# Constant-time decoy used when the account does not exist, so login timing
# does not reveal which usernames are registered.
_DUMMY_HASH = hash_password("timing-decoy-not-a-real-password")


def verify_password_or_dummy(stored: str | None, password: str) -> bool:
    if stored is None:
        verify_password(_DUMMY_HASH, password)
        return False
    return verify_password(stored, password)


def validate_password_policy(password: str, *, username: str | None = None) -> None:
    if len(password) < PASSWORD_MIN_LENGTH:
        raise PasswordPolicyError(f"密码至少 {PASSWORD_MIN_LENGTH} 位")
    if len(password) > PASSWORD_MAX_LENGTH:
        raise PasswordPolicyError(f"密码最多 {PASSWORD_MAX_LENGTH} 位")
    if not any(character.isalpha() for character in password):
        raise PasswordPolicyError("密码必须包含字母")
    if not any(character.isdigit() for character in password):
        raise PasswordPolicyError("密码必须包含数字")
    normalized = password.lower()
    if username and normalized == username.strip().lower():
        raise PasswordPolicyError("密码不能与用户名相同")
    if normalized in COMMON_PASSWORDS:
        raise PasswordPolicyError("密码过于常见，请更换")


def generate_temporary_password(length: int = 16) -> str:
    if length < 12:
        raise ValueError("temporary password must be at least 12 characters")
    while True:
        candidate = "".join(
            secrets.choice(TEMPORARY_PASSWORD_ALPHABET) for _ in range(length)
        )
        if any(character.isalpha() for character in candidate) and any(
            character.isdigit() for character in candidate
        ):
            return candidate


def validate_username(username: str) -> str:
    candidate = username.strip()
    if not 3 <= len(candidate) <= 32:
        raise PasswordPolicyError("用户名长度需为 3-32 位")
    if candidate.lower() == "system":
        raise PasswordPolicyError("该用户名为系统保留")
    allowed = set(string.ascii_letters + string.digits + "._-")
    if any(character not in allowed for character in candidate):
        raise PasswordPolicyError("用户名只能包含字母、数字、点、下划线和中划线")
    return candidate
