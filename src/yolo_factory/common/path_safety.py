"""Guards for untrusted values that get turned into filesystem paths.

Any name arrives from HTTP, a form field or a CLI option and is joined onto the
storage root. Pathlib replaces the accumulated prefix when a later part is
absolute, and ``..`` walks upwards, so such values must be rejected before the
first ``mkdir``/``rmtree``/``copy`` call rather than after the write.
"""

from __future__ import annotations

import re
from pathlib import Path

SAFE_COMPONENT_RULE = r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$"

_SAFE_COMPONENT = re.compile(SAFE_COMPONENT_RULE)
_WINDOWS_RESERVED_NAMES = {
    "CON",
    "PRN",
    "AUX",
    "NUL",
    *(f"COM{index}" for index in range(1, 10)),
    *(f"LPT{index}" for index in range(1, 10)),
}


class UnsafePathError(ValueError):
    """Raised when an untrusted value could escape the directory it belongs to."""


def validate_path_component(value: str, field: str) -> str:
    """Return ``value`` unchanged when it is safe as a single directory name."""
    text = value or ""
    if not _SAFE_COMPONENT.fullmatch(text):
        raise UnsafePathError(
            f"{field} must be 1-64 characters of letters, digits, dot, underscore or "
            f"hyphen and must not start with a dot: {value!r}"
        )
    if text.endswith("."):
        raise UnsafePathError(f"{field} must not end with a dot: {value!r}")
    if text.split(".", 1)[0].upper() in _WINDOWS_RESERVED_NAMES:
        raise UnsafePathError(f"{field} is a reserved device name: {value!r}")
    return text


def resolve_within(root: Path, *parts: str, field: str = "path") -> Path:
    """Join ``parts`` onto ``root`` and refuse a result that resolves outside ``root``.

    This is the last line of defence: it catches traversal that arrives as a
    path segment we did not individual-validate (a task id, for instance).
    """
    root_path = root.resolve()
    try:
        resolved = root_path.joinpath(*parts).resolve()
        resolved.relative_to(root_path)
    except (OSError, ValueError) as exc:
        raise UnsafePathError(f"{field} resolves outside the storage root") from exc
    return resolved
