from pathlib import Path

import pytest

from yolo_factory.common.path_safety import (
    UnsafePathError,
    resolve_within,
    validate_path_component,
)


@pytest.mark.parametrize("value", ["native-1", "v1.2.3", "project_name", "A", "a" * 64])
def test_accepts_safe_path_components(value: str) -> None:
    assert validate_path_component(value, "name") == value


@pytest.mark.parametrize(
    "value",
    [
        "",
        ".",
        "..",
        "../escape",
        "..\\escape",
        "a/b",
        "a\\b",
        "C:/Windows/Temp",
        "/etc/passwd",
        ".hidden",
        "name.",
        "name ",
        "name\x00",
        "a" * 65,
        "NUL",
        "con.txt",
        "COM1",
    ],
)
def test_rejects_unsafe_path_components(value: str) -> None:
    with pytest.raises(UnsafePathError):
        validate_path_component(value, "name")


def test_resolve_within_returns_path_inside_root(tmp_path: Path) -> None:
    resolved = resolve_within(tmp_path, "annotation-exports", "task", "native", "v1")
    assert resolved == (tmp_path / "annotation-exports" / "task" / "native" / "v1").resolve()


@pytest.mark.parametrize("part", ["../../..", "../../../../outside"])
def test_resolve_within_rejects_escape(tmp_path: Path, part: str) -> None:
    with pytest.raises(UnsafePathError):
        resolve_within(tmp_path, "annotation-exports", "task", part)


def test_resolve_within_rejects_absolute_part(tmp_path: Path) -> None:
    with pytest.raises(UnsafePathError):
        resolve_within(tmp_path, "annotation-exports", str(tmp_path.parent), "v1")
