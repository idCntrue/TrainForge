from __future__ import annotations

from datetime import datetime, timezone

from yolo_factory.feedback.releases import (
    notes_for_version,
    parse_changelog,
    section_for_version,
)

CHANGELOG = """# Changelog

All notable changes to this project will be documented in this file.

## Unreleased

- Something still in progress.
- Another unreleased note.

## 0.2.6-rc.1 - 2026-08-03

- Replace deprecated startup handlers.
- Add operational health evidence.

## 0.2.5 - 2026-07-26

- Persist background jobs.
"""


def test_parse_changelog_collects_only_bullets_under_headings() -> None:
    sections = parse_changelog(CHANGELOG)
    headings = [section.heading for section in sections]
    assert headings == [
        "Unreleased",
        "0.2.6-rc.1 - 2026-08-03",
        "0.2.5 - 2026-07-26",
    ]
    assert sections[1].bullets == [
        "Replace deprecated startup handlers.",
        "Add operational health evidence.",
    ]
    assert sections[0].bullets[0] == "Something still in progress."


def test_notes_for_version_uses_heading_date() -> None:
    notes, published_at = notes_for_version(CHANGELOG, "0.2.6-rc.1")
    assert "Replace deprecated startup handlers." in notes
    assert "Something still in progress." not in notes
    assert published_at == datetime(2026, 8, 3, tzinfo=timezone.utc)


def test_notes_for_version_matches_packaging_style_version() -> None:
    # pyproject.toml spells the same release as 0.2.6rc1.
    section = section_for_version(parse_changelog(CHANGELOG), "0.2.6rc1")
    assert section is not None
    assert section.heading.startswith("0.2.6-rc.1")


def test_unknown_version_has_no_notes() -> None:
    notes, published_at = notes_for_version(CHANGELOG, "9.9.9")
    assert notes == ""
    assert published_at is None


def test_unreleased_bullets_never_leak_into_a_release() -> None:
    # The board is only ever created from APP_VERSION, and the Unreleased
    # section must not be picked up as that version's notes.
    notes, _ = notes_for_version(CHANGELOG, "0.2.6-rc.1")
    assert "still in progress" not in notes
