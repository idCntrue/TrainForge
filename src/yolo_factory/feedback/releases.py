from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import select, update

from yolo_factory.feedback.models import AppRelease
from yolo_factory.registry.database import Registry, session_scope
from yolo_factory.registry.models import utc_now

logger = logging.getLogger(__name__)

_HEADING = re.compile(r"^##\s+(?!#)(.+?)\s*$")
_DATE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")


@dataclass(frozen=True)
class ChangelogSection:
    heading: str
    bullets: list[str]


def parse_changelog(text: str) -> list[ChangelogSection]:
    """Split a Keep-a-Changelog file into ``## heading`` sections.

    Only bullet lines directly under each heading are collected; prose and the
    ``# Changelog`` title are ignored.
    """
    sections: list[ChangelogSection] = []
    heading: str | None = None
    bullets: list[str] = []

    def flush() -> None:
        if heading is not None:
            sections.append(ChangelogSection(heading=heading, bullets=list(bullets)))

    for raw in text.splitlines():
        match = _HEADING.match(raw)
        if match is not None:
            flush()
            heading = match.group(1).strip()
            bullets = []
            continue
        if heading is None:
            continue
        line = raw.strip()
        if line.startswith("- "):
            bullets.append(line[2:].strip())
    flush()
    return sections


def _normalize_version(value: str) -> str:
    return re.sub(r"[^0-9a-z]", "", value.lower())


def section_for_version(
    sections: list[ChangelogSection], version: str
) -> ChangelogSection | None:
    wanted = _normalize_version(version)
    for section in sections:
        first = section.heading.split()[0] if section.heading.split() else ""
        candidate = _normalize_version(first)
        if candidate and (candidate == wanted or candidate.startswith(wanted) or wanted.startswith(candidate)):
            return section
    return None


def notes_for_version(changelog_text: str, version: str) -> tuple[str, datetime | None]:
    """Return (notes, published_at) for ``version``.

    ``published_at`` comes from the ``YYYY-MM-DD`` in the section heading when
    there is one. An ``Unreleased`` section is never a release.
    """
    sections = parse_changelog(changelog_text)
    section = section_for_version(sections, version)
    if section is None:
        return "", None
    notes = "\n".join(f"• {bullet}" for bullet in section.bullets)
    date_match = _DATE.search(section.heading)
    published_at = None
    if date_match is not None:
        try:
            day = datetime.strptime(date_match.group(1), "%Y-%m-%d")
        except ValueError:
            day = None
        if day is not None:
            published_at = day.replace(tzinfo=timezone.utc)
    return notes, published_at


@dataclass(frozen=True)
class ReleaseInfo:
    id: str
    version: str
    title: str
    notes: str
    published_at: datetime
    is_current: bool


def ensure_current_release(
    registry: Registry,
    version: str,
    changelog_path: Path | None = None,
) -> ReleaseInfo:
    """Register the running version's board and flag it as current.

    Idempotent: every startup calls it. Notes are only filled in on creation so
    an administrator's edits are never overwritten by a redeploy.
    """
    changelog_text = ""
    if changelog_path is not None and changelog_path.is_file():
        try:
            changelog_text = changelog_path.read_text(encoding="utf-8")
        except OSError:
            logger.warning("could not read %s for release notes", changelog_path)
    notes, published_at = notes_for_version(changelog_text, version)

    with session_scope(registry) as session:
        release = session.scalar(select(AppRelease).where(AppRelease.version == version))
        if release is None:
            release = AppRelease(
                id=f"rel-{uuid.uuid4().hex[:16]}",
                version=version,
                title=f"{version} 版本",
                notes=notes,
                published_at=published_at or utc_now(),
                is_current=True,
            )
            session.add(release)
            session.flush()
        else:
            if not release.notes:
                release.notes = notes
            release.is_current = True
        session.execute(
            update(AppRelease)
            .where(AppRelease.id != release.id)
            .values(is_current=False)
        )
        return ReleaseInfo(
            id=release.id,
            version=release.version,
            title=release.title,
            notes=release.notes,
            published_at=release.published_at,
            is_current=True,
        )
