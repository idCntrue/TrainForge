"""Pull one published dataset release from the training host into the local instance.

The training host has no GPU, so datasets are annotated and published there and
then trained on the workstation. This avoids syncing every task's storage: it
copies a single release directory, verifies it against checksums.sha256, and
registers it in the local registry so the local UI can train on it directly.

Usage:
    python -I scripts/pull-dataset.py list
    python -I scripts/pull-dataset.py pull dataset-stop-button-0.1.0
    python -I scripts/pull-dataset.py pull dataset-stop-button-0.1.0 --force

Host/user default to root@188.239.20.49; override with OMB_SSH_HOST /
OMB_SSH_USER / OMB_SSH_KEY. Local storage root comes from configs/system.yaml
(or YOLO_FACTORY_SYSTEM_CONFIG).

What pull does:
  1. tars the release directory on the host and downloads it with scp
  2. verifies every file against the release's checksums.sha256
  3. copies the task config to configs/tasks/<task>.yaml if it is missing
  4. backs up the local SQLite registry, then registers the task (if new), a
     provenance record for the annotation export, and the release itself
Nothing on the host is modified except a temporary tarball under /root/.cache.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import shutil
import sqlite3
import subprocess
import sys
import tarfile
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Callable

import yaml

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

HOST = os.environ.get("OMB_SSH_HOST", "188.239.20.49")
USER = os.environ.get("OMB_SSH_USER", "root")
KEY = os.environ.get("OMB_SSH_KEY") or str(Path.home() / ".ssh" / "id_ed25519")
REMOTE_DATA = os.environ.get("OMB_REMOTE_DATA_ROOT", "/srv/yolo-factory/data")
REMOTE_RELEASES = f"{REMOTE_DATA}/dataset-releases"
REMOTE_TASKS = f"{REMOTE_DATA}/task-configs"
REMOTE_CACHE = "/root/.cache/pull-dataset"
SCP_TIMEOUT_SECONDS = 6 * 60 * 60


@dataclass(frozen=True)
class RemoteRelease:
    release_id: str
    task_id: str
    version: str
    display_name: str
    path: str
    size_bytes: int
    sample_count: int | None


def connect() -> paramiko.SSHClient:
    import paramiko

    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    kwargs: dict[str, Any] = {
        "hostname": HOST,
        "username": USER,
        "timeout": 20,
        "banner_timeout": 30,
        "auth_timeout": 30,
        "look_for_keys": False,
        "allow_agent": False,
    }
    if KEY and Path(KEY).is_file():
        kwargs["key_filename"] = KEY
    else:
        password = os.environ.get("OMB_SSH_PW")
        if not password:
            sys.exit("no SSH key found and OMB_SSH_PW is not set")
        kwargs["password"] = password
    client.connect(**kwargs)
    return client


def remote(command: str, attempts: int = 4, timeout: float = 1800) -> str:
    """Run a command on the host. The link drops; retry the whole command."""
    import paramiko

    last: Exception | None = None
    for attempt in range(attempts):
        client = None
        try:
            client = connect()
            _stdin, stdout, stderr = client.exec_command(command, timeout=timeout)
            out = stdout.read().decode("utf-8", "replace")
            err = stderr.read().decode("utf-8", "replace")
            code = stdout.channel.recv_exit_status()
            if code != 0:
                raise IOError(f"remote command failed (rc={code}): {err.strip()[:400]}")
            return out
        except (paramiko.SSHException, OSError, IOError) as exc:
            last = exc
            if attempt == attempts - 1:
                break
            sys.stderr.write(f"[retry {attempt + 1}/{attempts - 1}] {type(exc).__name__}: {exc}\n")
            time.sleep(3 * (attempt + 1))
        finally:
            if client is not None:
                client.close()
    raise SystemExit(f"remote command failed: {last}")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def list_remote_releases() -> list[RemoteRelease]:
    script = (
        f"cd {REMOTE_RELEASES} 2>/dev/null || exit 0; "
        'for d in */dataset-v*; do [ -d "$d" ] || continue; '
        '[ -f "$d/manifest.yaml" ] || continue; '
        'printf "== %s\\n" "$d"; '
        'sed -n "1,40p" "$d/manifest.yaml"; '
        'printf "== size %s\\n" "$(du -sb "$d" | cut -f1)"; '
        "done"
    )
    output = remote(script)
    releases: list[RemoteRelease] = []
    current: dict[str, Any] = {}
    lines = output.splitlines()
    index = 0
    while index < len(lines):
        line = lines[index]
        if line.startswith("== size "):
            current["size_bytes"] = int(line.split()[2])
            path = str(current.get("path", ""))
            parts = Path(path).parts
            if len(parts) == 2:
                manifest = current.get("manifest") or {}
                task_id = str(manifest.get("task_id") or parts[0])
                version = str(manifest.get("version") or parts[1].replace("dataset-v", ""))
                releases.append(
                    RemoteRelease(
                        release_id=f"dataset-{task_id}-{version}",
                        task_id=task_id,
                        version=version,
                        display_name=str(manifest.get("display_name") or ""),
                        path=path,
                        size_bytes=int(current["size_bytes"]),
                        sample_count=manifest.get("sample_count"),
                    )
                )
            current = {}
            index += 1
            continue
        if line.startswith("== ") and "size" not in line:
            current = {"path": line[3:].strip()}
            block: list[str] = []
            index += 1
            while index < len(lines) and not lines[index].startswith("== "):
                block.append(lines[index])
                index += 1
            current["manifest"] = yaml.safe_load("\n".join(block)) or {}
            continue
        index += 1
    return sorted(releases, key=lambda item: (item.task_id, item.version))


def local_settings() -> tuple[Path, Path]:
    sys.path.insert(0, str(SRC))
    from yolo_factory.config.loader import load_system_config

    config_path = Path(os.environ.get("YOLO_FACTORY_SYSTEM_CONFIG", "configs/system.yaml"))
    if not config_path.is_absolute():
        config_path = REPO / config_path
    storage_root = load_system_config(config_path).storage_root
    return Path(storage_root).resolve(), REPO / "configs" / "tasks"


def scp_download(remote_path: str, local_path: Path) -> None:
    command = [
        "scp",
        "-O",  # legacy protocol: the SFTP subsystem on this host is flaky
        "-i", KEY,
        "-o", "StrictHostKeyChecking=no",
        "-o", "ConnectTimeout=30",
        f"{USER}@{HOST}:{remote_path}",
        str(local_path),
    ]
    last = ""
    for attempt in range(3):
        if local_path.exists():
            local_path.unlink()
        result = subprocess.run(command, capture_output=True, text=True, timeout=SCP_TIMEOUT_SECONDS)
        if result.returncode == 0:
            return
        last = (result.stderr or result.stdout).strip()[-400:]
        sys.stderr.write(f"[scp retry {attempt + 1}/2] {last}\n")
        time.sleep(5 * (attempt + 1))
    raise SystemExit(f"download failed: {last}")


def safe_extract(tar_path: Path, destination: Path) -> None:
    destination = destination.resolve()
    with tarfile.open(tar_path, "r:*") as archive:
        for member in archive.getmembers():
            target = (destination / member.name).resolve()
            try:
                target.relative_to(destination)
            except ValueError as exc:
                raise SystemExit(f"archive member escapes destination: {member.name}") from exc
            if member.issym() or member.islnk():
                raise SystemExit(f"archive contains a link, refusing: {member.name}")
        archive.extractall(destination)


def verify_checksums(root: Path) -> None:
    checksum_path = root / "checksums.sha256"
    if not checksum_path.is_file():
        raise SystemExit("release is missing checksums.sha256")
    expected: dict[str, str] = {}
    for line in checksum_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        digest, _, relative = line.partition("  ")
        if len(digest) != 64 or not relative:
            raise SystemExit(f"invalid checksum line: {line!r}")
        expected[relative] = digest
    actual = {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file() and path != checksum_path
    }
    missing = sorted(set(expected) - actual)
    extra = sorted(actual - set(expected))
    if missing or extra:
        raise SystemExit(f"release file set mismatch: missing={missing[:5]} extra={extra[:5]}")
    bad = [name for name, digest in expected.items() if sha256_file(root / name) != digest]
    if bad:
        raise SystemExit(f"checksum mismatch in {len(bad)} file(s), first: {bad[0]}")


def backup_registry(database: Path) -> Path:
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup = database.with_name(f"factory.before-pull-{stamp}.db")
    source = sqlite3.connect(database)
    target = sqlite3.connect(backup)
    try:
        source.backup(target)
    finally:
        target.close()
        source.close()
    return backup


def register_locally(
    storage_root: Path,
    task_config_dir: Path,
    task_config: dict,
    release: RemoteRelease,
    manifest: dict,
    release_dir: Path,
) -> str:
    from yolo_factory.common.task_metadata import decode_task_classes, encode_task_classes
    from yolo_factory.datasets.reconciliation import register_orphan_release
    from yolo_factory.registry.database import create_registry, session_scope
    from yolo_factory.registry.models import AnnotationExport, DatasetRelease, Task

    task_id = release.task_id
    task_yaml = task_config_dir / f"{task_id}.yaml"
    classes = list(task_config["classes"])
    task_type = str(task_config["task_type"])
    annotation_format = str(task_config.get("annotation_format") or ("yolo-seg" if task_type == "segment" else "yolo-detect"))

    if task_yaml.is_file():
        existing = yaml.safe_load(task_yaml.read_text(encoding="utf-8")) or {}
        if list(existing.get("classes") or []) != classes:
            raise SystemExit(
                f"local task config {task_yaml} has different classes than the release; "
                "refusing to overwrite it"
            )
    else:
        task_yaml.parent.mkdir(parents=True, exist_ok=True)
        task_yaml.write_text(yaml.safe_dump(task_config, allow_unicode=True, sort_keys=False), encoding="utf-8")

    data_yaml = yaml.safe_load((release_dir / "data.yaml").read_text(encoding="utf-8")) or {}
    if list(data_yaml.get("names") or []) != classes:
        raise SystemExit("release data.yaml classes do not match the task config")

    registry = create_registry(storage_root / "registry" / "factory.db")
    export_id = str(manifest["annotation_import_id"])
    release_path = release_dir.relative_to(storage_root.resolve()).as_posix()

    with session_scope(registry) as session:
        task = session.get(Task, task_id)
        if task is None:
            session.add(
                Task(
                    id=task_id,
                    display_name=str(task_config.get("display_name") or task_id),
                    task_type=task_type,
                    annotation_format=annotation_format,
                    classes_json=encode_task_classes(classes, task_config.get("class_display_names") or {}),
                )
            )
        elif decode_task_classes(task.classes_json)[0] != classes or task.task_type != task_type:
            raise SystemExit(f"local task {task_id} exists with a different class contract")

    with session_scope(registry) as session:
        if session.get(AnnotationExport, export_id) is None:
            # The full annotation export stays on the host. The local row records
            # what this workstation actually holds: the release manifest,
            # checksums and split index, archived next to the other exports.
            export_dir = storage_root / "annotation-exports" / task_id / "native"
            export_dir.mkdir(parents=True, exist_ok=True)
            archive = export_dir / f"{export_id}-pulled.zip"
            if not archive.is_file():
                import zipfile

                with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
                    for name in ("manifest.yaml", "checksums.sha256", "split-index.json", "data.yaml"):
                        source = release_dir / name
                        if source.is_file():
                            bundle.write(source, name)
            session.add(
                AnnotationExport(
                    id=export_id,
                    task_id=task_id,
                    provider_project="native",
                    provider_version=f"pulled-{release.version}",
                    zip_path=archive.relative_to(storage_root).as_posix(),
                    sha256=sha256_file(archive),
                )
            )

    with session_scope(registry) as session:
        existing = session.get(DatasetRelease, release.release_id)
        if existing is not None:
            return f"{release.release_id} already registered locally ({existing.status})"

    register_orphan_release(registry, storage_root, release_path)
    return f"{release.release_id} registered (published)"


def fetch_task_config(task_id: str) -> dict:
    text = remote(f"cat {REMOTE_TASKS}/{task_id}.yaml")
    config = yaml.safe_load(text) or {}
    if not isinstance(config, dict) or "classes" not in config:
        raise SystemExit(f"task config for {task_id} on the host is not usable")
    return config


def cmd_list() -> int:
    releases = list_remote_releases()
    if not releases:
        print("no published releases on the host")
        return 1
    width = max(len(item.release_id) for item in releases)
    print(f"{'release'.ljust(width)}  {'samples':>7}  {'size':>9}  display name")
    for item in releases:
        samples = item.sample_count if item.sample_count is not None else "-"
        print(f"{item.release_id.ljust(width)}  {str(samples):>7}  {item.size_bytes / 1024 / 1024:8.1f}M  {item.display_name}")
    return 0


def cmd_pull(release_id: str, force: bool) -> int:
    storage_root, task_config_dir = local_settings()

    matches = [item for item in list_remote_releases() if item.release_id == release_id]
    if not matches:
        raise SystemExit(f"release not found on the host: {release_id} (run: pull-dataset.py list)")
    release = matches[0]

    local_release_dir = storage_root / "dataset-releases" / release.task_id / f"dataset-v{release.version}"
    remote_manifest = yaml.safe_load(remote(f"cat {REMOTE_RELEASES}/{release.path}/manifest.yaml")) or {}
    if not isinstance(remote_manifest, dict) or "annotation_import_id" not in remote_manifest:
        raise SystemExit("release manifest on the host is not usable")

    if local_release_dir.is_dir():
        try:
            verify_checksums(local_release_dir)
        except SystemExit as exc:
            if not force:
                raise SystemExit(
                    f"{local_release_dir} exists but does not verify ({exc}); "
                    "remove it by hand or pass --force to replace it"
                )
        else:
            print(f"local copy already verified: {local_release_dir}")
            print(register_locally(storage_root, task_config_dir, fetch_task_config(release.task_id), release, remote_manifest, local_release_dir))
            return 0

    remote_tar = f"{REMOTE_CACHE}/{release.release_id}.tar"
    print(f"packing {release.path} on the host ({release.size_bytes / 1024 / 1024:.1f} MB)")
    expected = remote(
        f"mkdir -p {REMOTE_CACHE} && rm -f {remote_tar} && "
        f"cd {REMOTE_RELEASES}/{release.task_id} && tar cf {remote_tar} dataset-v{release.version} && "
        f"sha256sum {remote_tar} | cut -d' ' -f1"
    ).strip().splitlines()[-1]

    local_tar = Path(os.environ.get("TEMP", "/tmp")) / f"{release.release_id}.tar"
    print(f"downloading to {local_tar}")
    scp_download(remote_tar, local_tar)
    remote(f"rm -f {remote_tar}")

    digest = sha256_file(local_tar)
    if digest != expected:
        local_tar.unlink(missing_ok=True)
        raise SystemExit(f"download checksum mismatch: expected {expected}, got {digest}")

    staging = local_release_dir.with_name(local_release_dir.name + ".incoming")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    safe_extract(local_tar, staging)
    extracted = staging / f"dataset-v{release.version}"
    if not extracted.is_dir():
        raise SystemExit(f"archive did not contain dataset-v{release.version}")
    verify_checksums(extracted)
    print("checksums verified")

    if local_release_dir.exists():
        if not force:
            raise SystemExit(f"{local_release_dir} appeared during download; not replacing it")
        shutil.rmtree(local_release_dir)
    local_release_dir.parent.mkdir(parents=True, exist_ok=True)
    extracted.rename(local_release_dir)
    shutil.rmtree(staging, ignore_errors=True)
    local_tar.unlink(missing_ok=True)

    task_config = fetch_task_config(release.task_id)
    database = storage_root / "registry" / "factory.db"
    if database.is_file():
        backup = backup_registry(database)
        print(f"registry backed up to {backup}")
    status_line = register_locally(storage_root, task_config_dir, task_config, release, remote_manifest, local_release_dir)

    print()
    print(f"release:  {release.release_id}")
    print(f"samples:  {remote_manifest.get('sample_count', '?')}  splits: {remote_manifest.get('split_counts', {})}")
    print(f"local:    {local_release_dir}")
    print(f"registry: {status_line}")
    return 0


def main(argv: list[str]) -> int:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    if len(argv) < 2:
        print(__doc__)
        return 2
    action = argv[1]
    if action == "list":
        return cmd_list()
    if action == "pull":
        if len(argv) < 3:
            print(__doc__)
            return 2
        return cmd_pull(argv[2], force="--force" in argv[3:])
    print(f"unknown action {action}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
