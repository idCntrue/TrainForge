"""Minimal non-interactive SSH helper for deployment.

Password is read from the OMB_SSH_PW environment variable and never written
to disk or printed.

Usage:
    python -I scripts/deploy/remote.py exec "command"
    python -I scripts/deploy/remote.py put  <local> <remote> [mode]
    python -I scripts/deploy/remote.py get  <remote> <local>
    python -I scripts/deploy/remote.py putdir <localdir> <remotedir>

Host/user default to root@188.239.20.49; override with OMB_SSH_HOST / OMB_SSH_USER.
Set OMB_SSH_KEY to a private key path to use key auth instead of a password.
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Callable

import paramiko

HOST = os.environ.get("OMB_SSH_HOST", "188.239.20.49")
USER = os.environ.get("OMB_SSH_USER", "root")
KEY = os.environ.get("OMB_SSH_KEY")


def connect() -> paramiko.SSHClient:
    client = paramiko.SSHClient()
    client.set_missing_host_key_policy(paramiko.AutoAddPolicy())
    kwargs: dict = {
        "hostname": HOST,
        "username": USER,
        "timeout": 20,
        "banner_timeout": 30,
        "auth_timeout": 30,
        "look_for_keys": False,
        "allow_agent": False,
    }
    if KEY:
        kwargs["key_filename"] = KEY
    else:
        password = os.environ.get("OMB_SSH_PW")
        if not password:
            sys.exit("OMB_SSH_PW or OMB_SSH_KEY must be set")
        kwargs["password"] = password
    client.connect(**kwargs)
    return client


def with_retries(action: Callable[[paramiko.SSHClient], Any], attempts: int = 4) -> Any:
    """Connection to this host drops intermittently; retry the whole action."""
    last: Exception | None = None
    for i in range(attempts):
        client = None
        try:
            client = connect()
            return action(client)
        except (paramiko.SSHException, OSError, IOError) as exc:
            last = exc
            if i == attempts - 1:
                break
            sys.stderr.write(f"[retry {i + 1}/{attempts - 1}] {type(exc).__name__}: {exc}\n")
            time.sleep(3 * (i + 1))
        finally:
            if client is not None:
                client.close()
    raise last  # type: ignore[misc]


def run(command: str, timeout: float = 1800) -> int:
    timeout = float(os.environ.get("OMB_CMD_TIMEOUT", timeout))
    def action(client: paramiko.SSHClient) -> int:
        _, stdout, stderr = client.exec_command(command, timeout=timeout, get_pty=False)
        out = stdout.read().decode("utf-8", "replace")
        err = stderr.read().decode("utf-8", "replace")
        code = stdout.channel.recv_exit_status()
        sys.stdout.write(out)
        if err:
            sys.stderr.write(err)
        sys.stdout.flush()
        return code

    return with_retries(action)


def send(local: str, remote: str, mode: int | None = None) -> None:
    """Upload over the exec channel: base64 -d on the far side.

    The SFTP subsystem on this host fails intermittently through the route we
    use, while plain exec sessions are stable, so this is the primary path.
    """
    import base64
    import hashlib

    size = os.path.getsize(local)
    with open(local, "rb") as fh:
        payload = base64.b64encode(fh.read())
    digest = hashlib.sha256(open(local, "rb").read()).hexdigest()
    chmod = f" && chmod {mode:o} {remote}" if mode is not None else ""

    def action(client: paramiko.SSHClient) -> str:
        cmd = f"base64 -d > {remote} && sha256sum {remote} | cut -d' ' -f1{chmod}"
        stdin, stdout, stderr = client.exec_command(cmd, timeout=1800)
        stdin.write(payload)
        stdin.flush()
        stdin.channel.shutdown_write()
        out = stdout.read().decode().strip()
        err = stderr.read().decode("utf-8", "replace")
        code = stdout.channel.recv_exit_status()
        if code != 0:
            raise IOError(f"remote write failed: {err[:400]}")
        if out.splitlines()[0] != digest:
            raise IOError("checksum mismatch after upload")
        return out

    with_retries(action)
    print(f"send {local} -> {remote} ({size} bytes, sha256 verified)")


def sftp_put(local: str, remote: str, mode: int | None = None) -> None:
    size = os.path.getsize(local)

    def action(client: paramiko.SSHClient) -> None:
        sftp = client.open_sftp()
        try:
            with open(local, "rb") as fh:
                sftp.putfo(fh, remote, file_size=size)
            if mode is not None:
                sftp.chmod(remote, mode)
            remote_size = sftp.stat(remote).st_size
            if remote_size != size:
                raise IOError(f"size mismatch {remote_size} != {size}")
        finally:
            sftp.close()

    with_retries(action)
    print(f"put {local} -> {remote} ({size} bytes)")


def sftp_get(remote: str, local: str) -> None:
    def action(client: paramiko.SSHClient) -> None:
        sftp = client.open_sftp()
        try:
            sftp.get(remote, local)
        finally:
            sftp.close()

    with_retries(action)
    print(f"get {remote} -> {local}")


def _mkdirs(sftp: paramiko.SFTPClient, path: str) -> None:
    parts = [p for p in path.strip("/").split("/") if p]
    cur = ""
    for part in parts:
        cur += "/" + part
        try:
            sftp.stat(cur)
        except IOError:
            sftp.mkdir(cur)


def sftp_putdir(local_dir: str, remote_dir: str) -> None:
    files: list[tuple[str, str]] = []
    for root, _dirs, names in os.walk(local_dir):
        rel = os.path.relpath(root, local_dir)
        target = remote_dir if rel == "." else remote_dir + "/" + rel.replace("\\", "/")
        for name in names:
            files.append((os.path.join(root, name), target + "/" + name))
    conns = max(1, min(4, len(files)))

    def worker(chunk: list[tuple[str, str]], index: int) -> None:
        def action(client: paramiko.SSHClient) -> None:
            sftp = client.open_sftp()
            try:
                _mkdirs(sftp, remote_dir)
                for src, dst in chunk:
                    size = os.path.getsize(src)
                    with open(src, "rb") as fh:
                        sftp.putfo(fh, dst, file_size=size)
                    if dst.endswith(".sh"):
                        sftp.chmod(dst, 0o755)
            finally:
                sftp.close()

        with_retries(action)
        sys.stderr.write(f"[upload {index}] {len(chunk)} files done\n")

    from concurrent.futures import ThreadPoolExecutor

    chunks = [files[i::conns] for i in range(conns)]
    with ThreadPoolExecutor(max_workers=conns) as pool:
        list(pool.map(lambda pair: worker(pair[1], pair[0]), enumerate(chunks)))
    print(f"putdir {local_dir} -> {remote_dir} ({len(files)} files)")


def main(argv: list[str]) -> int:
    # Container logs carry non-ASCII characters; the Windows console default
    # codec would abort mid-copy and drop the rest of the output.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    if len(argv) < 2:
        print(__doc__)
        return 2
    action = argv[1]
    if action == "exec":
        return run(argv[2])
    if action == "send":
        mode = int(argv[4], 8) if len(argv) > 4 else None
        send(argv[2], argv[3], mode)
        return 0
    if action == "put":
        mode = int(argv[4], 8) if len(argv) > 4 else None
        sftp_put(argv[2], argv[3], mode)
        return 0
    if action == "get":
        sftp_get(argv[2], argv[3])
        return 0
    if action == "putdir":
        sftp_putdir(argv[2], argv[3])
        return 0
    print(f"unknown action {action}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
