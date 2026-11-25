"""Upload a file over SSH exec in resumable base64 chunks.

The route to this host drops long-lived connections, so a single exec stream
for a multi-megabyte payload fails with "Socket is closed". This appends
base64 chunks and verifies the remote byte count after each one, then decodes
and checks sha256.

Usage:
    python -I scripts/deploy/send-chunked.py <local> <remote> [chunk_bytes]

Host/user default to root@188.239.20.49; override with OMB_SSH_HOST /
OMB_SSH_USER. Set OMB_SSH_KEY to a private key path.
"""

from __future__ import annotations

import base64
import hashlib
import os
import sys
import time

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


def run_once(command: str, stdin_payload: bytes | None = None) -> tuple[int, str, str]:
    client = connect()
    try:
        stdin, stdout, stderr = client.exec_command(command, timeout=300)
        if stdin_payload:
            stdin.write(stdin_payload)
            stdin.flush()
            stdin.channel.shutdown_write()
        out = stdout.read().decode("utf-8", "replace")
        err = stderr.read().decode("utf-8", "replace")
        code = stdout.channel.recv_exit_status()
        return code, out, err
    finally:
        client.close()


def with_retries(command: str, stdin_payload: bytes | None = None, attempts: int = 6) -> str:
    last = ""
    for attempt in range(attempts):
        try:
            code, out, err = run_once(command, stdin_payload)
            if code == 0:
                return out
            last = f"rc={code} out={out[:200]!r} err={err[:200]!r}"
        except Exception as exc:  # noqa: BLE001 - network layer raises many types
            last = f"{type(exc).__name__}: {exc}"
        sys.stderr.write(f"[retry {attempt + 1}/{attempts - 1}] {last}\n")
        time.sleep(2 * (attempt + 1))
    raise SystemExit(f"remote command failed: {last}")


def remote_size(path: str) -> int:
    out = with_retries(f"stat -c %s {path} 2>/dev/null || echo -1")
    return int(out.strip() or -1)


def main(argv: list[str]) -> int:
    if len(argv) < 3:
        print(__doc__)
        return 2
    local, remote = argv[1], argv[2]
    chunk_size = int(argv[3]) if len(argv) > 3 else 262144
    data = open(local, "rb").read()
    digest = hashlib.sha256(data).hexdigest()
    b64 = base64.b64encode(data)
    b64_path = remote + ".b64"
    with_retries(f": > {b64_path}")
    sent = 0
    while sent < len(b64):
        remote_now = remote_size(b64_path)
        if remote_now != sent:
            # A dropped connection can leave a partial chunk behind; cut back to
            # the last verified offset (kept on a base64 quad boundary).
            if remote_now < sent:
                sent = remote_now - remote_now % 4
            with_retries(f"truncate -s {sent} {b64_path} 2>/dev/null || : > {b64_path}")
            continue
        chunk = b64[sent:sent + chunk_size]
        with_retries(f"cat >> {b64_path} <<'OMBCHUNK'\n{chunk.decode('ascii')}\nOMBCHUNK")
        sent += len(chunk)
        sys.stderr.write(f"\r{b64_path}: {sent}/{len(b64)} base64 bytes")
        sys.stderr.flush()
    sys.stderr.write("\n")
    out = with_retries(f"base64 -d {b64_path} > {remote} && sha256sum {remote} | cut -d' ' -f1 && rm -f {b64_path}")
    if out.strip().splitlines()[0] != digest:
        raise SystemExit("checksum mismatch after upload")
    print(f"sent {local} -> {remote} ({len(data)} bytes, sha256 verified)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
