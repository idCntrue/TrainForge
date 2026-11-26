from __future__ import annotations

import ctypes
import ctypes.wintypes
import functools
import os
import subprocess
from pathlib import Path


class ProcessOwnershipError(RuntimeError):
    pass


_SYNCHRONIZE = 0x00100000
_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_ERROR_ACCESS_DENIED = 5
_WAIT_OBJECT_0 = 0x00000000
_WAIT_TIMEOUT = 0x00000102


@functools.lru_cache(maxsize=1)
def _kernel32():
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.OpenProcess.restype = ctypes.c_void_p
    kernel32.OpenProcess.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_uint32]
    kernel32.WaitForSingleObject.restype = ctypes.c_uint32
    kernel32.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    kernel32.GetProcessTimes.restype = ctypes.c_int
    kernel32.GetProcessTimes.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.wintypes.FILETIME),
        ctypes.POINTER(ctypes.wintypes.FILETIME),
        ctypes.POINTER(ctypes.wintypes.FILETIME),
        ctypes.POINTER(ctypes.wintypes.FILETIME),
    ]
    kernel32.CloseHandle.restype = ctypes.c_int
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]
    return kernel32


def process_creation_time(pid: int, *, platform_name: str | None = None) -> int | None:
    """Kernel start time of a process, to tell a reused PID from the one we started.

    Windows reports 100 ns FILETIME ticks, Linux the start time in clock ticks;
    the value is only compared with itself, so the unit does not matter.
    """
    platform_name = platform_name or os.name
    if not pid or pid <= 0:
        return None
    if platform_name == "nt":
        kernel32 = _kernel32()
        handle = kernel32.OpenProcess(_SYNCHRONIZE | _PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return None
        try:
            return _windows_creation_time(handle, kernel32)
        finally:
            kernel32.CloseHandle(handle)
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    # The comm field can contain spaces and parentheses, so cut after the last
    # ")"; the remaining fields start at field 3 (state) and starttime is 22.
    _pid, _comm, rest = stat.rpartition(")")
    fields = rest.split()
    try:
        return int(fields[22 - 3])
    except (IndexError, ValueError):
        return None


def process_is_running(
    pid: int,
    *,
    expected_creation_time: int | None = None,
    platform_name: str | None = None,
) -> bool:
    """Does this PID still belong to the process we started? Never signals it.

    On Windows ``os.kill(pid, 0)`` is not a probe: CPython opens the target
    with PROCESS_ALL_ACCESS and calls TerminateProcess, so checking a runner
    this API did not spawn (a detached training process after an API restart)
    kills it and still reports failure — the check itself stopped running
    trainings and marked them interrupted. Waiting on a SYNCHRONIZE handle is
    read-only, and the creation time keeps a recycled PID from passing as ours.
    """
    platform_name = platform_name or os.name
    if not pid or pid <= 0:
        return False
    if platform_name == "nt":
        return _windows_process_running(pid, expected_creation_time)
    return _posix_process_running(pid, expected_creation_time)


def _windows_process_running(pid: int, expected_creation_time: int | None) -> bool:
    kernel32 = _kernel32()
    handle = kernel32.OpenProcess(_SYNCHRONIZE | _PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        # Access denied means the PID exists under another account; anything
        # else (ERROR_INVALID_PARAMETER for a free PID) means no such process.
        return ctypes.get_last_error() == _ERROR_ACCESS_DENIED
    try:
        state = kernel32.WaitForSingleObject(handle, 0)
        if state == _WAIT_OBJECT_0:
            return False
        if state != _WAIT_TIMEOUT:
            # Unknown state: assume alive rather than interrupt a live run.
            return True
        if expected_creation_time is None:
            return True
        created = _windows_creation_time(handle, kernel32)
        return created is None or created == expected_creation_time
    finally:
        kernel32.CloseHandle(handle)


def _windows_creation_time(handle: int, kernel32) -> int | None:
    creation = ctypes.wintypes.FILETIME()
    exit_time = ctypes.wintypes.FILETIME()
    kernel_time = ctypes.wintypes.FILETIME()
    user_time = ctypes.wintypes.FILETIME()
    if not kernel32.GetProcessTimes(
        handle,
        ctypes.byref(creation),
        ctypes.byref(exit_time),
        ctypes.byref(kernel_time),
        ctypes.byref(user_time),
    ):
        return None
    return (creation.dwHighDateTime << 32) | creation.dwLowDateTime


def _posix_process_running(pid: int, expected_creation_time: int | None) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    except OSError:
        return False
    if expected_creation_time is None:
        return True
    created = process_creation_time(pid, platform_name="posix")
    return created is None or created == expected_creation_time


def process_command_line(pid: int, *, platform_name: str | None = None) -> str | None:
    platform_name = platform_name or os.name
    try:
        if platform_name == "nt":
            result = subprocess.run(
                [
                    "powershell.exe",
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    f"(Get-CimInstance Win32_Process -Filter 'ProcessId = {pid}').CommandLine",
                ],
                check=False,
                capture_output=True,
                text=True,
                timeout=3,
            )
            value = result.stdout.strip()
            return value or None
        proc_command = Path(f"/proc/{pid}/cmdline")
        if proc_command.is_file():
            return proc_command.read_bytes().replace(b"\x00", b" ").decode("utf-8", errors="replace").strip() or None
        result = subprocess.run(
            ["ps", "-p", str(pid), "-o", "command="],
            check=False,
            capture_output=True,
            text=True,
            timeout=3,
        )
        value = result.stdout.strip()
        return value or None
    except (OSError, subprocess.SubprocessError):
        return None


def verify_persisted_process(
    *,
    pid: int,
    command_line: str | None,
    token: str | None,
    manifest_path: Path,
    module_name: str,
) -> None:
    expected_manifest = str(manifest_path.resolve())
    token_matches = bool(token and command_line and token in command_line)
    legacy_matches = bool(
        not token
        and command_line
        and module_name in command_line
        and expected_manifest in command_line
    )
    if not token_matches and not legacy_matches:
        raise ProcessOwnershipError(
            f"Refusing to terminate PID {pid}: persisted runner identity does not match the live process"
        )
