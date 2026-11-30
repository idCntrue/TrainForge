"""Out-of-process evaluation executor with lifecycle ownership.

Same contract as the inference executor: the job outlives the HTTP request, the
compute lease stays held until the subprocess exits, progress is pulled from a
JSONL file the runner appends to, and a PID is only signalled after its command
line and creation time are verified.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path

from yolo_factory.common.json_lines import read_json_lines_since
from yolo_factory.common.operation_guard import (
    ActiveHeavyOperationError,
    HeavyOperationGuard,
    HeavyOperationLease,
)
from yolo_factory.common.process_identity import (
    ProcessOwnershipError,
    process_command_line as _process_command_line,
    process_creation_time,
    process_is_running,
    verify_persisted_process,
)
from yolo_factory.evaluation.repository import EvaluationRunRepository


class EvaluationExecutionError(RuntimeError):
    pass


class LocalEvaluationExecutor:
    def __init__(
        self,
        repository: EvaluationRunRepository,
        storage_root: Path,
        *,
        python_executable: str | None = None,
        lease_guard: HeavyOperationGuard | None = None,
    ) -> None:
        self._repository = repository
        self._storage_root = storage_root
        self._python = python_executable or sys.executable
        self._lease_guard = lease_guard
        self._leases: dict[str, HeavyOperationLease] = {}
        self._processes: dict[str, subprocess.Popen] = {}

    def _hold_run_lease(self, run_id: str) -> None:
        guard = self._lease_guard
        if guard is None or run_id in self._leases:
            return
        self._leases[run_id] = guard.hold(f"evaluation-run {run_id}")

    def _ensure_run_lease(self, run_id: str) -> None:
        try:
            self._hold_run_lease(run_id)
        except ActiveHeavyOperationError:
            pass

    def _release_run_lease(self, run_id: str) -> None:
        lease = self._leases.pop(run_id, None)
        if lease is not None:
            lease.release()

    def start(self, run_id: str, payload: dict) -> dict:
        self._hold_run_lease(run_id)
        try:
            return self._start_held(run_id, payload)
        except BaseException:
            self._release_run_lease(run_id)
            raise

    def _start_held(self, run_id: str, payload: dict) -> dict:
        run = self._repository.get_required(run_id)
        if run["status"] != "queued":
            raise EvaluationExecutionError(f"cannot start evaluation from {run['status']}")
        directory = self._storage_root / "evaluation-runs" / run_id
        directory.mkdir(parents=True, exist_ok=False)
        manifest = directory / "manifest.json"
        manifest.write_text(json.dumps({"evaluation_id": run_id, **payload}, ensure_ascii=False, indent=2), encoding="utf-8")
        log_stream = (directory / "runner.log").open("ab")
        creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == "nt" else 0
        process_token = uuid.uuid4().hex
        process = subprocess.Popen(
            [
                self._python,
                "-m",
                "yolo_factory.evaluation.runner",
                "--manifest",
                str(manifest),
                "--process-token",
                process_token,
            ],
            stdout=log_stream,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )
        log_stream.close()
        self._processes[run_id] = process
        (directory / "process.json").write_text(
            json.dumps(
                {
                    "pid": process.pid,
                    "python": self._python,
                    "token": process_token,
                    "creation_time": process_creation_time(process.pid),
                    "manifest_path": str(manifest.resolve()),
                },
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        return self._repository.update(
            run_id, "running", progress=2, message="Evaluation runner started",
            pid=process.pid, run_directory=str(directory),
        )

    def refresh(self, run_id: str) -> dict:
        run = self._refresh_run(run_id)
        if run["status"] == "running":
            self._ensure_run_lease(run_id)
        elif run["status"] not in {"queued"}:
            self._release_run_lease(run_id)
        return run

    def _refresh_run(self, run_id: str) -> dict:
        run = self._repository.get_required(run_id)
        if run["status"] not in {"queued", "running"}:
            process = self._processes.get(run_id)
            if process is not None and process.poll() is not None:
                self._processes.pop(run_id, None)
            return run
        run_directory = Path(run["run_directory"]) if run.get("run_directory") else None
        if run_directory is not None:
            progress_path = run_directory / "progress.jsonl"
            if progress_path.is_file():
                process_metadata_path = run_directory / "process.json"
                process_metadata = _read_json(process_metadata_path)
                batch = read_json_lines_since(
                    progress_path,
                    offset=int(process_metadata.get("progress_offset", 0)),
                    identity=process_metadata.get("progress_identity"),
                )
                if batch.events:
                    event = batch.events[-1]
                    status = event.get("status", "running")
                    result_path = run_directory / "result.json"
                    output_directory = run_directory / "outputs" if status == "completed" else None
                    if status == "completed" and not result_path.is_file():
                        status = "failed"
                        event["message"] = "Evaluation runner reported completion without a completed result"
                    updated = self._repository.update(
                        run_id,
                        status,
                        progress=float(event.get("progress", run["progress"])),
                        message=event.get("message", run["message"]),
                        output_directory=str(output_directory) if output_directory else None,
                        result_path=str(result_path) if status == "completed" and result_path.is_file() else None,
                    )
                    process_metadata.update({
                        "progress_offset": batch.offset,
                        "progress_identity": batch.identity,
                    })
                    _write_json_atomic(process_metadata_path, process_metadata)
                    if status in {"completed", "failed", "cancelled", "interrupted"}:
                        process = self._processes.get(run_id)
                        if process is not None and process.poll() is not None:
                            self._processes.pop(run_id, None)
                    return updated
        process = self._processes.get(run_id)
        return_code = process.poll() if process is not None else None
        if process is not None and return_code is not None:
            self._processes.pop(run_id, None)
            if return_code == 0:
                return self._repository.update(
                    run_id, "failed", progress=100,
                    message="Evaluation runner exited cleanly without a completed result",
                )
            return self._repository.update(run_id, "failed", progress=100, message=f"Evaluation runner exited with code {return_code}")
        return run

    def cancel(self, run_id: str) -> dict:
        run = self._repository.get_required(run_id)
        if run["status"] not in {"queued", "running"}:
            self._release_run_lease(run_id)
            return run
        process = self._processes.get(run_id)
        if process is not None and process.poll() is None:
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=3)
        elif run.get("pid") and _runner_alive(run["pid"], run.get("run_directory")):
            if not run.get("run_directory"):
                raise ProcessOwnershipError(
                    f"Refusing to terminate PID {run['pid']}: evaluation run has no persisted directory"
                )
            run_directory = Path(run["run_directory"])
            try:
                metadata = json.loads((run_directory / "process.json").read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                metadata = {}
            verify_persisted_process(
                pid=run["pid"],
                command_line=_process_command_line(run["pid"]),
                token=metadata.get("token"),
                manifest_path=run_directory / "manifest.json",
                module_name="yolo_factory.evaluation.runner",
            )
            os.kill(run["pid"], signal.SIGTERM)
            deadline = time.monotonic() + 3
            while _process_exists(run["pid"]) and time.monotonic() < deadline:
                time.sleep(0.02)
        try:
            return self._repository.update(run_id, "cancelled", progress=run["progress"], message="Cancellation requested")
        finally:
            self._release_run_lease(run_id)

    def recover_stale_runs(self) -> list[dict]:
        recovered = []
        for run in self._repository.list(statuses=("queued", "running")):
            current = self.refresh(run["id"])
            if current["status"] in {"queued", "running"} and (
                not current.get("pid") or not _runner_alive(current["pid"], current.get("run_directory"))
            ):
                recovered.append(self._repository.update(
                    current["id"], "interrupted", progress=current["progress"],
                    message="Runner process is no longer available",
                ))
                self._release_run_lease(current["id"])
            elif current["status"] == "running":
                self._ensure_run_lease(current["id"])
        return recovered


def _process_exists(pid: int) -> bool:
    return process_is_running(pid)


def _runner_alive(pid: int, run_directory: str | None) -> bool:
    if not _process_exists(pid):
        return False
    if not run_directory:
        return True
    expected = _read_json(Path(run_directory) / "process.json").get("creation_time")
    if not expected:
        return True
    created = process_creation_time(pid)
    return created is None or created == expected


def _read_json(path: Path) -> dict:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _write_json_atomic(path: Path, payload: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, sort_keys=True), encoding="utf-8")
    temporary.replace(path)
