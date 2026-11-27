"""End-to-end check that an API restart leaves a live training run alone.

This is the regression for the Windows liveness bug: the executors probed the
runner with ``os.kill(pid, 0)``, which on Windows terminates processes the API
did not spawn. A restart therefore killed every training that had outlived the
previous API process and marked it interrupted.

1. builds a tiny synthetic YOLO dataset and registry (outside the repo),
2. starts the real API and a real ultralytics run through the API,
3. stops that API only, leaving the detached runner training,
4. starts a second API, whose startup recovery used to kill the runner,
5. asserts the run is still ``running``, the runner PID is the same process
   (creation time unchanged) and ``results.csv`` keeps growing,
6. kills the runner and asserts the API settles the run on its own.

Run it with the same interpreter the app uses:

    python scripts/verify-runner-restart.py --device cpu --epochs 40
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

from yolo_factory.common.process_identity import process_creation_time, process_is_running


def _load_sibling(name: str, filename: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


helper = _load_sibling("verify_resume_e2e", "verify-resume-e2e.py")


def results_rows(csv_path: Path) -> int:
    return helper.results_rows(csv_path)


def wait_until(predicate, timeout: float, interval: float, description: str):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    raise SystemExit(f"timed out after {timeout:.0f}s waiting for {description}")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workdir", default=None)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--kill-after-epochs", type=int, default=2)
    args = parser.parse_args()

    os.environ.setdefault("TRAINING_MIN_FREE_DISK_GB", "2")
    os.environ.setdefault("TRAINING_MIN_FREE_DISK_PERCENT", "1")
    os.environ.setdefault("TRAINING_MIN_AVAILABLE_COMMIT_GB", "4")
    os.environ.setdefault("TRAINING_RUNTIME_MIN_AVAILABLE_COMMIT_GB", "2")
    os.environ.setdefault("TRAINING_MIN_AVAILABLE_MEMORY_GB", "2")

    repo_root = Path(__file__).resolve().parents[1]
    workdir = Path(args.workdir) if args.workdir else Path(os.environ.get("TEMP", ".")) / "trainforge-verify-restart"
    storage = workdir / "storage"
    if workdir.exists():
        shutil.rmtree(workdir)
    storage.mkdir(parents=True)

    import torch
    import ultralytics

    helper.seed_registry(storage)
    facts: dict[str, object] = {
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "ultralytics": ultralytics.__version__,
        "device": args.device,
        "epochs": args.epochs,
    }
    print(json.dumps(facts, ensure_ascii=False, indent=2), flush=True)

    api = helper.Api(storage, repo_root)
    try:
        status, created = api.post("/api/training-runs", {
            "name": "restart e2e",
            "task_type": "detect",
            "dataset_release_id": "dataset-synthetic-1.0.0",
            "base_model": "yolo11n.pt",
            "epochs": args.epochs,
            "batch": 4,
            "image_size": helper.IMAGE_SIZE,
            "device": args.device,
            "seed": 20261126,
            "deterministic": True,
        })
        if status != 201:
            raise SystemExit(f"could not start training: {status} {created}")
        run_id = created["id"]
        csv_path = storage / "training-runs" / run_id / "ultralytics" / "results.csv"
        wait_until(
            lambda: results_rows(csv_path) >= args.kill_after_epochs,
            900, 1.0, f"{args.kill_after_epochs} finished epochs",
        )
        payload = api.get(f"/api/training-runs/{run_id}")
        pid = payload["pid"]
        created_at = process_creation_time(pid)
        rows_before = results_rows(csv_path)
        print(f"run {run_id} pid {pid} rows {rows_before}", flush=True)
    finally:
        print("stopping the first API, leaving the runner training", flush=True)
        api.stop()

    if not process_is_running(pid, expected_creation_time=created_at):
        raise SystemExit("the runner died when its API stopped; nothing left to verify")

    api = helper.Api(storage, repo_root)
    try:
        wait_until(
            lambda: api.get(f"/api/training-runs/{run_id}")["status"] == "running",
            120, 1.0, "the restarted API to keep the run running",
        )
        grown = wait_until(
            lambda: (lambda rows: rows if rows > rows_before else 0)(results_rows(csv_path)),
            600, 2.0, "results.csv to keep growing after the restart",
        )
        alive = process_is_running(pid, expected_creation_time=created_at)
        same_process = process_creation_time(pid) == created_at
        # The compute lane must also come back: a lease is only renewed by the
        # process that holds it, so the restarted API has to take it over.
        leased = wait_until(
            lambda: (lambda active: active if active.startswith(f"training-run {run_id}") else None)(
                (api.get("/api/health/details").get("active_work") or {}).get("heavy_operation") or ""
            ),
            180, 2.0, "the restarted API to re-lease the compute lane",
        )
        facts.update({
            "status_after_restart": api.get(f"/api/training-runs/{run_id}")["status"],
            "runner_survived_restart": alive,
            "runner_identity_unchanged": same_process,
            "rows_after_restart": grown,
            "compute_lane_after_restart": leased,
        })
        print(f"restarted API kept the run running (rows {rows_before} -> {grown}) and re-leased the lane", flush=True)

        print("killing the runner", flush=True)
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
        final = wait_until(
            lambda: (lambda p: p if p["status"] in {"failed", "interrupted", "cancelled", "completed"} else None)(
                api.get(f"/api/training-runs/{run_id}")
            ),
            180, 2.0, "the API to settle the dead runner",
        )
        facts.update({"final_status": final["status"], "final_message": final.get("message")})
    finally:
        api.stop()

    print(json.dumps(facts, ensure_ascii=False, indent=2), flush=True)

    problems = []
    if facts.get("status_after_restart") != "running":
        problems.append(f"restart changed the status to {facts.get('status_after_restart')}")
    if not facts.get("runner_survived_restart"):
        problems.append("the runner was gone after the restart")
    if not facts.get("runner_identity_unchanged"):
        problems.append("the runner PID now belongs to a different process")
    if not facts.get("compute_lane_after_restart"):
        problems.append("the restarted API never re-leased the compute lane for the live run")
    if facts.get("final_status") not in {"interrupted", "failed"}:
        problems.append(f"dead runner settled as {facts.get('final_status')}")
    if problems:
        print("\nVERIFY FAILED")
        for problem in problems:
            print(f"- {problem}")
        return 1
    print("\nVERIFY PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
