"""End-to-end check that /api/training-runs/{id}/resume really continues training.

This exercises the product path, not a mock:

1. builds a tiny synthetic YOLO dataset and registry (kept outside the repo),
2. starts the real API server (uvicorn, same app factory as production),
3. starts a real ultralytics run through POST /api/training-runs,
4. hard-kills the runner process mid-training to simulate a crash,
5. kills the API server too and starts a new one, so the app's own startup
   recovery (recover_stale_runs) marks the run "interrupted",
6. calls POST /api/training-runs/{id}/resume,
7. asserts the resumed run finishes and that epochs continue from the killed
   checkpoint instead of restarting from epoch 1.

Run it with the same interpreter the app uses:

    python scripts/verify-resume-e2e.py --device cpu --epochs 8

The work directory (dataset, registry, weights) is kept after the run so the
results can be inspected. Nothing is written inside the repo.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageDraw

IMAGE_SIZE = 320
TRAIN_IMAGES = 64
VAL_IMAGES = 16
CLASS_NAME = "block"


def build_dataset(dataset_dir: Path) -> None:
    random.seed(20261126)
    for split, count in (("train", TRAIN_IMAGES), ("val", VAL_IMAGES)):
        (dataset_dir / split / "images").mkdir(parents=True, exist_ok=True)
        (dataset_dir / split / "labels").mkdir(parents=True, exist_ok=True)
        for index in range(count):
            image = Image.new("RGB", (IMAGE_SIZE, IMAGE_SIZE), (40, 44, 48))
            draw = ImageDraw.Draw(image)
            width = random.randint(60, 140)
            height = random.randint(60, 140)
            left = random.randint(0, IMAGE_SIZE - width)
            top = random.randint(0, IMAGE_SIZE - height)
            draw.rectangle(
                [left, top, left + width, top + height],
                fill=(random.randint(150, 255), random.randint(80, 200), random.randint(60, 160)),
            )
            image.save(dataset_dir / split / "images" / f"{split}-{index:03d}.jpg", quality=92)
            center_x = (left + width / 2) / IMAGE_SIZE
            center_y = (top + height / 2) / IMAGE_SIZE
            (dataset_dir / split / "labels" / f"{split}-{index:03d}.txt").write_text(
                f"0 {center_x:.6f} {center_y:.6f} {width / IMAGE_SIZE:.6f} {height / IMAGE_SIZE:.6f}\n",
                encoding="utf-8",
            )
    (dataset_dir / "data.yaml").write_text(
        f"path: .\ntrain: train/images\nval: val/images\nnames: [{CLASS_NAME}]\n",
        encoding="utf-8",
    )


def seed_registry(storage: Path) -> None:
    from yolo_factory.registry.database import create_registry, session_scope
    from yolo_factory.registry.models import AnnotationExport, DatasetRelease, Task

    registry = create_registry(storage / "registry" / "factory.db")
    release_path = storage / "dataset-releases" / "synthetic" / "dataset-v1.0.0"
    build_dataset(release_path)
    # One row per session: the FK order is only guaranteed when the parent is
    # already committed (the models declare no relationships).
    with session_scope(registry) as session:
        session.add(Task(id="synthetic", task_type="detect", annotation_format="yolo-detect",
                         classes_json=json.dumps([CLASS_NAME])))
    with session_scope(registry) as session:
        session.add(AnnotationExport(id="annotation-synthetic-1", task_id="synthetic",
                                     provider_project="synthetic", provider_version="1",
                                     zip_path="annotations.zip", sha256="a" * 64))
    with session_scope(registry) as session:
        session.add(DatasetRelease(id="dataset-synthetic-1.0.0", task_id="synthetic",
                                   annotation_export_id="annotation-synthetic-1", version="1.0.0",
                                   release_path=release_path.relative_to(storage).as_posix(),
                                   status="published"))


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class Api:
    """The real API server in its own process, like production."""

    def __init__(self, storage: Path, repo_root: Path) -> None:
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        environment = os.environ.copy()
        environment.update({
            "VERIFY_STORAGE": str(storage),
            "PYTHONIOENCODING": "utf-8",
            "PYTHONPATH": str(repo_root / "src"),
        })
        code = (
            "import os\n"
            "from pathlib import Path\n"
            "from uvicorn import Config, Server\n"
            "from yolo_factory.api.app import create_app\n"
            "app = create_app(storage_root=Path(os.environ['VERIFY_STORAGE']), "
            "training_engine='ultralytics', auth_enabled=False)\n"
            "Server(Config(app, host='127.0.0.1', port=int(os.environ['VERIFY_PORT']), "
            "log_level='warning')).run()\n"
        )
        environment["VERIFY_PORT"] = str(self.port)
        self.process = subprocess.Popen(
            [sys.executable, "-c", code], env=environment, cwd=str(repo_root),
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        deadline = time.monotonic() + 120
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise SystemExit(f"api process exited with {self.process.returncode}")
            try:
                with urllib.request.urlopen(f"{self.base}/api/health", timeout=2) as response:
                    if response.status == 200:
                        return
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                time.sleep(0.5)
        raise SystemExit("api did not become healthy")

    def get(self, path: str) -> dict:
        with urllib.request.urlopen(f"{self.base}{path}", timeout=30) as response:
            return json.loads(response.read().decode("utf-8"))

    def post(self, path: str, payload: dict) -> tuple[int, dict]:
        request = urllib.request.Request(
            f"{self.base}{path}",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.status, json.loads(response.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            try:
                return exc.code, json.loads(body)
            except json.JSONDecodeError:
                return exc.code, {"detail": body}

    def stop(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=10)


def results_rows(csv_path: Path) -> int:
    if not csv_path.is_file():
        return 0
    lines = [line for line in csv_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return max(0, len(lines) - 1)


def epochs_seen(csv_path: Path) -> list[int]:
    if not csv_path.is_file():
        return []
    lines = [line for line in csv_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(lines) < 2:
        return []
    header = [cell.strip() for cell in lines[0].split(",")]
    column = header.index("epoch")
    return [int(float(line.split(",")[column])) for line in lines[1:]]


def wait_until(predicate, timeout: float, interval: float = 1.0, description: str = "condition"):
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
    parser.add_argument("--device", default="cpu", help="ultralytics device, e.g. 0 or cpu")
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--kill-after-epochs", type=int, default=3)
    parser.add_argument("--keep", default="true")
    args = parser.parse_args()

    # This check is about resume correctness, not about the production memory
    # thresholds; lower them so a laptop with other apps open can still run it.
    os.environ.setdefault("TRAINING_MIN_FREE_DISK_GB", "2")
    os.environ.setdefault("TRAINING_MIN_FREE_DISK_PERCENT", "1")
    os.environ.setdefault("TRAINING_MIN_AVAILABLE_COMMIT_GB", "4")
    os.environ.setdefault("TRAINING_RUNTIME_MIN_AVAILABLE_COMMIT_GB", "2")
    os.environ.setdefault("TRAINING_MIN_AVAILABLE_MEMORY_GB", "2")

    repo_root = Path(__file__).resolve().parents[1]
    workdir = Path(args.workdir) if args.workdir else Path(os.environ.get("TEMP", ".")) / "trainforge-verify-resume"
    storage = workdir / "storage"
    if workdir.exists():
        shutil.rmtree(workdir)
    storage.mkdir(parents=True)

    import torch
    import ultralytics

    seed_registry(storage)

    facts: dict[str, object] = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        "ultralytics": ultralytics.__version__,
        "dataset": {"train": TRAIN_IMAGES, "val": VAL_IMAGES, "image_size": IMAGE_SIZE, "classes": [CLASS_NAME]},
        "epochs": args.epochs,
        "kill_after_epochs": args.kill_after_epochs,
        "device": args.device,
    }
    print(json.dumps(facts, ensure_ascii=False, indent=2))

    api = Api(storage, repo_root)
    try:
        status, created = api.post("/api/training-runs", {
            "name": "resume e2e",
            "task_type": "detect",
            "dataset_release_id": "dataset-synthetic-1.0.0",
            "base_model": "yolo11n.pt",
            "epochs": args.epochs,
            "batch": 4,
            "image_size": IMAGE_SIZE,
            "device": args.device,
            "seed": 20261126,
            "deterministic": True,
        })
        if status != 201:
            raise SystemExit(f"could not start training: {status} {created}")
        run_id = created["id"]
        run_dir = storage / "training-runs" / run_id
        csv_path = run_dir / "ultralytics" / "results.csv"
        print(f"run started: {run_id}")

        # Wait for the kill point, aborting at once if the run ends on its own
        # (the Windows memory gate stops runs between epochs, for example).
        deadline = time.monotonic() + 3600
        while time.monotonic() < deadline:
            payload = api.get(f"/api/training-runs/{run_id}")
            if payload["status"] in {"failed", "interrupted", "cancelled", "completed"}:
                raise SystemExit(
                    f"run ended as {payload['status']} before reaching "
                    f"{args.kill_after_epochs} epochs: {payload.get('message')}"
                )
            if results_rows(csv_path) >= args.kill_after_epochs:
                break
            time.sleep(1)
        else:
            raise SystemExit(f"timed out waiting for {args.kill_after_epochs} finished epochs")

        pid = payload.get("pid")
        killed_epochs = epochs_seen(csv_path)
        last_weight = run_dir / "ultralytics" / "weights" / "last.pt"
        facts["epochs_before_kill"] = killed_epochs
        facts["last_pt_before_kill_bytes"] = last_weight.stat().st_size if last_weight.is_file() else None
        print(f"killing runner pid {pid} after epochs {killed_epochs}")
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(pid)], capture_output=True)
    finally:
        api.stop()

    # A restarted service is what actually runs recovery in production.
    api = Api(storage, repo_root)
    child_id = None
    try:
        wait_until(
            lambda: api.get(f"/api/training-runs/{run_id}")["status"] == "interrupted",
            120, interval=1, description="startup recovery to mark the run interrupted",
        )
        source = api.get(f"/api/training-runs/{run_id}")
        facts["status_after_restart"] = source["status"]

        status, resumed = api.post(f"/api/training-runs/{run_id}/resume",
                                   {"request_id": f"resume-e2e-{int(time.time())}"})
        if status != 201:
            raise SystemExit(f"resume failed: {status} {resumed}")
        child_id = resumed["id"]
        facts["child_run_id"] = child_id
        facts["child_execution_mode"] = resumed["execution_mode"]
        facts["child_source_run_id"] = resumed.get("source_run_id")
        print(f"resumed as {child_id}")

        final = wait_until(
            lambda: (lambda p: p if p["status"] in {"completed", "failed", "interrupted", "cancelled"} else None)(
                api.get(f"/api/training-runs/{child_id}")
            ),
            5400, interval=2, description="resumed run to finish",
        )
        # Ultralytics writes the resume confirmation into the *child's* runner
        # log, e.g. "Resuming training ... from epoch 4 to 8 total epochs".
        child_log = (storage / "training-runs" / child_id / "runner.log").read_text(
            encoding="utf-8", errors="replace"
        )
        resume_match = re.search(r"Resuming training .*? from epoch (\d+) to (\d+) total epochs", child_log)
        best = run_dir / "ultralytics" / "weights" / "best.pt"
        facts.update({
            "child_final_status": final["status"],
            "child_message": final.get("message"),
            "child_metrics": final.get("metrics"),
            "child_artifacts": final.get("artifacts"),
            "epochs_in_results_csv": epochs_seen(csv_path),
            "resume_log_line": resume_match.group(0)[:160] if resume_match else None,
            "best_pt_exists": best.is_file(),
            "results_csv": str(csv_path),
            "finished_at": datetime.now(timezone.utc).isoformat(),
        })
        facts["_resume_from_epoch"] = int(resume_match.group(1)) if resume_match else None
        facts["_resume_to_epoch"] = int(resume_match.group(2)) if resume_match else None
    finally:
        api.stop()

    print(json.dumps(facts, ensure_ascii=False, indent=2))

    problems = []
    if facts.get("child_final_status") != "completed":
        problems.append(f"resumed run ended as {facts.get('child_final_status')}: {facts.get('child_message')}")
    seen = facts.get("epochs_in_results_csv") or []
    if not seen or seen != list(range(1, args.epochs + 1)):
        problems.append(f"results.csv epochs are not 1..{args.epochs}: {seen}")
    killed = facts.get("epochs_before_kill") or []
    if not killed or facts.get("_resume_from_epoch") != killed[-1] + 1:
        problems.append(
            f"resume did not continue at epoch {killed[-1] + 1 if killed else '?'}: "
            f"log line {facts.get('resume_log_line')!r}"
        )
    if not facts.get("best_pt_exists"):
        problems.append("best.pt missing after resume")
    if not args.keep.lower() in {"1", "true", "yes"}:
        shutil.rmtree(workdir, ignore_errors=True)

    if problems:
        print("\nVERIFY FAILED")
        for problem in problems:
            print(f"- {problem}")
        return 1
    print("\nVERIFY PASSED")
    return 0


if __name__ == "__main__":
    sys.exit(main())
