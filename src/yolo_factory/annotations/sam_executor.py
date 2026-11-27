import json
import os
import traceback
import uuid
from pathlib import Path
from threading import Lock
from typing import Callable

from yolo_factory.annotations.sam_runner import predict_with_model


class SamExecutionError(RuntimeError):
    pass


class LocalSamExecutor:
    """Warm, single-model SAM cache for point-prompt segmentation.

    The target server has 800 MB of RAM.  Keeping one model warm per weight
    file (sam2_t + sam2_s + sam2_b) held hundreds of megabytes per model
    forever, so switching weights evicts the previous model instead of
    growing, and ``unload()`` drops the live reference before a training,
    gate or inference subprocess runs.

    Measured on a Windows laptop: import torch+ultralytics 503 MB,
    sam2_t +300 MB, sam2_s +216 MB on top of that (1018.9 MB resident with
    both).  Dropping a model frees ~0 MB of RSS there, but the next load
    reuses the freed heap (sam2_s after dropping sam2_t added 81 MB instead
    of 216 MB), so the cap bounds growth without promising memory back to
    the OS.
    """

    def __init__(self, storage_root: Path, *, python_executable: str | None = None, model_factory: Callable | None = None, predictor: Callable | None = None) -> None:
        self._storage_root = storage_root
        self._model_factory = model_factory or self._create_model
        self._predictor = predictor or predict_with_model
        self._loaded_model: object | None = None
        self._model_path: str | None = None
        self._lock = Lock()

    @staticmethod
    def _create_model(model_path: str):
        from ultralytics import SAM

        return SAM(model_path)

    def _resolve_model_path(self, model_path: str) -> str:
        configured_model_dir = os.environ.get("YOLO_FACTORY_MODEL_DIR")
        path = Path(model_path)
        if configured_model_dir and not path.is_absolute() and path.parent == Path("."):
            candidate = (Path(configured_model_dir) / path.name).resolve()
            if candidate.is_file():
                return str(candidate)
        return model_path

    def _model(self, model_path: str) -> tuple[object, bool]:
        """Return the warm model for ``model_path``; caller holds ``_lock``."""
        path = self._resolve_model_path(model_path)
        if self._loaded_model is not None and self._model_path == path:
            return self._loaded_model, False
        self._loaded_model = None
        self._model_path = None
        model = self._model_factory(path)
        self._loaded_model = model
        self._model_path = path
        return model, True

    def loaded_model_path(self) -> str | None:
        return self._model_path

    def unload(self) -> None:
        """Drop the live model reference (see the class note on what RSS does)."""
        with self._lock:
            self._loaded_model = None
            self._model_path = None

    def run(self, frame_id: str, payload: dict) -> tuple[dict, Path]:
        directory = self._storage_root / "sam-runs" / frame_id / uuid.uuid4().hex
        directory.mkdir(parents=True)
        manifest = directory / "manifest.json"
        manifest.write_text(json.dumps({"frame_id": frame_id, **payload}, ensure_ascii=False, indent=2), encoding="utf-8")
        log_path = directory / "runner.log"
        try:
            with self._lock:
                model, model_was_loaded = self._model(payload["model"])
                result = self._predictor(model, payload)
            result = {**result, "model_was_loaded": model_was_loaded}
            (directory / "result.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
            return result, directory
        except Exception as exc:
            log_path.write_text(traceback.format_exc(), encoding="utf-8")
            raise SamExecutionError(f"SAM inference failed; see {log_path}") from exc
