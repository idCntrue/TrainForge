import ast
import json
import subprocess
import sys
import tempfile
from pathlib import Path

# Loading a .pt file runs torch.load on attacker-controlled pickle data, so the
# inspection runs in a separate interpreter: a hostile checkpoint cannot reach
# the API process' memory or keep it hostage.  The child writes its verdict to a
# file instead of stdout so stray prints from a crafted model cannot spoof it.
_PT_INSPECTION_SCRIPT = """\
import json
import sys
from ultralytics import YOLO

model_path, expected_task, output_path = sys.argv[1], sys.argv[2], sys.argv[3]
model = YOLO(model_path, task=expected_task)
names = model.names
if isinstance(names, dict):
    class_names = [str(names[index]) for index in sorted(names)]
else:
    class_names = [str(name) for name in names]
with open(output_path, "w", encoding="utf-8") as stream:
    json.dump({"task_type": str(model.task or ""), "class_names": class_names}, stream)
"""

_PT_INSPECTION_TIMEOUT_SECONDS = 120


def _class_names(value: object) -> list[str]:
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (SyntaxError, ValueError):
            return []
    if isinstance(value, dict):
        return [str(value[index]) for index in sorted(value)]
    if isinstance(value, (list, tuple)):
        return [str(name) for name in value]
    return []


def _inspect_onnx(path: Path, artifact_format: str) -> dict:
    import onnx

    model = onnx.load(str(path), load_external_data=False)
    metadata = {entry.key: entry.value for entry in model.metadata_props}
    task_type = metadata.get("task", "").strip().lower()
    if not task_type:
        output_shapes = [
            [dimension.dim_value for dimension in output.type.tensor_type.shape.dim]
            for output in model.graph.output
        ]
        has_mask_prototypes = any(
            len(shape) == 4 and shape[1] == 32 and shape[2] > 0 and shape[3] > 0
            for shape in output_shapes
        )
        task_type = "segment" if has_mask_prototypes else "detect"
    return {
        "task_type": task_type,
        "class_names": _class_names(metadata.get("names")),
        "format": artifact_format,
    }


def _inspect_pt(path: Path, artifact_format: str, expected_task: str) -> dict:
    with tempfile.TemporaryDirectory(prefix="trainforge-pt-inspect-") as workspace:
        output = Path(workspace) / "inspection.json"
        completed = subprocess.run(
            [
                sys.executable,
                "-I",
                "-c",
                _PT_INSPECTION_SCRIPT,
                str(path),
                expected_task,
                str(output),
            ],
            cwd=str(path.parent),
            capture_output=True,
            text=True,
            timeout=_PT_INSPECTION_TIMEOUT_SECONDS,
            check=False,
        )
        if completed.returncode != 0 or not output.is_file():
            lines = (completed.stderr or completed.stdout or "").strip().splitlines()
            raise ValueError(lines[-1] if lines else "pt inspection subprocess failed")
        payload = json.loads(output.read_text(encoding="utf-8"))
    return {
        "task_type": str(payload.get("task_type") or ""),
        "class_names": _class_names(payload.get("class_names")),
        "format": artifact_format,
    }


def inspect_imported_model(path: Path, artifact_format: str, expected_task: str) -> dict:
    if artifact_format.lower() == "onnx":
        return _inspect_onnx(path, artifact_format)
    return _inspect_pt(path, artifact_format, expected_task)
