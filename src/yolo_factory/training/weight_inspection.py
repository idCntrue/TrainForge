"""Read checkpoint class metadata in a short-lived, restricted subprocess.

The worker uses PyTorch's restricted weights-only unpickler and a narrow
allowlist of installed neural-network module classes. Unknown globals fail closed.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path

_INSPECTION_SLOT = threading.BoundedSemaphore(1)
_MAX_CHECKPOINT_BYTES = 256 * 1024 * 1024

_WORKER = r'''
import json, sys
try:
    import torch, importlib
    allowed = []
    simple = {"builtins.set": set, "builtins.slice": slice}
    if hasattr(torch.serialization, "get_unsafe_globals_in_checkpoint"):
        for name in torch.serialization.get_unsafe_globals_in_checkpoint(sys.argv[1]):
            if name in simple:
                allowed.append(simple[name])
                continue
            module_name, _, attr = name.rpartition(".")
            if not (module_name.startswith("torch.nn.") or module_name.startswith("ultralytics.nn.")):
                continue
            value = getattr(importlib.import_module(module_name), attr, None)
            if isinstance(value, type) and issubclass(value, torch.nn.Module):
                allowed.append(value)
    with torch.serialization.safe_globals(allowed):
        data = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
    def names(value):
        if isinstance(value, dict):
            if value and all(isinstance(k, (int, str)) and str(k).isdigit() for k in value):
                keys = sorted(value, key=lambda k: int(k))
                if [int(k) for k in keys] == list(range(len(keys))) and all(isinstance(value[k], str) and value[k].strip() for k in keys):
                    return [value[k] for k in keys]
            return None
        if isinstance(value, (list, tuple)) and value and all(isinstance(x, str) and x.strip() for x in value):
            return list(value)
        return None
    found = None
    if isinstance(data, dict):
        model = data.get("model")
        for value in (getattr(model, "names", None), model.get("names") if isinstance(model, dict) else None,
                      data.get("names"), (data.get("train_args") or {}).get("names") if isinstance(data.get("train_args"), dict) else None):
            found = names(value)
            if found is not None:
                break
    if found is not None:
        print(json.dumps(found, ensure_ascii=True))
except BaseException:
    pass
'''


def inspect_weight_classes(path: Path, *, timeout: float = 20.0) -> list[str] | None:
    try:
        if not path.is_file() or path.stat().st_size > _MAX_CHECKPOINT_BYTES:
            return None
        if not _INSPECTION_SLOT.acquire(timeout=0.1):
            return None
        try:
            result = subprocess.run(
                [sys.executable, '-I', '-c', _WORKER, str(path)],
                stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                timeout=timeout, check=False,
                creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0) if os.name == 'nt' else 0,
            )
        finally:
            _INSPECTION_SLOT.release()
        if result.returncode != 0 or len(result.stdout) > 1024 * 1024:
            return None
        values = json.loads(result.stdout.decode('utf-8'))
        if not isinstance(values, list) or not values or not all(isinstance(value, str) and value.strip() for value in values):
            return None
        return values
    except Exception:
        return None
