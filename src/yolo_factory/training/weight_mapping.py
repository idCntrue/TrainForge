from __future__ import annotations


def check_weight_mapping(weight_classes: list[str] | None, target_classes: list[str]) -> dict:
    """Compare actual output class order; unknown metadata is never assumed safe."""
    if weight_classes is None:
        return {
            "status": "unknown", "requires_confirmation": True,
            "weight_classes": None, "target_classes": target_classes,
            "matched": [], "new_classes": target_classes, "unused_classes": [],
        }
    if weight_classes == target_classes:
        return {
            "status": "compatible", "requires_confirmation": False,
            "weight_classes": weight_classes, "target_classes": target_classes,
            "matched": target_classes, "new_classes": [], "unused_classes": [],
        }
    source = {name.strip().casefold() for name in weight_classes}
    target = {name.strip().casefold() for name in target_classes}
    return {
        "status": "mismatch", "requires_confirmation": True,
        "weight_classes": weight_classes, "target_classes": target_classes,
        "matched": [name for name in target_classes if name.strip().casefold() in source],
        "new_classes": [name for name in target_classes if name.strip().casefold() not in source],
        "unused_classes": [name for name in weight_classes if name.strip().casefold() not in target],
    }
