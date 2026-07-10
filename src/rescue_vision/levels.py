from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def load_rescue_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_class_names(path: str | Path) -> list[str]:
    path = Path(path)
    if path.suffix.lower() == ".json":
        data = load_rescue_config(path)
        return [item["name"] for item in data["model_classes"]]

    with path.open("r", encoding="utf-8") as handle:
        return [line.strip() for line in handle if line.strip() and not line.startswith("#")]


def infer_rescue_level(detections: list[Any], config: dict[str, Any]) -> dict[str, Any]:
    class_meta = {item["name"]: item for item in config.get("model_classes", [])}
    level_meta = {str(item["level"]): item for item in config.get("levels", [])}
    matched = []

    for detection in detections:
        meta = class_meta.get(detection.class_name)
        if not meta:
            continue
        level = str(meta["level"])
        matched.append(
            {
                "class_name": detection.class_name,
                "label": meta.get("label", detection.class_name),
                "level": meta["level"],
                "confidence": round(float(detection.confidence), 4),
                "priority": level_meta.get(level, {}).get("priority", 0),
            }
        )

    if not matched:
        return {"level": None, "label": "未识别到救援等级标识", "matched": []}

    matched.sort(key=lambda item: (item["priority"], item["confidence"]), reverse=True)
    best = matched[0]
    level = str(best["level"])
    return {
        "level": best["level"],
        "label": level_meta.get(level, {}).get("label", f"{best['level']}级救援等级"),
        "matched": matched,
    }
