from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np


@dataclass(frozen=True)
class TemplateDetection:
    name: str
    label: str
    level: int
    score: float
    box_xyxy: tuple[int, int, int, int]

    def to_dict(self) -> dict[str, Any]:
        x1, y1, x2, y2 = self.box_xyxy
        return {
            "name": self.name,
            "label": self.label,
            "level": self.level,
            "score": round(float(self.score), 4),
            "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        }


@dataclass(frozen=True)
class TemplateItem:
    name: str
    label: str
    level: int
    image: np.ndarray
    gray: np.ndarray


class TemplateMatcher:
    def __init__(
        self,
        template_dir: str | Path,
        config: dict[str, Any],
        threshold: float = 0.72,
        scales: tuple[float, ...] = (0.55, 0.7, 0.85, 1.0, 1.15, 1.3, 1.5),
        use_edges: bool = False,
    ) -> None:
        self.template_dir = Path(template_dir)
        self.threshold = threshold
        self.scales = scales
        self.use_edges = use_edges
        self.templates = self._load_templates(config)

    def _load_templates(self, config: dict[str, Any]) -> list[TemplateItem]:
        templates: list[TemplateItem] = []
        for item in config.get("templates", []):
            path = self.template_dir / item["file"]
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(f"Template image not found or unreadable: {path}")

            templates.append(
                TemplateItem(
                    name=item["name"],
                    label=item.get("label", item["name"]),
                    level=int(item["level"]),
                    image=image,
                    gray=self._preprocess(image),
                )
            )

        if not templates:
            raise ValueError(f"No templates configured. Check template_dir={self.template_dir}")
        return templates

    def match(self, frame: np.ndarray) -> list[TemplateDetection]:
        frame_gray = self._preprocess(frame)
        frame_h, frame_w = frame_gray.shape[:2]
        results: list[TemplateDetection] = []

        for template in self.templates:
            template_h, template_w = template.gray.shape[:2]
            best_score = -1.0
            best_box: tuple[int, int, int, int] | None = None

            for scale in self.scales:
                width = int(round(template_w * scale))
                height = int(round(template_h * scale))
                if width < 12 or height < 12 or width > frame_w or height > frame_h:
                    continue

                interpolation = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
                resized = cv2.resize(template.gray, (width, height), interpolation=interpolation)
                score_map = cv2.matchTemplate(frame_gray, resized, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(score_map)

                if max_val > best_score:
                    x1, y1 = max_loc
                    best_score = float(max_val)
                    best_box = (x1, y1, x1 + width, y1 + height)

            if best_box is not None and best_score >= self.threshold:
                results.append(
                    TemplateDetection(
                        name=template.name,
                        label=template.label,
                        level=template.level,
                        score=best_score,
                        box_xyxy=best_box,
                    )
                )

        results.sort(key=lambda item: item.score, reverse=True)
        return suppress_overlaps(results)

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        if self.use_edges:
            gray = cv2.Canny(gray, 80, 160)
        return gray


def load_template_config(path: str | Path) -> dict[str, Any]:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def infer_level_from_template_detections(
    detections: list[TemplateDetection],
    config: dict[str, Any],
) -> dict[str, Any]:
    priority = {int(item["level"]): int(item.get("priority", 0)) for item in config.get("levels", [])}
    labels = {int(item["level"]): item.get("label", f"{item['level']}级救援等级") for item in config.get("levels", [])}

    if not detections:
        return {"level": None, "label": "未识别到救援等级标识", "matched": []}

    sorted_items = sorted(detections, key=lambda item: (priority.get(item.level, 0), item.score), reverse=True)
    best = sorted_items[0]
    return {
        "level": best.level,
        "label": labels.get(best.level, f"{best.level}级救援等级"),
        "matched": [item.to_dict() for item in sorted_items],
    }


def draw_template_detections(
    frame: np.ndarray,
    detections: list[TemplateDetection],
    title: str | None = None,
) -> np.ndarray:
    output = frame.copy()
    for detection in detections:
        x1, y1, x2, y2 = detection.box_xyxy
        label = f"{detection.name} {detection.score:.2f}"
        cv2.rectangle(output, (x1, y1), (x2, y2), (30, 160, 255), 2)
        cv2.putText(output, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (30, 160, 255), 2)

    if title:
        cv2.putText(output, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 255), 2)
    return output


def suppress_overlaps(
    detections: list[TemplateDetection],
    iou_threshold: float = 0.35,
) -> list[TemplateDetection]:
    kept: list[TemplateDetection] = []
    for detection in detections:
        if all(box_iou(detection.box_xyxy, other.box_xyxy) < iou_threshold for other in kept):
            kept.append(detection)
    return kept


def box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    intersection = iw * ih
    if intersection == 0:
        return 0.0

    area_a = max(1, (ax2 - ax1) * (ay2 - ay1))
    area_b = max(1, (bx2 - bx1) * (by2 - by1))
    return intersection / float(area_a + area_b - intersection)
