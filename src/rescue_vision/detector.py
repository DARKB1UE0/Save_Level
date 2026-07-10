from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import cv2
import numpy as np


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float
    box_xyxy: tuple[int, int, int, int]

    def to_dict(self) -> dict:
        x1, y1, x2, y2 = self.box_xyxy
        return {
            "class_id": self.class_id,
            "class_name": self.class_name,
            "confidence": round(float(self.confidence), 4),
            "box": {"x1": x1, "y1": y1, "x2": x2, "y2": y2},
        }


def letterbox(image: np.ndarray, size: tuple[int, int]) -> tuple[np.ndarray, float, tuple[float, float]]:
    target_w, target_h = size
    height, width = image.shape[:2]
    ratio = min(target_w / width, target_h / height)
    resized_w, resized_h = int(round(width * ratio)), int(round(height * ratio))
    pad_w = (target_w - resized_w) / 2
    pad_h = (target_h - resized_h) / 2

    resized = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    padded = cv2.copyMakeBorder(
        resized,
        top,
        bottom,
        left,
        right,
        cv2.BORDER_CONSTANT,
        value=(114, 114, 114),
    )
    return padded, ratio, (pad_w, pad_h)


class YoloOnnxDetector:
    def __init__(
        self,
        model_path: str | Path,
        class_names: Iterable[str],
        input_size: int = 640,
        conf_threshold: float = 0.35,
        nms_threshold: float = 0.45,
    ) -> None:
        self.model_path = Path(model_path)
        self.class_names = list(class_names)
        self.input_size = (input_size, input_size)
        self.conf_threshold = conf_threshold
        self.nms_threshold = nms_threshold

        if not self.model_path.exists():
            raise FileNotFoundError(f"Model not found: {self.model_path}")

        self.net = cv2.dnn.readNetFromONNX(str(self.model_path))
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def detect(self, frame: np.ndarray) -> list[Detection]:
        padded, ratio, pad = letterbox(frame, self.input_size)
        blob = cv2.dnn.blobFromImage(
            padded,
            scalefactor=1.0 / 255.0,
            size=self.input_size,
            mean=(0, 0, 0),
            swapRB=True,
            crop=False,
        )

        self.net.setInput(blob)
        output = self.net.forward()
        predictions = self._normalise_output(output)
        return self._postprocess(predictions, frame.shape[:2], ratio, pad)

    def _normalise_output(self, output: np.ndarray) -> np.ndarray:
        predictions = np.asarray(output)
        predictions = np.squeeze(predictions)
        if predictions.ndim != 2:
            raise ValueError(f"Unsupported YOLO output shape: {output.shape}")

        # YOLOv8 ONNX is often [classes + 4, boxes]; YOLOv5 is usually [boxes, classes + 5].
        if predictions.shape[0] < predictions.shape[1] and predictions.shape[0] <= len(self.class_names) + 5:
            predictions = predictions.T
        return predictions

    def _postprocess(
        self,
        predictions: np.ndarray,
        frame_shape: tuple[int, int],
        ratio: float,
        pad: tuple[float, float],
    ) -> list[Detection]:
        frame_h, frame_w = frame_shape
        boxes_xywh: list[list[int]] = []
        boxes_xyxy: list[tuple[int, int, int, int]] = []
        scores: list[float] = []
        class_ids: list[int] = []

        attrs = predictions.shape[1]
        has_objectness = attrs >= len(self.class_names) + 5
        class_start = 5 if has_objectness else 4

        for row in predictions:
            class_scores = row[class_start:]
            if class_scores.size == 0:
                continue

            class_id = int(np.argmax(class_scores))
            class_score = float(class_scores[class_id])
            confidence = class_score * float(row[4]) if has_objectness else class_score
            if confidence < self.conf_threshold:
                continue

            cx, cy, w, h = [float(v) for v in row[:4]]
            if max(abs(cx), abs(cy), abs(w), abs(h)) <= 2.0:
                cx *= self.input_size[0]
                w *= self.input_size[0]
                cy *= self.input_size[1]
                h *= self.input_size[1]

            pad_w, pad_h = pad
            x1 = int(round((cx - w / 2 - pad_w) / ratio))
            y1 = int(round((cy - h / 2 - pad_h) / ratio))
            x2 = int(round((cx + w / 2 - pad_w) / ratio))
            y2 = int(round((cy + h / 2 - pad_h) / ratio))

            x1 = max(0, min(frame_w - 1, x1))
            y1 = max(0, min(frame_h - 1, y1))
            x2 = max(0, min(frame_w - 1, x2))
            y2 = max(0, min(frame_h - 1, y2))
            if x2 <= x1 or y2 <= y1:
                continue

            boxes_xyxy.append((x1, y1, x2, y2))
            boxes_xywh.append([x1, y1, x2 - x1, y2 - y1])
            scores.append(confidence)
            class_ids.append(class_id)

        keep = cv2.dnn.NMSBoxes(boxes_xywh, scores, self.conf_threshold, self.nms_threshold)
        if len(keep) == 0:
            return []

        detections: list[Detection] = []
        for index in np.array(keep).reshape(-1):
            class_id = class_ids[int(index)]
            class_name = self.class_names[class_id] if class_id < len(self.class_names) else f"class_{class_id}"
            detections.append(
                Detection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=float(scores[int(index)]),
                    box_xyxy=boxes_xyxy[int(index)],
                )
            )
        detections.sort(key=lambda item: item.confidence, reverse=True)
        return detections


def draw_detections(frame: np.ndarray, detections: list[Detection], title: str | None = None) -> np.ndarray:
    output = frame.copy()
    for detection in detections:
        x1, y1, x2, y2 = detection.box_xyxy
        label = f"{detection.class_name} {detection.confidence:.2f}"
        cv2.rectangle(output, (x1, y1), (x2, y2), (0, 180, 90), 2)
        cv2.putText(output, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 180, 90), 2)

    if title:
        cv2.putText(output, title, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 255), 2)
    return output
