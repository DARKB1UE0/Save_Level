from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from .template_matcher import TemplateDetection, load_template_config, suppress_overlaps


@dataclass(frozen=True)
class OrbTemplateItem:
    name: str
    label: str
    level: int
    image: np.ndarray
    gray: np.ndarray
    keypoints: tuple[cv2.KeyPoint, ...]
    descriptors: np.ndarray | None
    aspect_ratio: float


@dataclass(frozen=True)
class OrbMatchStats:
    name: str
    template_keypoints: int
    frame_keypoints: int
    good_matches: int
    inliers: int
    accepted: bool


class OrbFeatureMatcher:
    def __init__(
        self,
        template_dir: str | Path,
        config: dict[str, Any],
        min_good_matches: int = 18,
        min_inliers: int = 10,
        ratio: float = 0.75,
        nfeatures: int = 1200,
        min_score: float = 0.10,
        min_box_area_ratio: float = 0.02,
        max_box_area_ratio: float = 0.85,
        max_aspect_error: float = 0.80,
    ) -> None:
        self.template_dir = Path(template_dir)
        self.min_good_matches = min_good_matches
        self.min_inliers = min_inliers
        self.ratio = ratio
        self.min_score = min_score
        self.min_box_area_ratio = min_box_area_ratio
        self.max_box_area_ratio = max_box_area_ratio
        self.max_aspect_error = max_aspect_error
        self.orb = cv2.ORB_create(nfeatures=nfeatures, fastThreshold=8)
        self.matcher = cv2.BFMatcher(cv2.NORM_HAMMING)
        self.templates = self._load_templates(config)

    def _load_templates(self, config: dict[str, Any]) -> list[OrbTemplateItem]:
        templates: list[OrbTemplateItem] = []
        for item in config.get("templates", []):
            path = self.template_dir / item["file"]
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(f"Template image not found or unreadable: {path}")

            gray = preprocess_for_orb(image)
            keypoints, descriptors = self.orb.detectAndCompute(gray, None)
            templates.append(
                OrbTemplateItem(
                    name=item["name"],
                    label=item.get("label", item["name"]),
                    level=int(item["level"]),
                    image=image,
                    gray=gray,
                    keypoints=tuple(keypoints),
                    descriptors=descriptors,
                    aspect_ratio=image.shape[1] / max(1.0, float(image.shape[0])),
                )
            )

        valid_templates = [item for item in templates if item.descriptors is not None and len(item.keypoints) >= 4]
        if not valid_templates:
            raise ValueError("No usable ORB templates. Use clearer templates with visible corners/textures.")
        return valid_templates

    def match(self, frame: np.ndarray) -> list[TemplateDetection]:
        detections, _ = self.match_with_stats(frame)
        return detections

    def match_with_stats(self, frame: np.ndarray) -> tuple[list[TemplateDetection], list[OrbMatchStats]]:
        frame_gray = preprocess_for_orb(frame)
        frame_keypoints, frame_descriptors = self.orb.detectAndCompute(frame_gray, None)
        if frame_descriptors is None or len(frame_keypoints) < 4:
            return [], [
                OrbMatchStats(
                    name=item.name,
                    template_keypoints=len(item.keypoints),
                    frame_keypoints=len(frame_keypoints),
                    good_matches=0,
                    inliers=0,
                    accepted=False,
                )
                for item in self.templates
            ]

        frame_h, frame_w = frame_gray.shape[:2]
        detections: list[TemplateDetection] = []
        stats: list[OrbMatchStats] = []

        for template in self.templates:
            if template.descriptors is None:
                stats.append(
                    OrbMatchStats(template.name, len(template.keypoints), len(frame_keypoints), 0, 0, False)
                )
                continue

            pairs = self.matcher.knnMatch(template.descriptors, frame_descriptors, k=2)
            good = []
            for pair in pairs:
                if len(pair) != 2:
                    continue
                first, second = pair
                if first.distance < self.ratio * second.distance:
                    good.append(first)

            if len(good) < self.min_good_matches:
                stats.append(
                    OrbMatchStats(template.name, len(template.keypoints), len(frame_keypoints), len(good), 0, False)
                )
                continue

            src_points = np.float32([template.keypoints[item.queryIdx].pt for item in good]).reshape(-1, 1, 2)
            dst_points = np.float32([frame_keypoints[item.trainIdx].pt for item in good]).reshape(-1, 1, 2)
            box, inliers = estimate_template_box(template.gray.shape[:2], src_points, dst_points, frame_w, frame_h)
            if box is None or inliers < self.min_inliers:
                stats.append(
                    OrbMatchStats(
                        template.name,
                        len(template.keypoints),
                        len(frame_keypoints),
                        len(good),
                        inliers,
                        False,
                    )
                )
                continue

            score = float(inliers) / max(1.0, float(min(len(template.keypoints), 100)))
            area_ratio = box_area_ratio(box, frame_w, frame_h)
            aspect_error = box_aspect_error(box, template.aspect_ratio)
            if (
                score < self.min_score
                or area_ratio < self.min_box_area_ratio
                or area_ratio > self.max_box_area_ratio
                or aspect_error > self.max_aspect_error
            ):
                stats.append(
                    OrbMatchStats(
                        template.name,
                        len(template.keypoints),
                        len(frame_keypoints),
                        len(good),
                        inliers,
                        False,
                    )
                )
                continue

            stats.append(
                OrbMatchStats(template.name, len(template.keypoints), len(frame_keypoints), len(good), inliers, True)
            )
            detections.append(
                TemplateDetection(
                    name=template.name,
                    label=template.label,
                    level=template.level,
                    score=score,
                    box_xyxy=box,
                )
            )

        detections.sort(key=lambda item: item.score, reverse=True)
        return suppress_overlaps(detections), stats


def preprocess_for_orb(image: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)
    return cv2.GaussianBlur(gray, (3, 3), 0)


def estimate_template_box(
    template_shape: tuple[int, int],
    src_points: np.ndarray,
    dst_points: np.ndarray,
    frame_w: int,
    frame_h: int,
) -> tuple[tuple[int, int, int, int] | None, int]:
    homography, mask = cv2.findHomography(src_points, dst_points, cv2.RANSAC, 5.0)
    if homography is None or mask is None:
        return fallback_box(dst_points, frame_w, frame_h), 0

    template_h, template_w = template_shape
    corners = np.float32(
        [[0, 0], [template_w - 1, 0], [template_w - 1, template_h - 1], [0, template_h - 1]]
    ).reshape(-1, 1, 2)
    projected = cv2.perspectiveTransform(corners, homography)
    box = points_to_box(projected.reshape(-1, 2), frame_w, frame_h)
    inliers = int(mask.ravel().sum())
    return box, inliers


def fallback_box(points: np.ndarray, frame_w: int, frame_h: int) -> tuple[int, int, int, int] | None:
    return points_to_box(points.reshape(-1, 2), frame_w, frame_h)


def points_to_box(points: np.ndarray, frame_w: int, frame_h: int) -> tuple[int, int, int, int] | None:
    if points.size == 0:
        return None

    x1 = int(np.floor(np.min(points[:, 0])))
    y1 = int(np.floor(np.min(points[:, 1])))
    x2 = int(np.ceil(np.max(points[:, 0])))
    y2 = int(np.ceil(np.max(points[:, 1])))

    x1 = max(0, min(frame_w - 1, x1))
    y1 = max(0, min(frame_h - 1, y1))
    x2 = max(0, min(frame_w - 1, x2))
    y2 = max(0, min(frame_h - 1, y2))
    if x2 <= x1 or y2 <= y1:
        return None
    return (x1, y1, x2, y2)


def box_area_ratio(box: tuple[int, int, int, int], frame_w: int, frame_h: int) -> float:
    x1, y1, x2, y2 = box
    area = max(0, x2 - x1) * max(0, y2 - y1)
    return float(area) / float(max(1, frame_w * frame_h))


def box_aspect_error(box: tuple[int, int, int, int], template_aspect: float) -> float:
    x1, y1, x2, y2 = box
    box_w = max(1.0, float(x2 - x1))
    box_h = max(1.0, float(y2 - y1))
    box_aspect = box_w / box_h
    return abs((box_aspect / max(0.001, template_aspect)) - 1.0)


__all__ = [
    "OrbFeatureMatcher",
    "OrbMatchStats",
    "OrbTemplateItem",
    "load_template_config",
]
