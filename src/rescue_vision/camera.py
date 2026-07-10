from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import cv2

from .detector import YoloOnnxDetector, draw_detections
from .levels import infer_rescue_level, load_class_names, load_rescue_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run rescue level YOLO ONNX detection from a camera.")
    parser.add_argument("--model", default="models/yolov5s.onnx", help="Path to YOLO ONNX model.")
    parser.add_argument("--classes", default="config/coco80.names", help="Class names .names or rescue JSON config.")
    parser.add_argument("--rescue-config", default="config/rescue_levels.json", help="Rescue level mapping JSON.")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index.")
    parser.add_argument("--img-size", type=int, default=640, help="YOLO input size.")
    parser.add_argument("--conf", type=float, default=0.35, help="Confidence threshold.")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold.")
    parser.add_argument("--frames", type=int, default=0, help="Stop after N frames; 0 means run until q.")
    parser.add_argument("--no-window", action="store_true", help="Disable preview window.")
    return parser.parse_args()


def open_camera(camera_index: int) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not capture.isOpened():
        capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open camera index {camera_index}")
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return capture


def run(args: argparse.Namespace) -> int:
    class_names = load_class_names(args.classes)
    rescue_config = load_rescue_config(args.rescue_config) if Path(args.rescue_config).exists() else {"model_classes": []}
    detector = YoloOnnxDetector(args.model, class_names, args.img_size, args.conf, args.iou)
    capture = open_camera(args.camera)

    frame_count = 0
    last_print = 0.0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("Camera frame read failed")

            detections = detector.detect(frame)
            rescue_level = infer_rescue_level(detections, rescue_config)
            title = rescue_level["label"] if rescue_level["level"] else "YOLO test model"
            annotated = draw_detections(frame, detections, title=title)

            now = time.time()
            if now - last_print > 1.0:
                payload = {
                    "rescue_level": rescue_level,
                    "detections": [item.to_dict() for item in detections[:10]],
                }
                print(json.dumps(payload, ensure_ascii=False), flush=True)
                last_print = now

            if not args.no_window:
                cv2.imshow("rescue_vision", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_count += 1
            if args.frames and frame_count >= args.frames:
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()
    return 0


def main() -> int:
    return run(parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
