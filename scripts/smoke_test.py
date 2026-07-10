from pathlib import Path
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rescue_vision import YoloOnnxDetector, load_class_names


def main() -> int:
    model = ROOT / "models" / "yolov5s.onnx"
    classes = load_class_names(ROOT / "config" / "coco80.names")
    detector = YoloOnnxDetector(model, classes, conf_threshold=0.25)
    image = np.full((480, 640, 3), 220, dtype=np.uint8)
    cv2.putText(image, "rescue vision smoke test", (40, 240), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    detections = detector.detect(image)
    print(f"opencv={cv2.__version__}")
    print(f"model={model}")
    print(f"detections={len(detections)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
