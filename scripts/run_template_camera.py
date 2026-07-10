from pathlib import Path
import argparse
import json
import sys
import time

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rescue_vision.template_matcher import (
    TemplateMatcher,
    draw_template_detections,
    infer_level_from_template_detections,
    load_template_config,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run no-training rescue-level template recognition from a camera.")
    parser.add_argument("--template-dir", default=str(ROOT / "templates"), help="Directory containing template images.")
    parser.add_argument("--config", default=str(ROOT / "config" / "template_rescue_levels.json"), help="Template mapping JSON.")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index.")
    parser.add_argument("--threshold", type=float, default=0.72, help="Template match threshold, usually 0.65-0.85.")
    parser.add_argument("--frames", type=int, default=0, help="Stop after N frames; 0 means run until q.")
    parser.add_argument("--no-window", action="store_true", help="Disable preview window.")
    parser.add_argument("--edges", action="store_true", help="Use Canny edge images for matching when lighting changes strongly.")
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


def main() -> int:
    args = parse_args()
    config = load_template_config(args.config)
    matcher = TemplateMatcher(args.template_dir, config, threshold=args.threshold, use_edges=args.edges)
    capture = open_camera(args.camera)

    frame_count = 0
    last_print = 0.0
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("Camera frame read failed")

            detections = matcher.match(frame)
            rescue_level = infer_level_from_template_detections(detections, config)
            annotated = draw_template_detections(frame, detections, rescue_level["label"])

            now = time.time()
            if now - last_print > 1.0 or args.frames == 1:
                print(json.dumps({"rescue_level": rescue_level}, ensure_ascii=False), flush=True)
                last_print = now

            if not args.no_window:
                cv2.imshow("rescue_template_vision", annotated)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

            frame_count += 1
            if args.frames and frame_count >= args.frames:
                break
    finally:
        capture.release()
        cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
