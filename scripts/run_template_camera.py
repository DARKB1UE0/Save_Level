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
    parser.add_argument("--width", type=int, default=640, help="Camera capture width. Lower values are faster.")
    parser.add_argument("--height", type=int, default=480, help="Camera capture height. Lower values are faster.")
    parser.add_argument("--threshold", type=float, default=0.72, help="Template match threshold, usually 0.65-0.85.")
    parser.add_argument("--scales", default="0.7,0.85,1.0,1.15,1.3", help="Comma-separated template scales.")
    parser.add_argument("--match-every", type=int, default=2, help="Run matching every N frames and reuse the last result.")
    parser.add_argument("--frames", type=int, default=0, help="Stop after N frames; 0 means run until q.")
    parser.add_argument("--no-window", action="store_true", help="Disable preview window.")
    parser.add_argument("--edges", action="store_true", help="Use Canny edge images for matching when lighting changes strongly.")
    return parser.parse_args()


def parse_scales(value: str) -> tuple[float, ...]:
    scales = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    if not scales:
        raise ValueError("--scales must contain at least one number")
    return scales


def open_camera(camera_index: int, width: int, height: int) -> cv2.VideoCapture:
    capture = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
    if not capture.isOpened():
        capture = cv2.VideoCapture(camera_index)
    if not capture.isOpened():
        raise RuntimeError(f"Cannot open camera index {camera_index}")
    capture.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    capture.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    capture.set(cv2.CAP_PROP_FPS, 30)
    return capture


def main() -> int:
    args = parse_args()
    config = load_template_config(args.config)
    matcher = TemplateMatcher(
        args.template_dir,
        config,
        threshold=args.threshold,
        scales=parse_scales(args.scales),
        use_edges=args.edges,
    )
    capture = open_camera(args.camera, args.width, args.height)

    frame_count = 0
    fps_frame_count = 0
    last_print = 0.0
    last_fps_time = time.time()
    last_detections = []
    last_rescue_level = {"level": None, "label": "未识别到救援等级标识", "matched": []}
    fps = 0.0
    match_every = max(1, args.match_every)
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("Camera frame read failed")

            if frame_count % match_every == 0:
                last_detections = matcher.match(frame)
                last_rescue_level = infer_level_from_template_detections(last_detections, config)

            annotated = draw_template_detections(frame, last_detections, last_rescue_level["label"])
            now = time.time()
            fps_frame_count += 1
            elapsed = now - last_fps_time
            if elapsed >= 1.0:
                fps = fps_frame_count / elapsed
                fps_frame_count = 0
                last_fps_time = now
            cv2.putText(annotated, f"FPS {fps:.1f}", (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 255), 2)

            if now - last_print > 1.0 or args.frames == 1:
                print(json.dumps({"rescue_level": last_rescue_level, "fps": round(fps, 2)}, ensure_ascii=False), flush=True)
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
