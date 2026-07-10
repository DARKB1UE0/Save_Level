from pathlib import Path
import argparse
import json
import sys
import time

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rescue_vision.orb_matcher import OrbFeatureMatcher, load_template_config
from rescue_vision.template_matcher import draw_template_detections, infer_level_from_template_detections


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ORB feature matching for rescue-level recognition from a camera.")
    parser.add_argument("--template-dir", default=str(ROOT / "templates"), help="Directory containing template images.")
    parser.add_argument("--config", default=str(ROOT / "config" / "template_rescue_levels.json"), help="Template mapping JSON.")
    parser.add_argument("--camera", type=int, default=0, help="OpenCV camera index.")
    parser.add_argument("--width", type=int, default=640, help="Camera capture width. Lower values are faster.")
    parser.add_argument("--height", type=int, default=480, help="Camera capture height. Lower values are faster.")
    parser.add_argument("--min-good", type=int, default=18, help="Minimum ORB matches after ratio filtering.")
    parser.add_argument("--min-inliers", type=int, default=10, help="Minimum RANSAC inliers for a valid template match.")
    parser.add_argument("--ratio", type=float, default=0.75, help="Lowe ratio test threshold. Lower is stricter.")
    parser.add_argument("--features", type=int, default=1200, help="Maximum ORB features.")
    parser.add_argument("--min-score", type=float, default=0.10, help="Minimum final ORB score based on inlier count.")
    parser.add_argument("--min-box-area", type=float, default=0.02, help="Reject boxes smaller than this frame area ratio.")
    parser.add_argument("--max-box-area", type=float, default=0.85, help="Reject boxes larger than this frame area ratio.")
    parser.add_argument("--max-aspect-error", type=float, default=0.80, help="Reject boxes whose aspect ratio differs too much from the template.")
    parser.add_argument("--match-every", type=int, default=2, help="Run matching every N frames and reuse the last result.")
    parser.add_argument("--confirm-frames", type=int, default=2, help="Require the same class for N match updates before reporting it.")
    parser.add_argument("--hold-frames", type=int, default=6, help="Keep the last confirmed result for N display frames.")
    parser.add_argument("--frames", type=int, default=0, help="Stop after N frames; 0 means run until q.")
    parser.add_argument("--no-window", action="store_true", help="Disable preview window.")
    parser.add_argument("--debug", action="store_true", help="Print per-template ORB match statistics.")
    return parser.parse_args()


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
    matcher = OrbFeatureMatcher(
        args.template_dir,
        config,
        min_good_matches=args.min_good,
        min_inliers=args.min_inliers,
        ratio=args.ratio,
        nfeatures=args.features,
        min_score=args.min_score,
        min_box_area_ratio=args.min_box_area,
        max_box_area_ratio=args.max_box_area,
        max_aspect_error=args.max_aspect_error,
    )
    capture = open_camera(args.camera, args.width, args.height)

    frame_count = 0
    fps_frame_count = 0
    last_print = 0.0
    last_debug_print = 0.0
    last_fps_time = time.time()
    last_detections = []
    last_stats = []
    last_rescue_level = {"level": None, "label": "未识别到救援等级标识", "matched": []}
    candidate_name = None
    candidate_count = 0
    stable_detections = []
    stable_rescue_level = {"level": None, "label": "未识别到救援等级标识", "matched": []}
    hold_count = 0
    fps = 0.0
    match_every = max(1, args.match_every)

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                raise RuntimeError("Camera frame read failed")

            if frame_count % match_every == 0:
                last_detections, last_stats = matcher.match_with_stats(frame)
                last_rescue_level = infer_level_from_template_detections(last_detections, config)
                best_name = last_detections[0].name if last_detections else None

                if best_name and best_name == candidate_name:
                    candidate_count += 1
                else:
                    candidate_name = best_name
                    candidate_count = 1 if best_name else 0

                if best_name and candidate_count >= max(1, args.confirm_frames):
                    stable_detections = last_detections
                    stable_rescue_level = last_rescue_level
                    hold_count = max(0, args.hold_frames)
                elif hold_count > 0:
                    hold_count -= 1
                else:
                    stable_detections = []
                    stable_rescue_level = {"level": None, "label": "未识别到救援等级标识", "matched": []}

            annotated = draw_template_detections(frame, stable_detections, stable_rescue_level["label"])
            now = time.time()
            fps_frame_count += 1
            elapsed = now - last_fps_time
            if elapsed >= 1.0:
                fps = fps_frame_count / elapsed
                fps_frame_count = 0
                last_fps_time = now
            cv2.putText(annotated, f"ORB FPS {fps:.1f}", (12, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (30, 30, 255), 2)

            if now - last_print > 1.0 or args.frames == 1:
                print(json.dumps({"rescue_level": stable_rescue_level, "fps": round(fps, 2)}, ensure_ascii=False), flush=True)
                last_print = now

            if args.debug and (now - last_debug_print > 1.0 or args.frames == 1):
                debug_payload = [
                    {
                        "name": item.name,
                        "template_kp": item.template_keypoints,
                        "frame_kp": item.frame_keypoints,
                        "good": item.good_matches,
                        "inliers": item.inliers,
                        "accepted": item.accepted,
                    }
                    for item in last_stats
                ]
                print(json.dumps({"orb_debug": debug_payload}, ensure_ascii=False), flush=True)
                last_debug_print = now

            if not args.no_window:
                cv2.imshow("rescue_orb_vision", annotated)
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
