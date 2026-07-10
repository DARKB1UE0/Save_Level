from pathlib import Path
import sys

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main() -> int:
    capture = cv2.VideoCapture(0, cv2.CAP_DSHOW)
    if not capture.isOpened():
        capture = cv2.VideoCapture(0)
    if not capture.isOpened():
        print("camera_open=False")
        return 1

    ok, frame = capture.read()
    capture.release()
    if not ok:
        print("camera_read=False")
        return 2
    print(f"camera_open=True shape={frame.shape}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
