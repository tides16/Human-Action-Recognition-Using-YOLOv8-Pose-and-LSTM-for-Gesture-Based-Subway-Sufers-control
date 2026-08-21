"""Record labelled primary-action videos from a webcam.

Run this script once for each action. Press SPACE to start/stop recording and
Q to quit. Videos are saved under ``data/primary/<label>/``.
"""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import cv2


ROOT_DIR = Path(__file__).resolve().parents[2]
PRIMARY_DIR = ROOT_DIR / "data" / "primary"
VALID_LABELS = ("standing", "jump", "squat", "left", "right")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Rekam video dataset primer dari webcam.")
    parser.add_argument("--label", required=True, choices=VALID_LABELS)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    mirror_group = parser.add_mutually_exclusive_group()
    mirror_group.add_argument("--mirror", action="store_true",
                              help="Mirror horizontal frame saat merekam agar konvensi lama tetap dipertahankan.")
    mirror_group.add_argument("--no-mirror", action="store_true",
                              help="Jangan mirror frame (default). Ini sesuai dengan orientasi data yang saat ini Anda gunakan.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = PRIMARY_DIR / args.label
    output_dir.mkdir(parents=True, exist_ok=True)
    camera = cv2.VideoCapture(args.camera)
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    camera.set(cv2.CAP_PROP_FPS, args.fps)
    if not camera.isOpened():
        raise RuntimeError("Webcam tidak dapat dibuka.")

    writer: cv2.VideoWriter | None = None
    recording = False
    print("SPACE: mulai/berhenti rekam | Q: keluar")
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                break
            if args.mirror:
                frame = cv2.flip(frame, 1)
            status = "RECORDING" if recording else "PREVIEW"
            color = (0, 0, 255) if recording else (0, 255, 0)
            cv2.putText(frame, f"{args.label.upper()} - {status}", (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)
            cv2.putText(frame, "SPACE: start/stop | Q: quit", (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            if writer is not None:
                writer.write(frame)
            cv2.imshow("Collect Primary Data", frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord(" "):
                if recording:
                    writer.release()
                    writer = None
                    recording = False
                    print("Rekaman disimpan.")
                else:
                    filename = f"{args.label}_{datetime.now():%Y%m%d_%H%M%S}.mp4"
                    path = output_dir / filename
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(path), fourcc, args.fps, (frame.shape[1], frame.shape[0]))
                    recording = True
                    print(f"Merekam: {path}")
            elif key == ord("q"):
                break
    finally:
        if writer is not None:
            writer.release()
        camera.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
