"""Convert labelled primary videos into normalized 30 x 24 YOLO-pose sequences."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from ultralytics import YOLO

from process_secondary import SEQUENCE_LENGTH, resample_frames


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_INPUT_DIR = ROOT_DIR / "data" / "primary"
DEFAULT_OUTPUT_DIR = ROOT_DIR / "data" / "processed" / "primary"
MODEL_PATH = ROOT_DIR / "models" / "yolo" / "yolov8n-pose.pt"
# ``standing`` is the idle/normal pose and deliberately sends no game input.
# The remaining labels are movement controls.
LABELS = ("standing", "jump", "squat", "left", "right")
YOLO_KEYPOINT_INDICES = np.array([5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
# Indices in the selected 12-joint vector. Core joints define the body shape.
CORE_JOINT_INDICES = np.array([0, 1, 6, 7, 8, 9, 10, 11])


def normalize_sequence(features: np.ndarray) -> np.ndarray:
    """Normalize a full sequence relative to its first standing/body pose.

    Using one reference for all frames retains body translation. That is
    essential for ``left`` and ``right`` gestures; centering every frame would
    erase the very side-to-side movement the model needs to recognize.
    """
    joints = features.reshape(-1, 12, 2)
    reference_center = (joints[0, 6] + joints[0, 7]) / 2.0
    reference_width = np.linalg.norm(joints[0, 0] - joints[0, 1])
    return ((joints - reference_center) / max(reference_width, 1e-6)).reshape(-1, 24).astype(np.float32)


def largest_person_keypoints(result, min_confidence: float = 0.20) -> np.ndarray | None:
    if result.boxes is None or result.keypoints is None or len(result.boxes) == 0:
        return None
    boxes = result.boxes.xyxy.cpu().numpy()
    best_index = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))
    pose = result.keypoints.xy.cpu().numpy()[best_index]
    confidences = result.keypoints.conf.cpu().numpy()[best_index]
    selected_pose = pose[YOLO_KEYPOINT_INDICES]
    selected_confidences = confidences[YOLO_KEYPOINT_INDICES]
    if (pose.shape[0] < 17
            or np.any(selected_confidences[CORE_JOINT_INDICES] < min_confidence)
            or np.any(selected_pose[CORE_JOINT_INDICES] <= 0)):
        return None
    return selected_pose


def fill_missing(frames: list[np.ndarray | None]) -> np.ndarray:
    """Interpolate missed detections so a short detector miss does not discard a video."""
    valid_indices = [index for index, frame in enumerate(frames) if frame is not None]
    if not valid_indices:
        raise ValueError("Tidak ada pose manusia terdeteksi pada video.")
    values = np.stack([frames[index] for index in valid_indices])
    positions = np.arange(len(frames), dtype=np.float32)
    valid_positions = np.asarray(valid_indices, dtype=np.float32)
    return np.stack(
        [np.interp(positions, valid_positions, values[:, feature]) for feature in range(values.shape[1])], axis=1
    ).astype(np.float32)


def process_video(path: Path, model: YOLO, device: str, mirror: bool) -> np.ndarray:
    video = cv2.VideoCapture(str(path))
    if not video.isOpened():
        raise ValueError("Video tidak dapat dibuka.")
    frames: list[np.ndarray | None] = []
    try:
        while True:
            ok, frame = video.read()
            if not ok:
                break
            if mirror:
                frame = cv2.flip(frame, 1)
            result = model.predict(frame, device=device, conf=0.5, verbose=False)[0]
            keypoints = largest_person_keypoints(result)
            frames.append(keypoints.reshape(-1).astype(np.float32) if keypoints is not None else None)
    finally:
        video.release()
    return normalize_sequence(resample_frames(fill_missing(frames), SEQUENCE_LENGTH))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Preprocess video primer menjadi data LSTM.")
    parser.add_argument("--input-dir", type=Path, default=DEFAULT_INPUT_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--device", default="cpu", help="cpu atau indeks GPU, misalnya 0.")
    mirror_group = parser.add_mutually_exclusive_group()
    mirror_group.add_argument("--mirror", action="store_true",
                              help="Mirror horizontal frame sebelum deteksi; pakai ini hanya jika dataset lama dibuat terbalik.")
    mirror_group.add_argument("--no-mirror", action="store_true",
                              help="Jangan mirror frame (default). Ini sesuai dengan data yang Anda rekam saat ini.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model YOLO tidak ditemukan: {MODEL_PATH}")
    model = YOLO(str(MODEL_PATH))
    samples: list[np.ndarray] = []
    labels: list[int] = []
    skipped: list[str] = []
    mirror = args.mirror
    for label_id, label_name in enumerate(LABELS):
        directory = args.input_dir / label_name
        for path in sorted([*directory.glob("*.mp4"), *directory.glob("*.avi"), *directory.glob("*.mov")]):
            try:
                samples.append(process_video(path, model, args.device, mirror=mirror))
                labels.append(label_id)
            except (ValueError, OSError) as error:
                skipped.append(f"{path.name}: {error}")

    counts = {name: labels.count(label) for label, name in enumerate(LABELS)}
    missing = [name for name, count in counts.items() if count < 2]
    if missing:
        raise RuntimeError(f"Setiap label minimal perlu 2 video. Masih kurang: {', '.join(missing)}")
    X = np.stack(samples).astype(np.float32)
    y = np.asarray(labels, dtype=np.int64)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=args.test_size, random_state=args.random_state, stratify=y
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, value in (("X_train", X_train), ("X_test", X_test), ("y_train", y_train), ("y_test", y_test)):
        np.save(args.output_dir / f"{name}.npy", value)
    metadata = {
        "dataset": "primary", "sequence_length": SEQUENCE_LENGTH, "feature_count": 24,
        "label_to_action_id": {str(index): name for index, name in enumerate(LABELS)},
        "samples_per_label": counts, "mirrored": args.mirror, "skipped_files": skipped,
    }
    (args.output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(f"Train: {X_train.shape}, Test: {X_test.shape}")
    print(f"Output: {args.output_dir}")


if __name__ == "__main__":
    main()
