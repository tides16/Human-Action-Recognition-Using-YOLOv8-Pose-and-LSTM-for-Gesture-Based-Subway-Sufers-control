"""Predict one already-preprocessed sequence with a trained LSTM model.

This intentionally accepts ``.npy`` data rather than webcam poses: the model
trained on UTD-MHAD's 3D skeleton projection is an evaluation model, not yet a
reliable controller for YOLO/webcam data.  Add the primary pipeline later to
train a controller with the same live-pose distribution.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "lstm" / "utd_mhad_lstm.keras"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prediksi satu sequence skeleton yang sudah diproses.")
    parser.add_argument("--input", required=True, type=Path, help="File .npy berukuran (30, 24) atau (1, 30, 24).")
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import tensorflow as tf
    except ImportError as error:
        raise SystemExit("TensorFlow belum terpasang. Jalankan: pip install -r requirements.txt") from error
    if not args.model_path.exists():
        raise FileNotFoundError(f"Model belum ditemukan: {args.model_path}")

    sequence = np.load(args.input).astype(np.float32)
    if sequence.shape == (30, 24):
        sequence = sequence[None, ...]
    if sequence.shape != (1, 30, 24):
        raise ValueError(f"Input harus (30, 24) atau (1, 30, 24), bukan {sequence.shape}")

    metadata_path = args.model_path.with_suffix(".metadata.json")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata model tidak ditemukan: {metadata_path}")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    probabilities = tf.keras.models.load_model(args.model_path).predict(sequence, verbose=0)[0]
    label = int(probabilities.argmax())
    action_id = metadata["label_to_action_id"][str(label)]
    print(f"Prediksi label: {label}")
    print(f"Action UTD-MHAD: {action_id}")
    print(f"Confidence: {probabilities[label]:.2%}")


if __name__ == "__main__":
    main()
