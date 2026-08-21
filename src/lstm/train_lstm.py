"""Train and evaluate an LSTM using processed gesture sequences."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import classification_report, confusion_matrix


ROOT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = ROOT_DIR / "data" / "processed" / "primary"
DEFAULT_MODEL_PATH = ROOT_DIR / "models" / "lstm" / "primary_lstm_v2.keras"
DEFAULT_RESULTS_DIR = ROOT_DIR / "results" / "primary_v2"

   
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Latih LSTM dari data gesture yang telah diproses.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model-path", type=Path, default=DEFAULT_MODEL_PATH)
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--validation-split", type=float, default=0.15)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        import tensorflow as tf
    except ImportError as error:
        raise SystemExit("TensorFlow belum terpasang. Jalankan: pip install -r requirements.txt") from error

    required = ["X_train.npy", "X_test.npy", "y_train.npy", "y_test.npy", "metadata.json"]
    missing = [name for name in required if not (args.data_dir / name).exists()]
    if missing:
        raise FileNotFoundError(f"Data processed belum lengkap: {', '.join(missing)}")

    X_train = np.load(args.data_dir / "X_train.npy")
    X_test = np.load(args.data_dir / "X_test.npy")
    y_train = np.load(args.data_dir / "y_train.npy")
    y_test = np.load(args.data_dir / "y_test.npy")
    metadata = json.loads((args.data_dir / "metadata.json").read_text(encoding="utf-8"))
    num_classes = len(metadata["label_to_action_id"])
    if X_train.ndim != 3 or X_train.shape[1:] != (30, 24):
        raise ValueError(f"Format X_train harus (sampel, 30, 24), bukan {X_train.shape}")

    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=X_train.shape[1:]),
        tf.keras.layers.LSTM(64, return_sequences=True),
        tf.keras.layers.Dropout(0.30),
        tf.keras.layers.LSTM(32),
        tf.keras.layers.Dropout(0.30),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(num_classes, activation="softmax"),
    ])
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    callbacks = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=8, restore_best_weights=True)]
    history = model.fit(
        X_train, y_train, validation_split=args.validation_split, epochs=args.epochs,
        batch_size=args.batch_size, callbacks=callbacks, verbose=2,
    )
    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    probabilities = model.predict(X_test, verbose=0)
    predictions = probabilities.argmax(axis=1)

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    model.save(args.model_path)
    (args.model_path.with_suffix(".metadata.json")).write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    report = classification_report(y_test, predictions, zero_division=0, output_dict=True)
    results = {
        "test_loss": float(loss), "test_accuracy": float(accuracy), "history": history.history,
        "classification_report": report, "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
    }
    (args.results_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Test accuracy: {accuracy:.4f}")
    print(f"Model: {args.model_path}")
    print(f"Metrics: {args.results_dir / 'metrics.json'}")


if __name__ == "__main__":
    main()
