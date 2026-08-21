"""Control a keyboard-based game with the primary gesture-classification model.

Open and focus the game first. The script uses a 30-frame webcam buffer, so
allow a short warm-up after the webcam window opens before making a gesture.
Press Q in the webcam window to stop the controller.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT_DIR / "models" / "lstm" / "primary_lstm_v2.keras"
YOLO_MODEL_PATH = ROOT_DIR / "models" / "yolo" / "yolov8n-pose.pt"
YOLO_KEYPOINT_INDICES = np.array([5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16])
GESTURE_TO_KEY = {
    "standing": None,
    "jump": "up",
    "squat": "down",
    "left": "left",
    "right": "right",
}

# Standard 17-point COCO topology from YOLOv8-Pose. It is only used for
# drawing; the classifier continues using the selected 12 body keypoints.
POSE_EDGES = (
    (0, 1), (0, 2), (1, 3), (2, 4),
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10),
    (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Kontrol game memakai gesture webcam.")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--model-path", type=Path, default=MODEL_PATH)
    parser.add_argument("--confidence", type=float, default=0.70)
    parser.add_argument("--cooldown", type=float, default=0.20, help="Jeda minimum antar tombol, dalam detik.")
    parser.add_argument("--device", default="cpu", help="cpu atau indeks GPU, misalnya 0.")
    parser.add_argument("--width", type=int, default=640,
                        help="Resolusi kamera untuk preview. Gunakan 320 saat ingin mode game paling ringan.")
    parser.add_argument("--height", type=int, default=480,
                        help="Resolusi kamera untuk preview. Gunakan 240 saat ingin mode game paling ringan.")
    parser.add_argument("--imgsz", type=int, default=160, help="Ukuran input YOLO; lebih kecil lebih cepat.")
    parser.add_argument("--frame-skip", type=int, default=1, help="Deteksi pose setiap N frame.")
    parser.add_argument("--prediction-interval", type=int, default=1, help="Prediksi LSTM setiap N pose baru.")
    parser.add_argument("--zone-ratio", type=float, default=0.18,
                        help="Jarak zona jump/squat dari posisi berdiri, relatif terhadap tinggi tubuh.")
    parser.add_argument("--horizontal-zone-ratio", type=float, default=0.16,
                        help="Jarak zona left/right dari posisi berdiri, relatif terhadap tinggi tubuh.")
    parser.add_argument("--body-width-ratio", type=float, default=0.60,
                        help="Lebar batas kiri/kanan, relatif terhadap lebar bahu saat kalibrasi.")
    parser.add_argument("--zone-control", action=argparse.BooleanOptionalAction, default=False,
                        help="Legacy fallback: pakai BODY CENTER untuk jump/squat/left/right jika diaktifkan.")
    parser.add_argument("--position-control", action=argparse.BooleanOptionalAction, default=False,
                        help="Pakai BODY CENTER terkalibrasi untuk tombol left/right. Tekan C dulu saat berdiri.")
    parser.add_argument("--zone-hold", type=int, default=1,
                        help="Jumlah pose berturut-turut yang harus berada di zona sebelum tombol dikirim.")
    parser.add_argument("--position-hold", type=int, default=2,
                        help="Jumlah pose berturut-turut di kiri/kanan sebelum tombol left/right dikirim.")
    parser.add_argument("--key-hold", type=float, default=0.08,
                        help="Lama tombol ditekan dalam detik; game web sering tidak membaca tap terlalu cepat.")
    parser.add_argument("--focus-window", default="Google Chrome",
                        help="Bagian judul jendela game yang difokuskan sebelum tombol dikirim.")
    parser.add_argument("--no-mirror", action="store_false", dest="mirror", default=True,
                        help="Jangan mirror frame jika kamera Anda sudah natural (tidak auto-flip). Default: mirror aktif.")
    parser.add_argument("--preview", action=argparse.BooleanOptionalAction, default=True,
                        help="Tampilkan jendela kamera. Matikan saat main game agar lebih ringan.")
    parser.add_argument("--show-guides", action=argparse.BooleanOptionalAction, default=True,
                        help="Tampilkan garis batas visual standing/center pada preview.")
    parser.add_argument("--show-perf", action=argparse.BooleanOptionalAction, default=True,
                        help="Tampilkan FPS dan latency YOLO/LSTM/key pada preview.")
    parser.add_argument("--guide-y", type=float, default=0.50,
                        help="Letak garis horizontal panduan, 0.0 (atas) sampai 1.0 (bawah).")
    parser.add_argument("--dry-run", action="store_true", help="Tampilkan prediksi tanpa menekan tombol keyboard.")
    return parser.parse_args()


def normalize_sequence(features: np.ndarray) -> np.ndarray:
    """Use the first pose of the live window as the movement reference."""
    joints = features.reshape(-1, 12, 2)
    reference_center = (joints[0, 6] + joints[0, 7]) / 2.0
    reference_width = np.linalg.norm(joints[0, 0] - joints[0, 1])
    return ((joints - reference_center) / max(reference_width, 1e-6)).reshape(-1, 24).astype(np.float32)


def get_largest_person(result) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return the 12 LSTM joints and the complete 17-joint preview pose."""
    if result.boxes is None or result.keypoints is None or len(result.boxes) == 0:
        return None, None
    boxes = result.boxes.xyxy.cpu().numpy()
    index = int(np.argmax((boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])))
    keypoints = result.keypoints.xy.cpu().numpy()[index]
    if keypoints.shape[0] < 17:
        return None, None
    return keypoints[YOLO_KEYPOINT_INDICES], keypoints


def draw_light_pose(frame: np.ndarray, pose: np.ndarray) -> None:
    """Draw the complete YOLO skeleton without the cost of result.plot()."""
    points = pose.astype(int)
    for start, end in POSE_EDGES:
        cv2.line(frame, tuple(points[start]), tuple(points[end]), (0, 255, 0), 2)
    for point in points:
        cv2.circle(frame, tuple(point), 4, (0, 255, 0), -1)


def get_horizontal_position(
        current_center: np.ndarray | None,
        baseline_center: np.ndarray | None,
        baseline_shoulder_width: float | None) -> str:
    if current_center is None:
        return "MENUNGGU POSE"
    if baseline_center is None or baseline_shoulder_width is None:
        return "TEKAN C"

    threshold = baseline_shoulder_width * 0.5
    delta_x = float(current_center[0] - baseline_center[0])
    if delta_x < -threshold:
        return "LEFT"
    if delta_x > threshold:
        return "RIGHT"
    return "CENTER"


def keyboard_key(name: str):
    from pynput.keyboard import Key

    return {"space": Key.space, "up": Key.up, "down": Key.down, "left": Key.left, "right": Key.right}[name]


def focus_window(title_part: str) -> bool:
    """Activate the browser window so synthetic keys reach the game canvas."""
    import pygetwindow as window

    active = window.getActiveWindow()
    if active is not None and title_part.lower() in active.title.lower():
        return True

    matches = [item for item in window.getAllWindows() if title_part.lower() in item.title.lower()]
    if not matches:
        return False
    target = next((item for item in matches if not item.isMinimized), matches[0])
    if target.isMinimized:
        target.restore()
    target.activate()
    return True


def send_key(keyboard, name: str, hold_seconds: float, focus_title: str) -> None:
    """Focus the game then send a short physical-style key press."""
    focus_window(focus_title)
    time.sleep(0.02)
    key = keyboard_key(name)
    keyboard.press(key)
    time.sleep(hold_seconds)
    keyboard.release(key)


def main() -> None:
    args = parse_args()
    if not args.model_path.exists() or not YOLO_MODEL_PATH.exists():
        raise FileNotFoundError("Model LSTM primer atau YOLO Pose tidak ditemukan.")
    try:
        import tensorflow as tf
        from pynput.keyboard import Controller
        import pygetwindow  # noqa: F401 - checked here for a clear dependency error
    except ImportError as error:
        raise SystemExit("Dependensi belum lengkap. Jalankan: pip install -r requirements.txt") from error

    metadata_path = args.model_path.with_suffix(".metadata.json")
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    label_to_action = metadata["label_to_action_id"]
    lstm = tf.keras.models.load_model(args.model_path)
    pose_model = YOLO(str(YOLO_MODEL_PATH))
    # Warm-up call must use a single image in HWC format, not a batch-shaped (N,H,W,C) array.
    pose_model.predict(np.zeros((args.height, args.width, 3), dtype=np.uint8), imgsz=args.imgsz,
                       conf=args.confidence, device=args.device, verbose=False)
    keyboard = Controller()
    buffer: deque[np.ndarray] = deque(maxlen=30)
    zone_stability_buffer: deque[str | None] = deque(maxlen=5)
    position_stability_buffer: deque[str | None] = deque(maxlen=5)
    cap = cv2.VideoCapture(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.height)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        raise RuntimeError("Webcam tidak dapat dibuka.")

    window_name = "Subway Surfers Gesture Control"
    if args.preview:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        # Start at the camera's native preview size. Enlarging a 320x240 frame
        # is what made the old preview look zoomed and pixelated.
        cv2.resizeWindow(window_name, args.width, args.height)

    last_action_at = 0.0
    last_action = "Menunggu 30 frame..."
    current_action = "Menunggu pose"
    current_confidence = 0.0
    selected_pose: np.ndarray | None = None
    baseline_center: np.ndarray | None = None
    baseline_shoulder_y: float | None = None
    baseline_knee_y: float | None = None
    baseline_shoulder_width: float | None = None
    zone_candidate: str | None = None
    zone_candidate_count = 0
    zone_armed = True
    position_candidate: str | None = None
    position_candidate_count = 0
    position_armed = True
    frame_number = 0
    pose_updates = 0
    fps_samples: deque[float] = deque(maxlen=30)
    last_loop_at = time.perf_counter()
    fps = 0.0
    yolo_ms = 0.0
    lstm_ms = 0.0
    key_ms = 0.0
    show_status = True  # Toggle untuk menampilkan/menyembunyikan status panel
    try:
        while True:
            loop_started_at = time.perf_counter()
            loop_delta = loop_started_at - last_loop_at
            last_loop_at = loop_started_at
            if loop_delta > 0:
                fps_samples.append(1.0 / loop_delta)
                fps = float(np.mean(fps_samples))

            ok, frame = cap.read()
            if not ok:
                break
            if args.mirror:
                frame = cv2.flip(frame, 1)
            frame_number += 1
            pose_updated = False
            view = frame
            if frame_number % max(args.frame_skip, 1) == 0:
                yolo_started_at = time.perf_counter()
                result = pose_model.predict(frame, device=args.device, imgsz=args.imgsz, conf=0.5, verbose=False)[0]
                yolo_ms = (time.perf_counter() - yolo_started_at) * 1000
                selected, full_pose = get_largest_person(result)
                if selected is not None:
                    selected_pose = selected
                    if args.preview:
                        # Use YOLO's native renderer for the familiar coloured
                        # skeleton and detection box in the camera preview.
                        view = result.plot()
                    pose_updated = True
                    buffer.append(selected.reshape(-1).astype(np.float32))
                    pose_updates += 1

                    if len(buffer) == 30 and pose_updates % max(args.prediction_interval, 1) == 0:
                        sequence = normalize_sequence(np.asarray(buffer, dtype=np.float32))
                        lstm_started_at = time.perf_counter()
                        probabilities = lstm.predict(sequence[None, ...], verbose=0)[0]
                        lstm_ms = (time.perf_counter() - lstm_started_at) * 1000
                        label = int(probabilities.argmax())
                        current_confidence = float(probabilities[label])
                        current_action = label_to_action[str(label)]
                        now = time.monotonic()
                        key_name = GESTURE_TO_KEY.get(current_action)
                        if (key_name is not None
                                and not args.zone_control
                                and not (args.position_control and current_action in {"left", "right"})
                                and current_confidence >= args.confidence
                                and now - last_action_at >= args.cooldown):
                            last_action = f"{current_action.upper()} -> {key_name.upper()}"
                            if not args.dry_run:
                                key_started_at = time.perf_counter()
                                send_key(keyboard, key_name, args.key_hold, args.focus_window)
                                key_ms = (time.perf_counter() - key_started_at) * 1000
                            last_action_at = now

            height, width = view.shape[:2]

            # Visual guide only: it does not alter YOLO keypoints, the LSTM
            # input, nor trigger any keyboard action. It helps the player keep
            # a consistent standing position like the reference video.
            if args.preview and args.show_guides:
                # Before calibration, use the middle of the frame. After the
                # user presses C while standing, align both guides to that
                # person's detected body/shoulder position instead.
                if baseline_center is None:
                    guide_x = width // 2
                    guide_y = int(np.clip(args.guide_y, 0.05, 0.95) * height)
                    guide_label = "CENTER (TEKAN C UNTUK KALIBRASI)"
                else:
                    guide_x = int(np.clip(baseline_center[0], 0, width - 1))
                    guide_y = int(np.clip(
                        baseline_shoulder_y if baseline_shoulder_y is not None else baseline_center[1],
                        0, height - 1))
                    guide_label = "SHOULDER CENTER (TERKALIBRASI)"
                guide_overlay = view.copy()
                cv2.line(guide_overlay, (guide_x, 0), (guide_x, height), (235, 235, 235), 1)
                cv2.line(guide_overlay, (0, guide_y), (width, guide_y), (235, 235, 235), 1)
                cv2.addWeighted(guide_overlay, 0.65, view, 0.35, 0, view)
                cv2.putText(view, "STANDING", (12, height - 112),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
                cv2.putText(view, guide_label, (guide_x + 8, 25),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)

            current_center: np.ndarray | None = None
            current_body_height: float | None = None
            current_body_width: float | None = None
            current_shoulder_y: float | None = None
            current_knee_y: float | None = None
            current_shoulder_width: float | None = None
            body_position = "MENUNGGU POSE"
            if selected_pose is not None:
                shoulder_midpoint = (selected_pose[0] + selected_pose[1]) / 2
                hip_midpoint = (selected_pose[6] + selected_pose[7]) / 2
                knee_midpoint = (selected_pose[8] + selected_pose[9]) / 2
                ankle_midpoint = (selected_pose[10] + selected_pose[11]) / 2
                current_center = (shoulder_midpoint + hip_midpoint) / 2
                current_body_height = float(np.linalg.norm(shoulder_midpoint - ankle_midpoint))
                current_body_width = float(np.linalg.norm(selected_pose[0] - selected_pose[1]))
                current_shoulder_y = float(shoulder_midpoint[1])
                current_knee_y = float(knee_midpoint[1])
                current_shoulder_width = float(np.linalg.norm(selected_pose[0] - selected_pose[1]))
                body_center = current_center.astype(int)
                if args.preview:
                    cv2.circle(view, tuple(body_center), 7, (255, 0, 255), -1)
                    cv2.putText(view, "BODY CENTER", tuple(body_center + np.array([10, 0])),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 2)
            body_position = get_horizontal_position(
                current_center, baseline_center, baseline_shoulder_width)

            if (args.preview and args.show_guides and baseline_center is not None
                    and baseline_shoulder_y is not None and baseline_knee_y is not None
                    and baseline_shoulder_width is not None):
                # Jarak vertical dibuat lebih jelas agar jump dan squat tidak
                # berdempetan di area yang sama. Trigger di atas bahu dan di bawah
                # lutut harus punya jarak yang cukup agar tidak nyantol satu sama lain.
                vertical_span = max(28.0, abs(baseline_knee_y - baseline_shoulder_y) * 0.45)
                jump_y = int(np.clip(baseline_shoulder_y - vertical_span, 0, height - 1))
                squat_y = int(np.clip(baseline_knee_y + vertical_span, 0, height - 1))
                left_x = int(np.clip(baseline_center[0] - baseline_shoulder_width * 0.5, 0, width - 1))
                right_x = int(np.clip(baseline_center[0] + baseline_shoulder_width * 0.5, 0, width - 1))

                zone_overlay = view.copy()
                cv2.rectangle(zone_overlay, (left_x, jump_y), (right_x, squat_y), (255, 255, 255), -1)
                cv2.addWeighted(zone_overlay, 0.08, view, 0.92, 0, view)
                cv2.line(view, (left_x, 0), (left_x, height), (255, 165, 0), 2)
                cv2.line(view, (right_x, 0), (right_x, height), (255, 165, 0), 2)
                cv2.line(view, (0, jump_y), (width, jump_y), (0, 255, 255), 2)
                cv2.line(view, (0, squat_y), (width, squat_y), (0, 0, 255), 2)
                cv2.putText(view, "LEFT LIMIT", (max(5, left_x - 95), 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 165, 0), 2)
                cv2.putText(view, "RIGHT LIMIT", (min(width - 125, right_x + 8), 55),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 165, 0), 2)
                cv2.putText(view, "JUMP LIMIT", (20, max(25, jump_y - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                cv2.putText(view, "SQUAT LIMIT", (20, min(height - 20, squat_y + 25)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 255), 2)

            if args.zone_control:
                # Legacy fallback. Kept only when explicitly enabled; primary control
                # still comes from the LSTM classifier.
                if (baseline_center is not None and baseline_shoulder_y is not None
                        and baseline_knee_y is not None and baseline_shoulder_width is not None):
                    center_x = int(baseline_center[0])
                    vertical_span = max(28.0, abs(baseline_knee_y - baseline_shoulder_y) * 0.45)
                    jump_y = int(baseline_shoulder_y - vertical_span)
                    squat_y = int(baseline_knee_y + vertical_span)
                    left_x = int(baseline_center[0] - baseline_shoulder_width * 0.5)
                    right_x = int(baseline_center[0] + baseline_shoulder_width * 0.5)
                else:
                    center_x, jump_y, squat_y = width // 2, int(height * 0.30), int(height * 0.75)
                    left_x, right_x = int(width * 0.30), int(width * 0.70)
                jump_y = int(np.clip(jump_y, 35, height - 35))
                squat_y = int(np.clip(squat_y, 35, height - 35))
                if args.preview:
                    cv2.line(view, (left_x, 0), (left_x, height), (255, 165, 0), 1)
                    cv2.line(view, (right_x, 0), (right_x, height), (255, 165, 0), 1)
                    cv2.putText(view, "LEFT", (max(5, left_x - 45), 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 165, 0), 2)
                    cv2.putText(view, "RIGHT", (right_x + 8, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 165, 0), 2)
                    cv2.line(view, (0, jump_y), (width, jump_y), (0, 255, 255), 2)
                    cv2.putText(view, "JUMP ZONE", (20, jump_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
                    cv2.line(view, (0, squat_y), (width, squat_y), (0, 0, 255), 2)
                    cv2.putText(view, "SQUAT ZONE", (20, squat_y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

            if pose_updated and args.zone_control:
                zone_action: str | None = None
                if current_center is not None and baseline_center is not None:
                    # Logika pure state: hanya 5 kemungkinan tanpa kombinasi.
                    # Untuk vertical, jarak antara jump dan squat harus jelas agar
                    # tidak saling menutupi. Bila di luar zona atas/bawah tetap
                    # dianggap standing, sementara kiri/kanan masih dipisah sendiri.
                    jump_trigger = jump_y
                    squat_trigger = squat_y
                    if current_center[1] < jump_trigger:
                        zone_action = "jump"
                    elif current_center[1] > squat_trigger:
                        zone_action = "squat"
                    elif current_center[0] < left_x:
                        zone_action = "left"
                    elif current_center[0] > right_x:
                        zone_action = "right"
                    else:
                        zone_action = "standing"

                if zone_action == "standing":
                    # Standing tidak perlu dikirim ke game, reset buffer
                    zone_candidate = None
                    zone_candidate_count = 0
                    zone_armed = True
                elif zone_action is None:
                    zone_candidate = None
                    zone_candidate_count = 0
                    zone_armed = True
                else:
                    zone_stability_buffer.append(zone_action)
                    zone_action = max(set(zone_stability_buffer), key=list(zone_stability_buffer).count) if zone_stability_buffer else None
                    if zone_action == zone_candidate:
                        zone_candidate_count += 1
                    else:
                        zone_candidate = zone_action
                        zone_candidate_count = 1

                now = time.monotonic()
                if (zone_action is not None and zone_action != "standing" and zone_armed
                        and zone_candidate_count >= args.zone_hold
                        and now - last_action_at >= args.cooldown):
                    current_action = zone_action
                    current_confidence = 1.0
                    last_action = f"{zone_action.upper()} -> {GESTURE_TO_KEY[zone_action].upper()} (ZONE)"
                    if not args.dry_run:
                        key_started_at = time.perf_counter()
                        send_key(keyboard, GESTURE_TO_KEY[zone_action], args.key_hold, args.focus_window)
                        key_ms = (time.perf_counter() - key_started_at) * 1000
                    last_action_at = now
                    zone_armed = False

            if (pose_updated and args.position_control and not args.zone_control
                    and baseline_center is not None and baseline_shoulder_y is not None
                    and baseline_shoulder_width is not None):
                position_action = body_position.lower() if body_position in {"LEFT", "RIGHT"} else None

                if position_action is None:
                    position_candidate = None
                    position_candidate_count = 0
                    position_armed = True
                    position_stability_buffer.clear()
                else:
                    position_stability_buffer.append(position_action)
                    position_action = (
                        max(set(position_stability_buffer), key=list(position_stability_buffer).count)
                        if position_stability_buffer else None
                    )
                    if position_action == position_candidate:
                        position_candidate_count += 1
                    else:
                        position_candidate = position_action
                        position_candidate_count = 1

                now = time.monotonic()
                if (position_action is not None and position_armed
                        and position_candidate_count >= args.position_hold
                        and now - last_action_at >= args.cooldown):
                    last_action = f"{position_action.upper()} -> {GESTURE_TO_KEY[position_action].upper()} (POSISI)"
                    if not args.dry_run:
                        key_started_at = time.perf_counter()
                        send_key(keyboard, GESTURE_TO_KEY[position_action], args.key_hold, args.focus_window)
                        key_ms = (time.perf_counter() - key_started_at) * 1000
                    last_action_at = now
                    position_armed = False

            if args.preview:
                if show_status:  # Hanya tampilkan panel status jika show_status = True
                    panel_right = min(width - 10, 760)
                    panel_top = max(0, height - 148)
                    cv2.rectangle(view, (10, panel_top), (panel_right, height - 10), (0, 0, 0), -1)
                    combined_status = f"{current_action.upper()} | {body_position}"
                    cv2.putText(view, f"Status: {combined_status}", (25, panel_top + 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.70, (255, 255, 255), 2)
                    cv2.putText(view, f"Aksi LSTM: {current_action} ({current_confidence:.0%})", (25, panel_top + 58),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
                    cv2.putText(view, f"Aksi terakhir: {last_action}", (25, panel_top + 84),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
                    if args.show_perf:
                        perf_text = f"FPS: {fps:.1f} | YOLO: {yolo_ms:.0f} ms | LSTM: {lstm_ms:.0f} ms | KEY: {key_ms:.0f} ms"
                        cv2.putText(view, perf_text, (25, panel_top + 110),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.47, (120, 255, 120), 1)
                
                # Info bar di bawah (selalu tampil, tapi pesan berbeda tergantung show_status)
                calibration_status = "C: kalibrasi berdiri" if baseline_center is None else "KALIBRASI AKTIF"
                status_info = "S: tampilkan panel" if not show_status else "S: sembunyikan panel"
                cv2.putText(view, f"Pose: {len(buffer)}/30 | {calibration_status} | {status_info} | Q: keluar", (25, height - 17),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.50, (200, 200, 200), 1)

                cv2.imshow(window_name, view)
                key_press = cv2.waitKey(1) & 0xFF
                if key_press == ord("s"):
                    # Toggle show_status dengan tombol S
                    show_status = not show_status
                elif (key_press == ord("c") and current_center is not None
                        and current_shoulder_y is not None and current_knee_y is not None
                        and current_shoulder_width is not None):
                    baseline_center = current_center.copy()
                    baseline_shoulder_y = current_shoulder_y
                    baseline_knee_y = current_knee_y
                    baseline_shoulder_width = current_shoulder_width
                    zone_candidate = None
                    zone_candidate_count = 0
                    zone_armed = True
                    position_candidate = None
                    position_candidate_count = 0
                    position_armed = True
                    last_action = "POSISI BAHU-LUTUT DIKALIBRASI"
                elif key_press == ord("q"):
                    break
    finally:
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
