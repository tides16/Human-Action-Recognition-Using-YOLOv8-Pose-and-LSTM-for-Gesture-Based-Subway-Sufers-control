from ultralytics import YOLO
import cv2
from pathlib import Path


# ==========================================
# 1. Load YOLOv8 Pose
# ==========================================
ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT_DIR / "models" / "yolo" / "yolov8n-pose.pt"
model = YOLO(str(MODEL_PATH))


# ==========================================
# 2. Buka Webcam
# ==========================================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Webcam tidak dapat dibuka!")
    exit()


# ==========================================
# 3. Real-time
# ==========================================
while True:

    ret, frame = cap.read()

    if not ret:
        print("Frame tidak dapat dibaca!")
        break

    # Mirror
    frame = cv2.flip(frame, 1)

    h, w = frame.shape[:2]

    # ======================================
    # YOLO POSE
    # ======================================
    results = model.predict(
        source=frame,
        device=0 if cv2.cuda.getCudaEnabledDeviceCount() > 0 else "cpu",
        conf=0.5,
        verbose=False
    )

    result = results[0]

    # ======================================
    # CARI ORANG TERBESAR
    # ======================================

    if result.boxes is not None and len(result.boxes) > 0:

        boxes = result.boxes.xyxy.cpu().numpy()

        # Hitung luas bounding box
        areas = []

        for box in boxes:
            x1, y1, x2, y2 = box

            width = x2 - x1
            height = y2 - y1

            area = width * height
            areas.append(area)

        # Ambil orang dengan bounding box terbesar
        best_idx = areas.index(max(areas))

        # Ambil hanya orang tersebut
        person_result = result[[best_idx]]

        # ==================================
        # GAMBAR POSE ORANG UTAMA SAJA
        # ==================================

        annotated_frame = person_result.plot(
            boxes=True,
            labels=True,
            conf=True
        )

        # ==================================
        # AMBIL KEYPOINT
        # ==================================

        keypoints = person_result.keypoints.xy.cpu().numpy()

        if len(keypoints) > 0:

            person = keypoints[0]

            # Keypoint YOLOv8
            nose = person[0]

            left_shoulder = person[5]
            right_shoulder = person[6]

            left_hip = person[11]
            right_hip = person[12]

            left_ankle = person[15]
            right_ankle = person[16]

            # ==================================
            # TITIK TENGAH TUBUH
            # ==================================

            hip_x = int(
                (left_hip[0] + right_hip[0]) / 2
            )

            hip_y = int(
                (left_hip[1] + right_hip[1]) / 2
            )

            # Titik tengah bahu
            shoulder_x = int(
                (left_shoulder[0] + right_shoulder[0]) / 2
            )

            shoulder_y = int(
                (left_shoulder[1] + right_shoulder[1]) / 2
            )

            # ==================================
            # TITIK TENGAH TUBUH
            # ==================================

            body_center_x = int(
                (shoulder_x + hip_x) / 2
            )

            body_center_y = int(
                (shoulder_y + hip_y) / 2
            )

            cv2.circle(
                annotated_frame,
                (body_center_x, body_center_y),
                8,
                (255, 0, 255),
                -1
            )

            cv2.putText(
                annotated_frame,
                "CENTER",
                (body_center_x + 10, body_center_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (255, 0, 255),
                2
            )


    else:

        # Tidak ada manusia
        annotated_frame = frame.copy()


    # ==========================================
    # GARIS TENGAH
    # ==========================================

    center_x = w // 2

    cv2.line(
        annotated_frame,
        (center_x, 0),
        (center_x, h),
        (255, 255, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        "CENTER",
        (center_x + 10, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        (255, 255, 255),
        2
    )


    # ==========================================
    # JUMP ZONE
    # ==========================================

    jump_y = int(h * 0.30)

    cv2.line(
        annotated_frame,
        (0, jump_y),
        (w, jump_y),
        (0, 255, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        "JUMP ZONE",
        (20, jump_y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 255, 255),
        2
    )


    # ==========================================
    # SQUAT ZONE
    # ==========================================

    squat_y = int(h * 0.75)

    cv2.line(
        annotated_frame,
        (0, squat_y),
        (w, squat_y),
        (0, 0, 255),
        2
    )

    cv2.putText(
        annotated_frame,
        "SQUAT ZONE",
        (20, squat_y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (0, 0, 255),
        2
    )


    # ==========================================
    # STATUS
    # ==========================================

    cv2.rectangle(
        annotated_frame,
        (10, 10),
        (310, 65),
        (0, 0, 0),
        -1
    )

    cv2.putText(
        annotated_frame,
        "POSE DETECTION",
        (25, 48),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.8,
        (255, 255, 255),
        2
    )


    # ==========================================
    # TAMPILKAN
    # ==========================================

    cv2.imshow(
        "Subway Surfers - YOLOv8 Pose",
        annotated_frame
    )


    # Q untuk keluar
    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ==========================================
# CLEANUP
# ==========================================

cap.release()
cv2.destroyAllWindows()
