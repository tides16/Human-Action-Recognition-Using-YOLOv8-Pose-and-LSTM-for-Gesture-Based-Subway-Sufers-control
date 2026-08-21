from ultralytics import YOLO
import cv2
from pathlib import Path


# ==========================================
# 1. LOAD MODEL
# ==========================================
ROOT_DIR = Path(__file__).resolve().parents[2]
MODEL_PATH = ROOT_DIR / "models" / "yolo" / "yolov8n-pose.pt"
model = YOLO(str(MODEL_PATH))


# ==========================================
# 2. WEBCAM
# ==========================================
cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Webcam tidak dapat dibuka!")
    exit()


# ==========================================
# 3. KEYPOINT YANG DIGUNAKAN
# ==========================================
KEYPOINTS = {
    5: "left_shoulder",
    6: "right_shoulder",

    7: "left_elbow",
    8: "right_elbow",

    9: "left_wrist",
    10: "right_wrist",

    11: "left_hip",
    12: "right_hip",

    13: "left_knee",
    14: "right_knee",

    15: "left_ankle",
    16: "right_ankle"
}


# ==========================================
# 4. LOOP
# ==========================================
while True:

    ret, frame = cap.read()

    if not ret:
        print("Frame tidak dapat dibaca!")
        break

    # Mirror
    frame = cv2.flip(frame, 1)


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
    # CEK POSE
    # ======================================
    if result.keypoints is not None:

        keypoints = result.keypoints.xy.cpu().numpy()

        if len(keypoints) > 0:

            # Ambil orang pertama
            person = keypoints[0]


            print("\n========== KEYPOINT ==========")


            # ==================================
            # AMBIL KEYPOINT YANG DIPERLUKAN
            # ==================================

            for index, name in KEYPOINTS.items():

                x, y = person[index]

                print(
                    f"{name:15s} "
                    f"x={x:7.2f} "
                    f"y={y:7.2f}"
                )


            # ==================================
            # BUAT VECTOR
            # ==================================

            feature_vector = []

            for index in KEYPOINTS:

                x, y = person[index]

                feature_vector.extend([x, y])


            print("\nFeature vector:")
            print(feature_vector)

            print("Jumlah fitur:", len(feature_vector))


    # ======================================
    # TAMPILKAN SKELETON
    # ======================================

    annotated_frame = result.plot()


    cv2.imshow(
        "Subway Surfers - Keypoint Extraction",
        annotated_frame
    )


    # ======================================
    # Q = KELUAR
    # ======================================

    if cv2.waitKey(1) & 0xFF == ord("q"):
        break


# ==========================================
# CLEANUP
# ==========================================
cap.release()
cv2.destroyAllWindows()
