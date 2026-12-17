"""
One-Click Script: Record HELLO, YES, NO, THANKS, PLEASE + Auto-Retrain Model!
- Keeps all your previously recorded signs (A-Z, 1-9) safe in isl_data.csv
- Records only these 5 words (press S to record each, N to skip)
- Automatically retrains and saves isl_model.pkl when done!
"""

import csv
import os
import pickle
import time
import cv2
import mediapipe as mp
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from hand_utils import create_landmarker, extract_features, draw_landmarks

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "isl_data.csv")
MODEL_FILE = os.path.join(BASE_DIR, "isl_model.pkl")

NEW_WORDS = ["HELLO", "YES", "NO", "THANKS", "PLEASE"]
SAMPLES_PER_CLASS = 100


def record_new_words():
    # Keep existing rows except any old rows of NEW_WORDS (so re-recording is clean)
    kept_rows = []
    if os.path.exists(DATA_FILE):
        with open(DATA_FILE, "r", newline="") as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if len(row) == 127 and row[0] not in NEW_WORDS:
                    kept_rows.append(row)

    new_rows = []
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Webcam open nahi hua.")
        return False

    print("=== Recording 5 Words: HELLO, YES, NO, THANKS, PLEASE ===")
    print("Haath upar (chest/shoulder ke paas) rakhna! [S] = Record | [N] = Skip | [Q] = Finish")
    start_time = time.time()

    with create_landmarker(num_hands=2) as landmarker:
        for word in NEW_WORDS:
            collected = 0
            recording = False

            while collected < SAMPLES_PER_CLASS:
                ret, frame = cap.read()
                if not ret:
                    break

                frame = cv2.flip(frame, 1)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                timestamp_ms = int((time.time() - start_time) * 1000)

                result = landmarker.detect_for_video(mp_image, timestamp_ms)
                draw_landmarks(frame, result)

                if recording:
                    features = extract_features(result)
                    if features is not None:
                        new_rows.append([word] + features.tolist())
                        collected += 1

                cv2.rectangle(frame, (0, 0), (frame.shape[1], 75), (25, 25, 25), -1)
                status = (
                    f"RECORDING '{word}': {collected}/{SAMPLES_PER_CLASS}"
                    if recording
                    else f"Make '{word}' sign -> Press 'S' to Record | 'N' Skip | 'Q' Stop"
                )
                bar_color = (0, 220, 120) if recording else (0, 200, 255)
                cv2.putText(frame, status, (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.7, bar_color, 2)

                if recording:
                    progress = int((collected / SAMPLES_PER_CLASS) * frame.shape[1])
                    cv2.rectangle(frame, (0, 68), (progress, 75), (0, 220, 120), -1)

                cv2.imshow("Record 5 Words", frame)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("s"):
                    recording = True
                elif key == ord("n"):
                    print(f"Skipped '{word}'")
                    break
                elif key == ord("q"):
                    break

            if collected >= SAMPLES_PER_CLASS:
                print(f"Recorded '{word}' ({collected} samples)")

            if key == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()

    # Save combined dataset (old A-Z/1-9 + newly recorded words)
    all_rows = kept_rows + new_rows
    with open(DATA_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["label"] + [f"f{i}" for i in range(126)])
        writer.writerows(all_rows)

    print(f"Dataset updated! Total samples: {len(all_rows)}")
    return len(all_rows) > 0


def retrain_model():
    X, y = [], []
    with open(DATA_FILE, "r", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) == 127:
                y.append(row[0])
                X.append([float(v) for v in row[1:]])

    X = np.array(X, dtype=np.float32)
    y = np.array(y)
    classes = sorted(set(y))
    print(f"\nRetraining model on {len(X)} samples ({len(classes)} signs): {classes}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"New Test Accuracy: {acc * 100:.2f}%")

    with open(MODEL_FILE, "wb") as f:
        pickle.dump({"model": model, "classes": classes}, f)
    print("Model updated & saved! Ab seedha 3_live_predict.py chalao.")


if __name__ == "__main__":
    if record_new_words():
        retrain_model()