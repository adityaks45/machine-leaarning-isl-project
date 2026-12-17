"""
Step 1: Collect ISL Hand Gesture Data from Webcam
- Auto-resumes: skips signs that are already saved in isl_data.csv
- Always saves isl_data.csv in the same folder as this script
"""

from collections import Counter
import csv
import os
import time
import cv2
import mediapipe as mp
from hand_utils import create_landmarker, extract_features, draw_landmarks

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "isl_data.csv")

LABELS = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "HELLO", "YES", "NO", "THANKS", "PLEASE",
]
LABELS = ["HELLO", "YES", "NO", "THANKS", "PLEASE"]
SAMPLES_PER_CLASS = 100


def get_existing_counts(path):
    """Count already-recorded samples per label so we don't duplicate work."""
    counts = Counter()
    if not os.path.exists(path):
        return counts
    with open(path, "r", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) == 127:
                counts[row[0]] += 1
    return counts


def main():
    existing = get_existing_counts(DATA_FILE)
    remaining_labels = [lbl for lbl in LABELS if existing[lbl] < SAMPLES_PER_CLASS]

    if existing:
        done = [lbl for lbl in LABELS if existing[lbl] >= SAMPLES_PER_CLASS]
        print("Already recorded signs (auto-skipped):", done)

    if not remaining_labels:
        print("Saare signs already record ho chuke hain! Ab 2_train_model.py chalao.")
        return

    file_exists = os.path.exists(DATA_FILE)
    mode = "a" if file_exists else "w"

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Webcam open nahi hua. Camera check karo.")
        return

    print("=== ISL Data Collection Started ===")
    print("Controls: [S] = Start recording | [N] = Skip sign | [Q] = Quit")

    start_time = time.time()

    with create_landmarker(num_hands=2) as landmarker, open(DATA_FILE, mode, newline="") as f:
        writer = csv.writer(f)
        if not file_exists:
            writer.writerow(["label"] + [f"f{i}" for i in range(126)])

        for label in remaining_labels:
            collected = existing[label]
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
                        writer.writerow([label] + features.tolist())
                        collected += 1

                cv2.rectangle(frame, (0, 0), (frame.shape[1], 75), (25, 25, 25), -1)
                status = (
                    f"RECORDING '{label}': {collected}/{SAMPLES_PER_CLASS}"
                    if recording
                    else f"Ready for '{label}' -> Press 'S' Record | 'N' Skip | 'Q' Quit"
                )
                bar_color = (0, 220, 120) if recording else (0, 200, 255)
                cv2.putText(frame, status, (15, 45), cv2.FONT_HERSHEY_SIMPLEX, 0.72, bar_color, 2)

                if recording:
                    progress = int((collected / SAMPLES_PER_CLASS) * frame.shape[1])
                    cv2.rectangle(frame, (0, 68), (progress, 75), (0, 220, 120), -1)

                cv2.imshow("ISL Data Collector", frame)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("s"):
                    recording = True
                elif key == ord("n"):
                    print(f"Skipped '{label}'")
                    break
                elif key == ord("q"):
                    f.flush()
                    print("Stopped. Recorded data safely saved to:", DATA_FILE)
                    cap.release()
                    cv2.destroyAllWindows()
                    return

            if collected >= SAMPLES_PER_CLASS:
                f.flush()
                print(f"Saved {collected} samples for '{label}'")

    cap.release()
    cv2.destroyAllWindows()
    print("Done! Dataset saved to:", DATA_FILE)


if __name__ == "__main__":
    main()