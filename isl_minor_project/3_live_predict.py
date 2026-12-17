"""
Step 3: Real-Time ISL Hand Gesture to Text Converter
Always loads isl_model.pkl from the same folder as this script.
"""

from collections import Counter, deque
import os
import pickle
import time
import cv2
import mediapipe as mp
from hand_utils import create_landmarker, extract_features, draw_landmarks

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(BASE_DIR, "isl_model.pkl")

CONFIDENCE_THRESHOLD = 0.65
WINDOW_SIZE = 10
HOLD_FRAMES = 14
COOLDOWN_SEC = 1.2


def main():
    if not os.path.exists(MODEL_FILE):
        print(f"Error: '{MODEL_FILE}' nahi mili. Pehle 2_train_model.py chalao.")
        return

    with open(MODEL_FILE, "rb") as f:
        bundle = pickle.load(f)
    model = bundle["model"]

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Webcam open nahi hua.")
        return

    pred_window = deque(maxlen=WINDOW_SIZE)
    sentence = ""
    stable_label = None
    stable_count = 0
    last_added_label = None
    last_added_time = 0.0
    start_time = time.time()

    print("=== Live ISL to Text Started ===")
    print("Controls: [Space] = Space | [B] = Backspace | [C] = Clear | [Q] = Quit")

    with create_landmarker(num_hands=2) as landmarker:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)
            h, w = frame.shape[:2]
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            timestamp_ms = int((time.time() - start_time) * 1000)

            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            draw_landmarks(frame, result)

            current_display = "No Hand"
            current_conf = 0.0
            features = extract_features(result)

            if features is not None:
                probs = model.predict_proba([features])[0]
                best_idx = int(probs.argmax())
                current_conf = float(probs[best_idx])
                raw_label = model.classes_[best_idx]

                if current_conf >= CONFIDENCE_THRESHOLD:
                    pred_window.append(raw_label)
                    voted_label = Counter(pred_window).most_common(1)[0][0]
                    current_display = voted_label

                    if voted_label == stable_label:
                        stable_count += 1
                    else:
                        stable_label = voted_label
                        stable_count = 1

                    now = time.time()
                    if stable_count >= HOLD_FRAMES:
                        if voted_label != last_added_label or (now - last_added_time) >= COOLDOWN_SEC:
                            if len(voted_label) > 1:
                                sentence += (" " if sentence and not sentence.endswith(" ") else "") + voted_label + " "
                            else:
                                sentence += voted_label
                            last_added_label = voted_label
                            last_added_time = now
                            stable_count = 0
                else:
                    current_display = "Uncertain"
                    stable_count = 0
            else:
                pred_window.clear()
                stable_label = None
                stable_count = 0

            cv2.rectangle(frame, (0, 0), (w, 60), (25, 25, 25), -1)
            top_text = f"Detected: {current_display} ({current_conf * 100:.0f}%)"
            cv2.putText(frame, top_text, (15, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 230, 120), 2)

            cv2.rectangle(frame, (0, h - 90), (w, h), (20, 20, 20), -1)
            cv2.putText(
                frame,
                f"Text: {sentence[-45:]}",
                (15, h - 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                (255, 255, 255),
                2,
            )
            cv2.putText(
                frame,
                "[Space] Space  |  [B] Backspace  |  [C] Clear  |  [Q] Quit",
                (15, h - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (180, 180, 180),
                1,
            )

            cv2.imshow("ISL to Text Converter", frame)
            key = cv2.waitKey(1) & 0xFF

            if key == ord(" "):
                sentence += " "
            elif key == ord("b"):
                sentence = sentence[:-1]
            elif key == ord("c"):
                sentence = ""
                last_added_label = None
            elif key == ord("q"):
                break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()