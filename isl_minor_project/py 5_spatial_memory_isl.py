"""
Spatial Memory ISL Communicator (Loci Referencing + Hands-Free Voice)
Solves the Spatial Referencing gap using your existing isl_model.pkl (NO retraining needed!).

How it works:
  1. Sign letters/words normally (e.g. A-M or HELLO) to form a word.
  2. Move your hand to any spot in the air and make the 'PLEASE' sign (or press P)
     -> Pins that word to that 3D air location (Spatial Anchor)!
  3. 10, 30, or 60+ seconds later, simply POINT your index finger at that spot in the air
     -> System recalls the pinned word from Spatial Memory, adds it to text & speaks it!

Hands-Free Gestures:
  - PLEASE  -> Pin last word to current air spot (Spatial Memory)
  - POINT   -> Recall word from a saved air spot (just extend index finger!)
  - YES     -> Speak full sentence aloud (offline Voice)
  - NO      -> Backspace
  - THANKS  -> Save conversation to isl_transcript.txt

Demo Keys: [Space]=Space | [V]=Toggle Invisible Air Mode | [R]=Reset Anchors | [C]=Clear | [Q]=Quit
"""

from collections import Counter, deque
from datetime import datetime
import math
import os
import pickle
import threading
import time
import cv2
import mediapipe as mp
from hand_utils import create_landmarker, extract_features, draw_landmarks

try:
    import pyttsx3
    HAS_TTS = True
except ImportError:
    HAS_TTS = False

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_FILE = os.path.join(BASE_DIR, "isl_model.pkl")
TRANSCRIPT_FILE = os.path.join(BASE_DIR, "isl_transcript.txt")

CONFIDENCE_THRESHOLD = 0.55
WINDOW_SIZE = 10
HOLD_FRAMES = 15          # ~0.5 sec hold to trigger a sign
RECALL_HOLD_FRAMES = 14   # ~0.5 sec pointing at an air spot to recall
COOLDOWN_SEC = 1.6
ANCHOR_RADIUS_PX = 85     # Match radius around a saved spatial spot

GESTURE_COMMANDS = {
    "YES": "SPEAK",
    "NO": "BACKSPACE",
    "PLEASE": "PIN_SPOT",
    "THANKS": "SAVE",
}


def speak_async(text):
    if not text.strip():
        return

    def _worker():
        if not HAS_TTS:
            return
        try:
            engine = pyttsx3.init()
            engine.setProperty("rate", 155)
            engine.say(text)
            engine.runAndWait()
            engine.stop()
        except Exception as exc:
            print("TTS error:", exc)

    threading.Thread(target=_worker, daemon=True).start()


def save_transcript(text, anchors):
    clean = text.strip()
    if not clean:
        return False
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    anchor_summary = ", ".join(f"{a['word']}@({a['x']},{a['y']})" for a in anchors)
    with open(TRANSCRIPT_FILE, "a", encoding="utf-8") as f:
        f.write(f"[{ts}] {clean}  |  Spatial Anchors: [{anchor_summary}]\n")
    return True


def is_pointing_gesture(result, frame_w, frame_h):
    """
    Detect a single-hand index-finger pointing gesture using MediaPipe geometry.
    Returns (tip_x, tip_y) in pixels if pointing, else None.
    """
    if not result.hand_landmarks or len(result.hand_landmarks) != 1:
        return None

    lm = result.hand_landmarks[0]
    wrist = lm[0]

    def dist(a, b):
        return math.hypot(a.x - b.x, a.y - b.y)

    # Index finger extended (tip farther from wrist than PIP joint)
    index_extended = dist(lm[8], wrist) > dist(lm[6], wrist) * 1.25
    # Middle, ring, pinky curled (tips closer to wrist than their PIP joints)
    middle_curled = dist(lm[12], wrist) < dist(lm[10], wrist) * 1.05
    ring_curled = dist(lm[16], wrist) < dist(lm[14], wrist) * 1.05
    pinky_curled = dist(lm[20], wrist) < dist(lm[18], wrist) * 1.05

    if index_extended and middle_curled and ring_curled and pinky_curled:
        return int(lm[8].x * frame_w), int(lm[8].y * frame_h)
    return None


def get_primary_hand_pos(result, frame_w, frame_h):
    """Return index fingertip (x, y) in pixels for pinning an anchor."""
    if not result.hand_landmarks:
        return None
    tip = result.hand_landmarks[0][8]
    return int(tip.x * frame_w), int(tip.y * frame_h)


def get_last_word(sentence):
    tokens = sentence.strip().split()
    return tokens[-1] if tokens else ""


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
    anchors = []  # List of dicts: {"word", "x", "y", "created_at"}
    show_anchors = True

    stable_label = None
    stable_count = 0
    last_trigger_label = None
    last_trigger_time = 0.0

    recall_target_idx = None
    recall_count = 0
    last_recall_time = 0.0

    toast_msg = "Spatial Memory Ready! Sign a word, then PLEASE to Pin."
    toast_until = time.time() + 4.0
    toast_color = (0, 220, 120)
    start_time = time.time()

    print("=== Spatial Memory ISL Communicator Started ===")
    print("Gestures: PLEASE=Pin Spot | POINT=Recall Spot | YES=Speak | NO=Delete | THANKS=Save")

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

            now = time.time()
            current_display = "No Hand"
            current_conf = 0.0

            # 1. Check Spatial Memory Recall (pointing at a saved air spot)
            point_pos = is_pointing_gesture(result, w, h)
            matched_idx = None
            if point_pos is not None and anchors:
                px, py = point_pos
                cv2.circle(frame, (px, py), 10, (0, 255, 255), 2)
                best_dist = ANCHOR_RADIUS_PX
                for idx, anc in enumerate(anchors):
                    d = math.hypot(px - anc["x"], py - anc["y"])
                    if d < best_dist:
                        best_dist = d
                        matched_idx = idx

            if matched_idx is not None:
                anc = anchors[matched_idx]
                current_display = f"POINTING -> {anc['word']}"
                current_conf = 1.0
                stable_count = 0

                if matched_idx == recall_target_idx:
                    recall_count += 1
                else:
                    recall_target_idx = matched_idx
                    recall_count = 1

                # Draw recall progress circle
                angle = int(360 * min(recall_count / RECALL_HOLD_FRAMES, 1.0))
                cv2.ellipse(frame, (anc["x"], anc["y"]), (42, 42), -90, 0, angle, (0, 255, 255), 4)

                if recall_count >= RECALL_HOLD_FRAMES and (now - last_recall_time) >= COOLDOWN_SEC:
                    recalled_word = anc["word"]
                    age_sec = int(now - anc["created_at"])
                    sentence += (" " if sentence and not sentence.endswith(" ") else "") + recalled_word + " "
                    speak_async(recalled_word)
                    toast_msg = f"RECALLED '{recalled_word}' (pinned {age_sec}s ago)!"
                    toast_color = (0, 255, 255)
                    toast_until = now + 2.5
                    last_recall_time = now
                    recall_count = 0
            else:
                recall_target_idx = None
                recall_count = 0

                # 2. Standard ISL Gesture Recognition
                features = extract_features(result)
                if features is not None:
                    probs = model.predict_proba([features])[0]
                    best_idx = int(probs.argmax())
                    current_conf = float(probs[best_idx])
                    raw_label = str(model.classes_[best_idx])

                    if current_conf >= CONFIDENCE_THRESHOLD:
                        pred_window.append(raw_label)
                        voted_label = Counter(pred_window).most_common(1)[0][0]
                        cmd_tag = GESTURE_COMMANDS.get(voted_label)
                        current_display = f"{voted_label} [{cmd_tag}]" if cmd_tag else voted_label

                        if voted_label == stable_label:
                            stable_count += 1
                        else:
                            stable_label = voted_label
                            stable_count = 1

                        if stable_count >= HOLD_FRAMES:
                            if voted_label != last_trigger_label or (now - last_trigger_time) >= COOLDOWN_SEC:
                                if cmd_tag == "PIN_SPOT":
                                    word_to_pin = get_last_word(sentence)
                                    pos = get_primary_hand_pos(result, w, h)
                                    if word_to_pin and pos:
                                        anchors.append({
                                            "word": word_to_pin,
                                            "x": pos[0],
                                            "y": pos[1],
                                            "created_at": now,
                                        })
                                        toast_msg = f"PINNED '{word_to_pin}' in 3D air!"
                                        toast_color = (255, 190, 0)
                                    else:
                                        toast_msg = "Sign a word first, then pin!"
                                        toast_color = (0, 180, 255)
                                elif cmd_tag == "SPEAK":
                                    if sentence.strip():
                                        speak_async(sentence)
                                        toast_msg = f"SPEAKING: {sentence.strip()[-28:]}"
                                        toast_color = (255, 200, 0)
                                elif cmd_tag == "BACKSPACE":
                                    sentence = sentence[:-1]
                                    toast_msg = "BACKSPACE"
                                    toast_color = (80, 140, 255)
                                elif cmd_tag == "SAVE":
                                    if save_transcript(sentence, anchors):
                                        toast_msg = "SAVED to isl_transcript.txt!"
                                        toast_color = (0, 230, 120)
                                else:
                                    if len(voted_label) > 1:
                                        sentence += (" " if sentence and not sentence.endswith(" ") else "") + voted_label + " "
                                    else:
                                        sentence += voted_label
                                    toast_msg = f"ADDED: {voted_label}"
                                    toast_color = (0, 230, 120)

                                toast_until = now + 2.2
                                last_trigger_label = voted_label
                                last_trigger_time = now
                                stable_count = 0
                    else:
                        current_display = "Uncertain"
                        stable_count = 0
                else:
                    pred_window.clear()
                    stable_label = None
                    stable_count = 0

            # --- Draw Saved Spatial Memory Anchors in Air ---
            if show_anchors:
                for idx, anc in enumerate(anchors, start=1):
                    ax, ay = anc["x"], anc["y"]
                    age = int(now - anc["created_at"])
                    cv2.circle(frame, (ax, ay), 34, (255, 190, 0), 2)
                    cv2.circle(frame, (ax, ay), 5, (255, 190, 0), -1)
                    tag = f"#{idx} {anc['word']} ({age}s)"
                    cv2.rectangle(frame, (ax - 55, ay - 56), (ax + 75, ay - 36), (25, 25, 35), -1)
                    cv2.putText(frame, tag, (ax - 50, ay - 41), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 220, 80), 1)

            # --- Top HUD Bar ---
            cv2.rectangle(frame, (0, 0), (w, 62), (22, 22, 28), -1)
            cv2.putText(
                frame,
                f"Sign: {current_display} ({current_conf * 100:.0f}%)",
                (15, 38),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.78,
                (0, 235, 130),
                2,
            )
            mode_txt = f"Anchors: {len(anchors)} | Air Overlay: {'ON' if show_anchors else 'INVISIBLE'}"
            cv2.putText(frame, mode_txt, (w - 285, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 220, 255), 1)

            hold_ratio = min(stable_count / HOLD_FRAMES, 1.0)
            if hold_ratio > 0:
                cv2.rectangle(frame, (0, 56), (int(w * hold_ratio), 62), (0, 210, 255), -1)

            # Toast banner
            if now < toast_until:
                cv2.rectangle(frame, (15, 70), (470, 104), (30, 30, 38), -1)
                cv2.putText(frame, toast_msg, (25, 93), cv2.FONT_HERSHEY_SIMPLEX, 0.56, toast_color, 2)

            # --- Bottom Text + Controls Bar ---
            cv2.rectangle(frame, (0, h - 102), (w, h), (18, 18, 24), -1)
            cv2.putText(frame, f"Text: {sentence[-42:]}", (15, h - 58), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 2)
            cv2.putText(
                frame,
                "PLEASE=Pin Spot | POINT=Recall | YES=Speak | NO=Del | [V]=Invisible Air | [R]=Reset | [Q]=Quit",
                (15, h - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.42,
                (120, 220, 255),
                1,
            )

            cv2.imshow("Spatial Memory ISL Communicator", frame)
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord(" "):
                sentence += " "
            elif key == ord("c"):
                sentence = ""
            elif key == ord("r"):
                anchors.clear()
                toast_msg = "Spatial Anchors Cleared"
                toast_until = now + 1.5
            elif key == ord("v"):
                show_anchors = not show_anchors
                toast_msg = "Air Overlay: ON" if show_anchors else "Air Overlay: INVISIBLE (True Empty Air!)"
                toast_until = now + 2.0
            elif key == ord("p"):
                # Quick keyboard fallback to pin last word at current hand position
                word_to_pin = get_last_word(sentence)
                pos = get_primary_hand_pos(result, w, h)
                if word_to_pin and pos:
                    anchors.append({"word": word_to_pin, "x": pos[0], "y": pos[1], "created_at": now})
                    toast_msg = f"PINNED '{word_to_pin}' in 3D air!"
                    toast_color = (255, 190, 0)
                    toast_until = now + 2.0

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()