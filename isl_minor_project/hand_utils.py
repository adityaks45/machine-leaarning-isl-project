"""Shared MediaPipe Hand Landmarker utilities (compatible with MediaPipe 0.10.31+)."""

import os
import urllib.request
import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "hand_landmarker.task")
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),         # Thumb
    (0, 5), (5, 6), (6, 7), (7, 8),         # Index
    (5, 9), (9, 10), (10, 11), (11, 12),    # Middle
    (9, 13), (13, 14), (14, 15), (15, 16),  # Ring
    (13, 17), (17, 18), (18, 19), (19, 20), # Pinky
    (0, 17),                                # Palm base
]


def ensure_model():
    """Download MediaPipe hand_landmarker.task once if not already present."""
    if not os.path.exists(MODEL_PATH):
        print("Downloading MediaPipe hand_landmarker.task (~8 MB)... Please wait.")
        urllib.request.urlretrieve(MODEL_URL, MODEL_PATH)
        print("Download complete:", MODEL_PATH)
    return MODEL_PATH


def create_landmarker(num_hands=2):
    """Create a MediaPipe HandLandmarker configured for real-time video."""
    model_path = ensure_model()
    base_options = mp_python.BaseOptions(model_asset_path=model_path)
    options = vision.HandLandmarkerOptions(
        base_options=base_options,
        running_mode=vision.RunningMode.VIDEO,
        num_hands=num_hands,
        min_hand_detection_confidence=0.5,
        min_hand_presence_confidence=0.5,
        min_tracking_confidence=0.5,
    )
    return vision.HandLandmarker.create_from_options(options)


def _normalize_single_hand(landmarks):
    """Convert 21 landmarks into 63 wrist-relative, scale-normalized floats."""
    coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks], dtype=np.float32)
    wrist = coords[0].copy()
    coords -= wrist
    max_dist = np.max(np.linalg.norm(coords, axis=1))
    if max_dist > 1e-6:
        coords /= max_dist
    return coords.flatten()


def extract_features(result):
    """Extract a fixed 126-element feature vector (Left 63 + Right 63)."""
    if not result.hand_landmarks:
        return None

    left_vec = np.zeros(63, dtype=np.float32)
    right_vec = np.zeros(63, dtype=np.float32)
    left_filled = False
    right_filled = False

    for idx, hand_lms in enumerate(result.hand_landmarks):
        vec = _normalize_single_hand(hand_lms)
        label = ""
        if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
            label = result.handedness[idx][0].category_name.lower()

        if label == "left" and not left_filled:
            left_vec = vec
            left_filled = True
        elif label == "right" and not right_filled:
            right_vec = vec
            right_filled = True
        elif not left_filled:
            left_vec = vec
            left_filled = True
        elif not right_filled:
            right_vec = vec
            right_filled = True

    return np.concatenate([left_vec, right_vec])


def draw_landmarks(frame, result):
    """Draw hand skeleton and keypoints onto an OpenCV BGR frame."""
    if not result.hand_landmarks:
        return frame

    h, w = frame.shape[:2]
    colors = [(0, 220, 120), (255, 170, 40)]

    for hand_idx, hand_lms in enumerate(result.hand_landmarks):
        color = colors[hand_idx % len(colors)]
        pts = [(int(lm.x * w), int(lm.y * h)) for lm in hand_lms]

        for a, b in HAND_CONNECTIONS:
            cv2.line(frame, pts[a], pts[b], color, 2, cv2.LINE_AA)
        for pt in pts:
            cv2.circle(frame, pt, 4, (255, 255, 255), -1, cv2.LINE_AA)
            cv2.circle(frame, pt, 2, color, -1, cv2.LINE_AA)

    return frame