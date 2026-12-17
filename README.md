# machine-leaarning-isl-project
machine learning collage project based on isl language 
Camera-Based Hand Gesture Recognition for Indian Sign Language (ISL) to Text

A lightweight, real-time Machine Learning project that detects one-handed and two-handed Indian Sign Language (ISL) gestures from a standard laptop webcam and converts them into text and offline voice — featuring a Spatial Memory (Air Referencing) module and Hands-Free Gesture Controls.

Unlike raw-image CNN approaches that struggle with lighting and background changes, this project uses Google MediaPipe Hand Landmarker to extract 21 3D keypoints per hand (126 normalized features) and classifies them with a Random Forest Classifier, running smoothly offline on a regular CPU.

Key Features

2-Hand ISL Support: Tracks both hands simultaneously (2 hands × 21 landmarks × 3 coordinates = 126 features) with automatic zero-padding when only one hand is shown.

Distance & Background Invariant: Wrist-relative coordinate normalization (coords - wrist, scaled by max hand distance) keeps predictions consistent regardless of camera distance or background.

High Accuracy on CPU: Trained on a balanced, self-collected dataset of 2,000 samples across 20 ISL signs, achieving 98.25% test accuracy (393/400) with no GPU required.

Smooth Real-Time Output: Uses a 10-frame majority voting buffer, confidence threshold, and hold timer to stop flickering letters during live signing.

Zero-Keyboard Hands-Free Mode (4_handsfree_communicator.py): Control typing, editing, offline voice (pyttsx3), and transcript saving entirely through gestures, complete with a live Top-3 confidence HUD.

Spatial Memory / Air Referencing (5_spatial_memory_isl.py): Pin a signed word to an invisible spot in the air and recall it later simply by pointing your index finger back at that spot — addressing a common gap in frame-by-frame sign language models.

Project Structure

isl_minor_project/
├── hand_utils.py                 # MediaPipe loader, wrist normalization, padding & skeleton drawing
├── 1_collect_data.py             # Webcam data collector with auto-resume (saves to isl_data.csv)
├── add_words.py                  # Quick script to record 5 core words and auto-retrain isl_model.pkl
├── 2_train_model.py              # 80:20 stratified split, Random Forest training & evaluation
├── 3_live_predict.py             # Basic real-time ISL-to-Text webcam demo
├── 4_handsfree_communicator.py   # Hands-free communicator with offline voice & Top-3 HUD
├── 5_spatial_memory_isl.py       # Spatial Memory (pin & point recall) + hands-free voice demo
├── requirements.txt              # Python dependencies
├── isl_data.csv                  # Generated dataset (2,000 rows × 127 columns)
├── isl_model.pkl                 # Trained Random Forest model (generated after training)
├── hand_landmarker.task          # MediaPipe model (~8 MB, auto-downloaded on first run)
└── README.md


Dataset & Model Summary

Metric

Details

Dataset Type

Self-collected via laptop webcam (isl_data.csv)

Total Samples

2,000 (100 samples per class, balanced)

Classes (20)

A–M, O, P, HELLO, NO, PLEASE, THANKS, YES

Features

126 normalized floats (f0–f62 Left hand, f63–f125 Right hand) + 1 label column

Data Cleaning

Empty frames (None) skipped; incomplete rows ignored; single-hand signs zero-padded

Train / Test Split

80% Training (1,600) / 20% Testing (400), stratified (random_state=42)

Algorithm

RandomForestClassifier (n_estimators=200, random_state=42)

Test Accuracy

98.25% (393 / 400 correct)

Installation

Make sure you have Python 3.9+ installed (tested on Python 3.14 on Windows with VS Code).

git clone <your-repo-url>
cd isl_minor_project
python -m pip install -r requirements.txt


For offline Text-to-Speech (used in scripts 4 and 5), install pyttsx3:

python -m pip install pyttsx3


Windows tip: If python is not recognized in your terminal, replace python with py (for example, py -m pip install -r requirements.txt).

How to Run

1. Collect Your Own Sign Data

python 1_collect_data.py


On the first run, hand_landmarker.task (~8 MB) downloads automatically.

Controls: S = Start recording (100 samples per sign) | N = Skip sign | Q = Quit (auto-saves progress).

To quickly record or re-record only HELLO, YES, NO, THANKS, PLEASE and auto-retrain the model, run python add_words.py.

2. Train the Model

python 2_train_model.py


Prints test accuracy and a per-class classification report, then saves the trained model to isl_model.pkl.

3. Run Live ISL-to-Text Demos

Basic Live Demo:

python 3_live_predict.py


Controls: Space = Space | B = Backspace | C = Clear | Q = Quit

Hands-Free Communicator (with Offline Voice):

python 4_handsfree_communicator.py


Gesture

Action

A–M, O, P, HELLO

Type letter / word

PLEASE

Add Space

NO

Backspace (delete last character)

YES

Speak sentence aloud (pyttsx3)

THANKS

Save conversation to isl_transcript.txt

Spatial Memory ISL Communicator (Unique Feature):

python 5_spatial_memory_isl.py


Sign any letters or word so it appears in the text bar.

Move your hand to a spot in the air and make the PLEASE sign (or press P) to pin that word in spatial memory.

Seconds later, point your index finger at that empty air spot to recall the saved word automatically and hear it spoken aloud.

Extra keys: V = Toggle invisible air overlay | R = Reset anchors | C = Clear text | Q = Quit.

How the ML Pipeline Works

Frame Capture: OpenCV reads live webcam frames and flips them horizontally for a natural mirror view.

Landmark Extraction (hand_utils.py): Google MediaPipe Hand Landmarker detects up to 2 hands and outputs 21 (x, y, z) keypoints per hand.

Normalization & Padding: Each hand's coordinates are centered on the wrist (landmark 0) and scaled by the maximum distance from the wrist, then packed into a fixed 126-element vector.

Classification (2_train_model.py): A 200-tree Random Forest Classifier predicts class probabilities for the current frame.

Smoothing & Spatial Layer: A 10-frame majority vote buffer removes noisy flicker, while 5_spatial_memory_isl.py adds finger-joint geometry and Euclidean distance matching (math.hypot) to detect pointing recall at saved air anchors.

Future Scope

Expand the dataset to all 26 English alphabets, numbers 0–9, and 100+ daily ISL words.

Add an LSTM / GRU sequence model to recognize continuous dynamic motion signs.

Include multi-signer data and mirrored augmentation to improve generalization for left-handed and unseen users.

Integrate facial expression (non-manual signal) tracking using MediaPipe Holistic.

References

Google AI Edge — MediaPipe Hand Landmarker

Scikit-learn Documentation

OpenCV Documentation

ISLRTC Indian Sign Language Alphabet Reference

License

This project is created for educational and academic purposes (Project-Based Learning / Minor Project).
