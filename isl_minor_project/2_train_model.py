"""
Step 2: Train Random Forest Classifier on ISL Landmark Dataset
Always reads isl_data.csv and saves isl_model.pkl in the same folder as this script.
"""

import csv
import os
import pickle
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_FILE = os.path.join(BASE_DIR, "isl_data.csv")
MODEL_FILE = os.path.join(BASE_DIR, "isl_model.pkl")


def load_dataset(path):
    X, y = [], []
    with open(path, "r", newline="") as f:
        reader = csv.reader(f)
        next(reader, None)
        for row in reader:
            if len(row) != 127:
                continue
            y.append(row[0])
            X.append([float(v) for v in row[1:]])
    return np.array(X, dtype=np.float32), np.array(y)


def main():
    if not os.path.exists(DATA_FILE):
        print(f"Error: '{DATA_FILE}' nahi mili. Pehle 1_collect_data.py chalao.")
        return

    X, y = load_dataset(DATA_FILE)
    unique_classes = sorted(set(y))
    print(f"Loaded {len(X)} samples across {len(unique_classes)} classes: {unique_classes}")

    if len(unique_classes) < 2:
        print("Error: Kam se kam 2 alag signs record karo.")
        return

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\nTest Accuracy: {acc * 100:.2f}%\n")
    print("Classification Report:")
    print(classification_report(y_test, y_pred))

    with open(MODEL_FILE, "wb") as f:
        pickle.dump({"model": model, "classes": unique_classes}, f)

    print("Model saved successfully to:", MODEL_FILE)


if __name__ == "__main__":
    main()