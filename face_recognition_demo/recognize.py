"""Identify the person in a single face image file using the trained model.

Usage: python recognize.py <path-to-face-image>
"""
import sys
from pathlib import Path

import joblib
import numpy as np
from PIL import Image

MODEL_PATH = Path(__file__).parent / "model" / "face_recognizer.joblib"


def main():
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python recognize.py <path-to-face-image>")
    if not MODEL_PATH.exists():
        raise SystemExit("No trained model found — run `python train.py` first.")

    bundle = joblib.load(MODEL_PATH)
    scaler, pca, clf = bundle["scaler"], bundle["pca"], bundle["clf"]
    target_names = bundle["target_names"]
    h, w = bundle["image_shape"]

    image_path = Path(sys.argv[1])
    img = Image.open(image_path).convert("L").resize((w, h))
    x = np.asarray(img, dtype=np.float64).reshape(1, -1)

    x_pca = pca.transform(scaler.transform(x))
    pred = clf.predict(x_pca)[0]

    print(f"Predicted identity: {target_names[pred]}")

    if hasattr(clf, "decision_function"):
        scores = clf.decision_function(x_pca)[0]
        ranked = np.argsort(scores)[::-1][:3]
        print("Top 3 candidates:")
        for i in ranked:
            print(f"  {target_names[i]}  (score: {scores[i]:.2f})")


if __name__ == "__main__":
    main()
