"""Run the trained model on held-out LFW test images and save a labeled prediction gallery."""
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.datasets import fetch_lfw_people
from sklearn.model_selection import train_test_split

DATA_HOME = Path(__file__).parent / "data"
MODEL_PATH = Path(__file__).parent / "model" / "face_recognizer.joblib"
OUTPUT_DIR = Path(__file__).parent / "outputs"
RANDOM_STATE = 42


def main():
    if not MODEL_PATH.exists():
        raise SystemExit("No trained model found — run `python train.py` first.")
    OUTPUT_DIR.mkdir(exist_ok=True)

    bundle = joblib.load(MODEL_PATH)
    scaler, pca, clf = bundle["scaler"], bundle["pca"], bundle["clf"]
    target_names = bundle["target_names"]
    h, w = bundle["image_shape"]

    lfw = fetch_lfw_people(data_home=DATA_HOME, min_faces_per_person=70, resize=0.4)
    X, y = lfw.data, lfw.target
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )

    X_test_pca = pca.transform(scaler.transform(X_test))
    y_pred = clf.predict(X_test_pca)
    accuracy = (y_pred == y_test).mean()
    print(f"Test accuracy: {accuracy:.3f} ({len(y_test)} test images)")

    n_show = 12
    idx = np.random.RandomState(0).choice(len(X_test), size=n_show, replace=False)

    fig, axes = plt.subplots(3, 4, figsize=(10, 8))
    for ax, i in zip(axes.ravel(), idx):
        ax.imshow(X_test[i].reshape(h, w), cmap="gray")
        pred_name = target_names[y_pred[i]].split()[-1]
        true_name = target_names[y_test[i]].split()[-1]
        color = "green" if y_pred[i] == y_test[i] else "red"
        ax.set_title(f"pred: {pred_name}\ntrue: {true_name}", color=color, fontsize=9)
        ax.axis("off")
    fig.tight_layout()
    out_path = OUTPUT_DIR / "predictions.png"
    fig.savefig(out_path, dpi=150)
    print(f"Saved prediction gallery to {out_path}")


if __name__ == "__main__":
    main()
