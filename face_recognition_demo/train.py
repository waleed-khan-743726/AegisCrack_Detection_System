"""Train an eigenfaces (PCA) + SVM face-recognition classifier on the LFW dataset."""
import time
from pathlib import Path

import joblib
from sklearn.datasets import fetch_lfw_people
from sklearn.decomposition import PCA
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

DATA_HOME = Path(__file__).parent / "data"
MODEL_DIR = Path(__file__).parent / "model"
MODEL_DIR.mkdir(exist_ok=True)

N_COMPONENTS = 150
RANDOM_STATE = 42


def main():
    print("Loading LFW dataset (downloads to ./data on first run if incomplete)...")
    lfw = fetch_lfw_people(
        data_home=DATA_HOME, min_faces_per_person=70, resize=0.4, download_if_missing=True
    )
    n_samples, h, w = lfw.images.shape
    X, y = lfw.data, lfw.target
    target_names = lfw.target_names
    n_classes = target_names.shape[0]
    print(f"Dataset: {n_samples} images, {X.shape[1]} pixels/image, {n_classes} people")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, stratify=y, random_state=RANDOM_STATE
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    print(f"Extracting top {N_COMPONENTS} eigenfaces from {X_train.shape[0]} training faces...")
    t0 = time.time()
    pca = PCA(n_components=N_COMPONENTS, svd_solver="randomized", whiten=True, random_state=RANDOM_STATE)
    pca.fit(X_train)
    print(f"  done in {time.time() - t0:.1f}s")

    X_train_pca = pca.transform(X_train)
    X_test_pca = pca.transform(X_test)

    print("Fitting SVM classifier via grid search (this is the slow step)...")
    t0 = time.time()
    param_grid = {
        "C": [1e3, 5e3, 1e4, 5e4, 1e5],
        "gamma": [1e-4, 5e-4, 1e-3, 5e-3, 1e-2],
    }
    clf = GridSearchCV(SVC(kernel="rbf", class_weight="balanced"), param_grid, n_jobs=-1)
    clf.fit(X_train_pca, y_train)
    print(f"  done in {time.time() - t0:.1f}s")
    print(f"Best estimator: {clf.best_estimator_}")

    y_pred = clf.predict(X_test_pca)
    print("\nClassification report:")
    print(classification_report(y_test, y_pred, target_names=target_names))
    print("Confusion matrix:")
    print(confusion_matrix(y_test, y_pred, labels=range(n_classes)))

    joblib.dump(
        {
            "scaler": scaler,
            "pca": pca,
            "clf": clf.best_estimator_,
            "target_names": target_names,
            "image_shape": (h, w),
        },
        MODEL_DIR / "face_recognizer.joblib",
    )
    print(f"\nModel saved to {MODEL_DIR / 'face_recognizer.joblib'}")


if __name__ == "__main__":
    main()
