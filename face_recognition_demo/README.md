# Face Recognition Demo (Eigenfaces + SVM)

Self-contained demo, unrelated to the crack-detection project in the parent
directory. Classic eigenfaces pipeline: PCA for dimensionality reduction over
face pixels, then an RBF-kernel SVM classifier, trained on the LFW ("Labeled
Faces in the Wild") dataset — people with at least 70 photos each.

## Setup

Uses the parent project's `.venv` (already has numpy/scipy/matplotlib/pillow);
just add the two extra packages:

```bash
cd face_recognition_demo
..\.venv\Scripts\pip install -r requirements.txt
```

## Run

```bash
# 1. Train (downloads the LFW dataset into ./data on first run, ~230MB;
#    trains PCA + grid-searches an SVM — a few minutes on CPU)
..\.venv\Scripts\python train.py

# 2. Evaluate on held-out test images, saves a labeled gallery image
..\.venv\Scripts\python evaluate.py
# -> outputs/predictions.png

# 3. Recognize a single arbitrary face image
..\.venv\Scripts\python recognize.py path\to\some_face.jpg
```

## Files

- `train.py` — loads LFW, fits PCA (eigenfaces) + SVM, prints a classification
  report, saves the trained pipeline to `model/face_recognizer.joblib`.
- `evaluate.py` — reproduces the same train/test split, reports accuracy, and
  saves a 12-image prediction gallery (green = correct, red = wrong) to
  `outputs/predictions.png`.
- `recognize.py` — runs the trained model on any single image file you point
  it at and prints the predicted identity + top-3 candidates.

`data/`, `model/`, and `outputs/` are gitignored (large/generated).
