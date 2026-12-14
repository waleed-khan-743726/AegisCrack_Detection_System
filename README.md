# Concrete Crack Detection & Analysis System
### End-to-End Computer Vision | Deep Learning | Model Deployment | Infrastructure Inspection | Neural Network 

An offline machine learning application for detecting, segmenting, and analyzing concrete cracks from real-world images.

The system combines a trained semantic segmentation model with a geometry-based measurement engine to identify cracks, estimate their physical dimensions, classify their severity, and generate inspection reports.

Built as an end-to-end ML engineering project, covering dataset preparation, model experimentation, training, evaluation, inference optimization, backend development, and local deployment.

---

## 1. Problem Statement

Concrete structures such as bridges, buildings, roads, retaining walls, and industrial facilities require regular inspection to identify deterioration and potential structural risks.

Traditional crack inspection often depends on manual visual assessment and physical measurement. This process can be time-consuming, subjective, and difficult to scale across large infrastructure assets.

The objective of this project was to develop a computer vision system that assists in:

- Detecting cracks from concrete surface images
- Producing pixel-level crack segmentation masks
- Estimating crack length and width
- Categorizing cracks according to configurable severity thresholds
- Generating structured inspection reports
- Supporting offline inspection workflows without cloud dependency

The system is intended as an inspection-support tool. It does not replace professional structural assessment or determine the structural safety of a building or infrastructure asset.

---

## 2. Project Overview

| Component | Implementation |

| Learning paradigm | Supervised learning |
| Task | Semantic image segmentation |
| Dataset | CrackSeg9k + DeepCrack |
| Training samples | Approximately 9,696 image-mask pairs |
| Architecture | U-Net |
| Encoder | ResNet34 |
| Loss | Dice-based loss |
| Training environment | Google Colab GPU |
| Deployment format | ONNX |
| Inference runtime | ONNX Runtime |
| Backend | FastAPI |
| Frontend | React, TypeScript, Tailwind CSS |
| Measurement | Skeletonization + distance transform |
| Deployment | Local, offline-capable application |

---

## 3. Dataset and Data Preparation

The model was trained using approximately 9,696 image-mask pairs collected from CrackSeg9k and DeepCrack.

Each training sample consists of:

- A concrete surface image
- A corresponding pixel-level crack mask

The segmentation masks provide supervision by identifying which pixels belong to cracks and which belong to the background.

### Data preparation pipeline

1. Dataset acquisition and source verification
2. Image-mask pairing
3. Dataset manifest construction
4. Image and mask validation
5. Consistent resizing and preprocessing
6. Training-time augmentation
7. Dataset partitioning
8. Model training and validation

Images and their corresponding masks are processed together to preserve spatial alignment.

The preprocessing pipeline includes illumination-related enhancement and CLAHE experimentation to improve crack visibility under varying image conditions.

Data augmentation was investigated as part of the training pipeline to improve robustness to variations in image appearance.

Dataset preparation and training configuration are documented in the repository.

---

## 4. Model Architecture

### U-Net with ResNet34 Encoder

The selected architecture is a U-Net semantic segmentation model with a ResNet34 encoder.

U-Net was selected because crack detection requires spatially precise predictions. Thin cracks may occupy only a small fraction of an image, making localization and preservation of fine structures particularly important.

The ResNet34 encoder extracts progressively higher-level image features, while the decoder reconstructs a spatially detailed segmentation map.

Skip connections preserve spatial information between encoder and decoder stages, helping the model recover fine crack structures.

### Model output

For an input concrete image, the model produces a pixel-level crack prediction.

The predicted segmentation is subsequently processed to generate a binary crack mask for geometric analysis.

### Loss function

A Dice-based loss was used to optimize segmentation quality.

Dice-based objectives are useful for segmentation problems where the foreground occupies a relatively small portion of the image.

The final architecture, loss configuration, and training settings are recorded in:

- `docs/model_architecture.md`
- `config/training_config.json`

---

## 5. Model Experimentation

The final model configuration was selected through empirical experimentation rather than relying solely on a predefined architecture.

The experiments considered variations in:

- Model architecture
- Loss configuration
- Image preprocessing
- Data augmentation

The objective was to identify a configuration that provided a practical balance between segmentation quality and deployment requirements.

The selected model was evaluated using held-out test data.

Detailed experimental information is available in:

`docs/model_architecture.md`

---

## 6. Model Evaluation

The model was evaluated using segmentation metrics rather than classification accuracy alone.

### Reported held-out test results

| Metric | Result |
|---|---:|
| Test Dice coefficient | 0.785 |
| Test Intersection over Union | 0.646 |
| Hairline-crack Dice | 0.815 |

### Dice coefficient

The Dice coefficient measures overlap between the predicted crack mask and the ground-truth mask.

### Intersection over Union

IoU measures the intersection between predicted and ground-truth crack regions relative to their union.

### Hairline-crack evaluation

Hairline cracks are particularly challenging because they are narrow and occupy relatively few pixels.

The reported hairline-crack Dice score provides a more focused view of segmentation performance on this subset.

These metrics represent segmentation quality, not the accuracy of physical crack-width measurements.

---

## 7. Crack Measurement Engine

The project extends beyond segmentation by converting predicted crack masks into geometric measurements.

The measurement engine uses image-processing techniques to estimate crack properties.

### Measurement pipeline

1. Receive the predicted crack mask
2. Apply mask post-processing
3. Extract crack structures
4. Perform skeletonization
5. Estimate crack length
6. Apply distance-transform-based width estimation
7. Calculate geometric statistics
8. Convert pixel measurements into physical units when calibrated

### Supported measurements

- Crack length
- Average crack width
- Maximum crack width
- Crack count
- Crack density
- Crack coverage percentage
- Branching characteristics
- Crack orientation

### Calibration

The system supports pixel-to-millimeter calibration using user-provided physical dimensions.

When calibration is available, the measurement engine converts pixel distances into estimated physical dimensions.

Without calibration, the system uses a documented pixel-based measurement fallback.

The measurement implementation was tested against synthetic shapes with known geometry to verify the underlying measurement calculations.

This separates segmentation performance from the accuracy of the geometric measurement process.

---

## 8. Crack Classification

The system categorizes detected cracks into configurable classes:

- Microcrack
- Hairline
- Fine
- Macro

Classification is based on configurable width thresholds.

The thresholds are defined in:

`config/classification_thresholds.yaml`

When physical calibration is available, classification can use estimated crack widths in millimeters.

Otherwise, the documented pixel-based fallback is used.

These categories provide an inspection-oriented description of crack dimensions. They should not be interpreted as a definitive structural safety rating.

---

## 9. Application Architecture

The application follows a modular architecture separating model inference, measurement logic, API services, and user interface.

### Backend

Implemented using FastAPI.

Responsibilities include:

- Model loading and inference
- Image preprocessing
- Segmentation post-processing
- Crack measurement
- Crack classification
- Calibration management
- Report generation
- REST API endpoints

### Frontend

Implemented using React, TypeScript, and Tailwind CSS.

Responsibilities include:

- Image upload
- Inspection workflow
- Segmentation visualization
- Measurement presentation
- Calibration interface
- Report generation and export

### Inference deployment

The trained model is exported to ONNX and executed using ONNX Runtime.

This allows the application to perform inference locally using CPU resources without requiring a dedicated GPU.

The trained model weights are not committed to the repository because of their size. The training notebook and documentation describe how to generate and place the required model artifacts.

---

## 10. Offline Deployment

The application is designed for offline operation after the environment and model have been configured.

The local workflow is:

1. Load a concrete surface image
2. Run the trained segmentation model
3. Generate the crack mask
4. Calculate geometric measurements
5. Apply calibration
6. Classify detected cracks
7. Generate inspection outputs

No cloud inference service is required for the local analysis workflow.

This makes the system suitable for environments where internet connectivity, cloud access, or external data transmission may be restricted.

---

## 11. Reports and Visualization

The application supports inspection output generation in multiple formats:

- CSV
- Excel
- PDF with embedded images
- High-resolution PNG visualization

The reports include relevant segmentation and measurement outputs to support inspection documentation.

---

## 12. Testing and Validation

The project includes unit and integration tests covering important components of the application.

### Unit tests

Tests cover:

- Preprocessing
- Data augmentation
- Dataset manifest and loading
- Segmentation post-processing
- Measurement calculations
- Classification logic
- Report generation

### Measurement validation

Geometric measurement functions are tested against synthetic shapes with known dimensions.

This helps identify errors in length and width estimation independently of model predictions.

### Integration tests

Integration tests exercise the inference pipeline and REST API using the trained model and real images.

Run the test suite:

```bash
python -m pytest tests/ -q
```

---

## 13. Project Structure

```text
backend/
    FastAPI application
    Inference and measurement services
    Classification and reports

frontend/
    React and TypeScript dashboard

training/
    Dataset preparation scripts
    Colab training notebook

utils/
    Preprocessing and augmentation
    Dataset utilities

datasets/
    Dataset files and manifest

models/
    Trained model artifacts

config/
    Training configuration
    Classification thresholds

tests/
    Unit and integration tests

docs/
    Training and installation guides
    Architecture documentation
    Dataset documentation

reports/
    Sample inspection outputs
```

---

## 14. Technology Stack

**Machine Learning**
- Python
- PyTorch
- U-Net
- ResNet34
- Semantic segmentation
- Dice-based loss

**Computer Vision**
- OpenCV
- Image preprocessing
- CLAHE
- Skeletonization
- Distance transform

**Deployment**
- ONNX
- ONNX Runtime
- FastAPI

**Frontend**
- React
- TypeScript
- Tailwind CSS

**Testing**
- Pytest

---

## 15. Limitations

The system has several limitations that should be considered during practical use.

- Segmentation performance depends on image quality and the distribution of training data.
- Very low-contrast cracks may be difficult to detect.
- Physical measurements depend on correct calibration.
- Pixel-level segmentation errors can affect estimated crack dimensions.
- Crack width categories are configurable and do not independently establish structural safety.
- The system is intended to support inspection, not replace qualified engineering judgment.

---

## 16. Future Improvements

Potential future work includes:

- Expanding the dataset with more diverse concrete surfaces
- Improving generalization across lighting and camera conditions
- Evaluating additional segmentation architectures
- Developing uncertainty estimation for crack predictions
- Improving measurement validation against physical reference measurements
- Supporting video-based crack inspection
- Investigating active learning for efficient annotation
- Exploring reinforcement learning for a separate sequential inspection or robotic navigation task

---

## 17. Learning Paradigm

This project uses **supervised deep learning**, specifically semantic image segmentation.

The model learns from labeled image-mask pairs and optimizes a segmentation loss.

It is not a reinforcement learning agent: the training process does not involve an environment, reward-driven interaction, policy learning, or sequential decision-making.

The project demonstrates practical experience in dataset engineering, model experimentation, evaluation, deployment, and the integration of machine learning into a complete software system.

---

## 18. Documentation

- `docs/installation_guide.md` — Local setup
- `docs/training_guide.md` — Training workflow
- `docs/datasets.md` — Dataset research and preparation
- `docs/model_architecture.md` — Model and experimentation
- `docs/user_guide.md` — Application usage
- `docs/architecture.md` — System design and data flow

---

## Author

**Muhammad Waleed**

Machine Learning | Computer Vision | Data Science

GitHub: https://github.com/waleed-khan-743726
