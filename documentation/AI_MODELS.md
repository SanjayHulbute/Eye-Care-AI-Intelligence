
# AI Models Documentation
## Eye Care AI Intelligence

### 1. Introduction

The project explores deep learning techniques for
Optical Coherence Tomography (OCT) image classification.

Three model architectures are included:

1. Convolutional Neural Network (CNN)
2. MobileNet
3. MobileNetV2

The models are trained and evaluated through separate
Python scripts.

### 2. OCT Image Classification

OCT is a medical imaging technique that produces
cross-sectional images of retinal structures.

The project uses OCT images as input for automated
image classification experiments.

The exact disease labels and number of classes must
match the dataset and model output configuration.

### 3. CNN Model

A Convolutional Neural Network extracts visual features
from OCT images through convolutional and pooling operations.

Main operations:

- Image input.
- Convolution.
- Activation functions.
- Pooling.
- Feature extraction.
- Classification.
- Prediction output.

Project implementation:

src/train_oct_cnn.py

### 4. MobileNet Model

MobileNet is a lightweight convolutional neural network
architecture designed for computational efficiency.

It uses depthwise separable convolutions to reduce
computational requirements compared with conventional
convolution operations.

Project implementation:

src/train_oct_mobilenet.py

Evaluation:

src/evaluate_oct_mobilenet.py

### 5. MobileNetV2 Model

MobileNetV2 introduces inverted residual blocks and
linear bottlenecks.

It provides an efficient architecture for image
classification tasks.

Project implementation:

src/train_oct_mobilenet_v2.py

Evaluation:

src/evaluate_oct_mobilenet_v2.py

### 6. Model Evaluation

The project includes separate model evaluation scripts.

Evaluation should consider:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.
- Per-class performance.

These metrics should be calculated using an independent
test dataset where possible.

Do not report performance values until they have been
measured and verified.

### 7. Explainable AI Using Grad-CAM

Grad-CAM (Gradient-weighted Class Activation Mapping)
is used to visualize image regions associated with
a model's prediction.

Project implementation:

src/gradcam_oct.py

Grad-CAM can help users and researchers inspect
which regions influence a model's output.

A heatmap is not proof that the model has learned
clinically meaningful features.

### 8. Prediction Auditing

The project includes:

src/audit_oct_predictions.py

This script is intended for prediction auditing.

Its exact checks and reporting functionality should
be understood from the source implementation.

### 9. Additional Model Components

The repository also includes:

- src/train_patient_model.py
- src/train_device_model.py
- src/generate_synthetic_data.py
- src/inspect_models.py
- src/prepare_oct_subset.py

These scripts support additional model training,
synthetic data generation, model inspection,
and OCT dataset preparation.

### 10. Model Development Workflow

1. Prepare the dataset.
2. Inspect the dataset.
3. Preprocess images.
4. Train the selected architecture.
5. Evaluate the trained model.
6. Compare model performance.
7. Generate Grad-CAM visualizations.
8. Audit prediction behavior.
9. Integrate the selected model into the application.

### 11. Important Model Considerations

- Avoid training and testing data leakage.
- Maintain patient-level separation where appropriate.
- Validate preprocessing consistency.
- Check class imbalance.
- Evaluate performance for every disease class.
- Validate on independent datasets.
- Do not interpret confidence scores as diagnostic certainty.

### 12. Conclusion

CNN, MobileNet, and MobileNetV2 provide different
architectural approaches for exploring OCT image
classification.

Their suitability should be determined by measured
performance, robustness, and appropriate validation.
