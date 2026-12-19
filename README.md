# FashionVision — Fashion-MNIST Image Classification using CNN

An end-to-end deep learning project that classifies grayscale fashion images into
10 categories with a residual Convolutional Neural Network. Built with TensorFlow,
Keras, NumPy, scikit-learn, Matplotlib and Streamlit.

## What it does

- Downloads the original Fashion-MNIST dataset through Keras.
- Splits the training set into 54,000 training and 6,000 validation images,
  preserving class proportions. Evaluates on the separate 10,000-image test set.
- Uses a custom CNN with residual connections, batch normalization, max pooling,
  data augmentation, spatial dropout and global average pooling.
- Retains the best validation checkpoint using early stopping and model checkpointing.
- Exports accuracy, top-3 accuracy, macro precision/recall/F1, a classification
  report, confusion matrix, calibration error and highest-confidence mistakes.
- Includes a Streamlit app for uploaded images and test samples, top-3 predictions,
  all 10 probabilities, Grad-CAM explanations and evaluation diagnostics.

## Dataset

Fashion-MNIST by Zalando Research: 70,000 grayscale images (28 × 28), 10 labels:

| ID | Class | ID | Class |
|---:|---|---:|---|
| 0 | T-shirt/top | 5 | Sandal |
| 1 | Trouser | 6 | Shirt |
| 2 | Pullover | 7 | Sneaker |
| 3 | Dress | 8 | Bag |
| 4 | Coat | 9 | Ankle boot |

Original dataset: https://github.com/zalandoresearch/fashion-mnist

The dataset is automatically downloaded the first time you run training or select
a test example, so the first run needs internet access. No dataset files or model
weights are bundled. Do not report an accuracy until you actually train and evaluate.

## Quick start (recommended: Python 3.11)

Open the extracted project folder in VS Code, then open its terminal.

**Windows PowerShell**

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe train.py
.venv\Scripts\python.exe -m streamlit run app.py
```

Using the virtual environment's Python directly avoids PowerShell activation errors.

**macOS / Linux**

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python train.py
streamlit run app.py
```

If you have Python 3.10 or 3.12 instead, use that Python interpreter to create the
virtual environment. Training is supported on CPU; a compatible GPU is optional.
CPU training may take a substantial amount of time. First-run dependency install
requires internet access.

### Google Colab / Jupyter

Open `Fashion_MNIST_CNN.ipynb` in Google Colab (File → Upload notebook). In Colab,
choose Runtime → Change runtime type → GPU if available. Run all cells to train,
evaluate, visualize Grad-CAM, and download the real artifacts. The notebook is
self-contained; you do not need to upload the Python modules to run it.

To launch the local dashboard from a Colab-trained checkpoint, download and extract
the generated artifacts archive into this repository's `artifacts/` folder
(the checkpoint must be exactly `artifacts/fashion_cnn.keras`).

### Fast development check

This is a quick test, not a benchmark:

```bash
python train.py --epochs 1 --limit-train 1000 --limit-test 200 --output artifacts_smoke
```

Keep smoke results separate from the normal `artifacts/` directory.

### Single-image inference

```bash
python predict.py path/to/garment.png
```

Use one centered item on a plain background; the app has an automatic foreground
inversion option. Ordinary fashion photos may be out of distribution.

## Architecture

```mermaid
flowchart TD
    A["28 × 28 × 1 grayscale"] --> B["Training-only augmentation"]
    B --> C["Conv 32 + BN + ReLU"]
    C --> D["Residual block 32 + pooling + spatial dropout"]
    D --> E["Residual block 64 + pooling + spatial dropout"]
    E --> F["Residual block 128 + conv + BN + ReLU"]
    F --> G["Global average pooling"]
    G --> H["Dense 128 + dropout"]
    H --> I["Dense 10 logits + softmax"]
```

Skip connections preserve information and improve gradient flow. Batch normalization
and data augmentation help regularize learning. Global average pooling reduces
the parameter count relative to a large flattened dense head. Grad-CAM takes class
logit gradients with respect to the last feature map.

## Outputs after training

| File | Purpose |
|---|---|
| `fashion_cnn.keras` | Best-validation model checkpoint |
| `training_log.csv` | Recorded training history by epoch |
| `metrics.json` | Measured held-out test results and run configuration |
| `classification_report.csv` | Class-level precision, recall, F1 and support |
| `training_curves.png` | Accuracy and loss vs. epoch |
| `confusion_matrix.png` | Actual-vs-predicted class counts |
| `per_class_f1.png` | Class-specific F1 comparison |
| `calibration.png` | Reliability diagram and expected calibration error |
| `errors.png` | Most confident misclassifications, when present |
| `model_summary.txt` | Keras architecture and parameter counts |

## Tests

```bash
python -m unittest discover -s tests -v
```

The tests cover normalization, image formatting, inversion, evaluation exports,
CNN output shape, Grad-CAM, a synthetic training step and checkpoint reload.
Model-specific tests are skipped if TensorFlow is unavailable.

## Repository structure

```
Fashion-MNIST-CNN/
├── app.py                    # Streamlit application
├── train.py                  # Command-line training pipeline
├── predict.py                # Single-image CLI prediction
├── Fashion_MNIST_CNN.ipynb    # Self-contained notebook
├── fashion_cnn/
│   ├── data.py               # Splitting and image preprocessing
│   ├── model.py              # Residual CNN, callbacks and Grad-CAM
│   └── metrics.py            # Evaluation and plots
├── tests/
├── artifacts/                # Generated files, initially empty
├── .streamlit/config.toml
├── .github/workflows/tests.yml
├── requirements.txt
└── README.md
```

## Upload to an existing empty GitHub repository

Run from this project folder, after replacing the URL with your own repo URL:

```bash
git init
git add .
git commit -m "Add Fashion-MNIST CNN classification project"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/YOUR-REPOSITORY.git
git push -u origin main
```

If the repository already has commits, clone it first and copy these project files
into the clone before committing. Generated weights and training outputs are
ignored by default to keep the repository small and avoid committing temporary
or smoke results. If sharing weights, use an appropriate release or storage link.

## Limitations and honest reporting

- The dataset is low-resolution and differs from ordinary real-world images.
- Accuracy depends on the random seed, training hardware and software versions.
- The test set is for final evaluation, not choosing hyperparameters.
- Softmax confidence is not a guarantee of correctness; ECE is an estimate and
  Grad-CAM is not a causal explanation.
- This package is a reconstructed and expanded version of a Fashion-MNIST CNN
  project; it does not contain the original lost model or its original results.
