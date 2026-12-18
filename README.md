# Unsupervised Visual Anomaly Detection for Carpet Surfaces

An unsupervised deep learning system for detecting manufacturing defects in carpet textures using feature-space reconstruction and an interactive Streamlit web interface for real-time image inspection.

## Project Overview

This project combines a **PyTorch** feature-extraction and experimentation pipeline (developed on Google Colab with a T4 GPU) with a **Streamlit** application (`app (1).py`) for inference. The system reconstructs normal carpet surface representations and flags anomalies when the Mean Squared Error (MSE) reconstruction score exceeds a configurable threshold (`THRESHOLD = 0.5`).

## Features

- **Multi-Model Support**
  - **FeatCAE:** Feature-space Convolutional Autoencoder loaded via `torch.load` (`feat_cae.FeatCAE`).
  - **ResNetFeatureExtractorAutoencoder:** 5-stage strided `Conv2d` / `ConvTranspose2d` autoencoder architecture.
- **Deep Feature Extraction**
  - **Inference Pipeline (`app (1).py`):** Uses **EfficientNet-B4** (`FeatureExtractorWithProjection`) on `380×380` ImageNet-normalized images, projecting `1792` channels down to `1536` via a `1×1` convolution.
  - **Experimentation Notebook:** Uses **ResNet-50** forward hooks on `layer2[-1]` (`[1, 512, 28, 28]`) and `layer3[-1]` (`[1, 1024, 14, 14]`), combined via `AvgPool2d` and `AdaptiveAvgPool2d` into `[1, 1536, 28, 28]` patch feature tensors.
- **Interactive Web UI:** Upload `.jpg`, `.jpeg`, or `.png` carpet images in Streamlit to compute reconstruction MSE and classify samples as normal or anomalous.

## Dataset Structure

The notebook loads images using `torchvision.datasets.ImageFolder` from a `carpet` directory (consistent with the MVTec AD `carpet` layout):

```text
carpet/
├── train/
│   └── good/                # Normal carpet images (80/20 train/test split, 224×224, batch_size=16)
└── test/
    └── color/
        └── 000.png          # Example defective carpet sample for verification
```

## Tech Stack

- **Language:** Python
- **Deep Learning:** PyTorch, Torchvision (`ResNet-50`, `EfficientNet-B4`)
- **Web Interface:** Streamlit
- **Environment:** Google Colab (T4 GPU), Google Drive

## Installation & Usage

1. **Install dependencies:**
   ```bash
   pip install torch torchvision streamlit pillow
   ```

2. **Run the Streamlit application:**
   ```bash
   streamlit run "app (1).py"
   ```

3. **Inspect an image:**
   Upload a carpet image (`.jpg`, `.jpeg`, or `.png`), select your model checkpoint, and view the computed anomaly score and classification.

## Notes

- **Backbone & Resolution Alignment:** Ensure the saved model checkpoint matches the feature extractor used at inference. The experimentation notebook extracts `224×224` ResNet-50 patch features without ImageNet normalization, whereas `app (1).py` extracts `380×380` ImageNet-normalized EfficientNet-B4 features.
- **Threshold Calibration:** The default `THRESHOLD = 0.5` is hardcoded and should be calibrated on a validation set of normal and defective carpet samples.
