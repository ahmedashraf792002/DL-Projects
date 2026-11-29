# Medical Image Segmentation with DeepLabV3

> Segment medical images with a pretrained DeepLabV3-ResNet50 in PyTorch.

## Overview

Fine-tunes `deeplabv3_resnet50` (torchvision) and uses `medigan` to generate synthetic medical data. Training uses early stopping, a learning-rate scheduler and best-model saving.

## Goal

Segment structures in medical images with a modern segmentation model.

## Data

Synthetic data from `medigan` generators.

## Approach

- Generate data with medigan.
- Fine-tune DeepLabV3-ResNet50.
- Track train and validation loss and save the best model.

## Results

Best validation loss logged is about 0.075.

## Tech stack

Python, PyTorch, torchvision, medigan

## Files

- `medical-image-segmentation-pro-deeplabv3-torch.ipynb`

## How to run

Open the notebook in Kaggle, Google Colab or Jupyter and run the cells from top to bottom. Install the libraries listed above (`pip install ...`). Datasets are not stored in this repo; download them from the source named in the Data section and update the paths in the first cells. A GPU is recommended.

---

Part of [DL-Projects](https://github.com/ahmedashraf792002/DL-Projects) by Ahmed Ashraf.
