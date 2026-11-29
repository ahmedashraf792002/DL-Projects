# CT Heart Segmentation with U-Net

> Segment the heart in CT slices.

## Overview

A U-Net (256x256 input) with Albumentations augmentation and the `segmentation_models` package.

## Goal

Produce pixel-level heart masks from CT scans.

## Data

CT Heart Segmentation dataset (Kaggle).

## Approach

- Augment images with Albumentations.
- Build a U-Net and train it with checkpoints.
- Measure IoU and loss on test data.

## Results

Test loss is about 0.105.

## Tech stack

Python, TensorFlow/Keras, NumPy, Pandas, Matplotlib, scikit-learn, Albumentations, segmentation_models, OpenCV

## Files

- `ct-heart-segmentation-using-u-net.ipynb`

## How to run

Open the notebook in Kaggle, Google Colab or Jupyter and run the cells from top to bottom. Install the libraries listed above (`pip install ...`). Datasets are not stored in this repo; download them from the source named in the Data section and update the paths in the first cells. A GPU is recommended.

---

Part of [DL-Projects](https://github.com/ahmedashraf792002/DL-Projects) by Ahmed Ashraf.
