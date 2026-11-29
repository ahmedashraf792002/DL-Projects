# Retina Blood Vessel Segmentation with U-Net

> Segment blood vessels in retina images.

## Overview

A U-Net with Albumentations augmentation for retinal blood vessel segmentation.

## Goal

Produce vessel masks from retina photos.

## Data

Retina Blood Vessel dataset (Kaggle).

## Approach

- Augment images with Albumentations.
- Build and train a U-Net with checkpoints.
- Evaluate with accuracy and mean IoU.

## Tech stack

Python, TensorFlow/Keras, NumPy, Pandas, Matplotlib, scikit-learn, Albumentations, OpenCV

## Files

- `retina-blood-vessel-segmentation-using-u-net.ipynb`

## How to run

Open the notebook in Kaggle, Google Colab or Jupyter and run the cells from top to bottom. Install the libraries listed above (`pip install ...`). Datasets are not stored in this repo; download them from the source named in the Data section and update the paths in the first cells. A GPU is recommended.

---

Part of [DL-Projects](https://github.com/ahmedashraf792002/DL-Projects) by Ahmed Ashraf.
