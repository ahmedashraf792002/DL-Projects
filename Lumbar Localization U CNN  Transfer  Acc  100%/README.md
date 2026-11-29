# Lumbar Localization with CNN and Transfer Learning

> Locate lumbar spine regions with a CNN and transfer learning.

## Overview

A CNN plus transfer-learning model on the Lumbar Coordinate Pretraining dataset.

## Goal

Localize lumbar spine structures in medical images.

## Data

Lumbar Coordinate Pretraining dataset (Kaggle).

## Approach

- Load and resize images, split into train, validation and test sets.
- Train the model with Keras.
- Evaluate with accuracy, a confusion matrix and a classification report.

## Results

Test accuracy is about 0.995 with AUC about 0.9999.

## Tech stack

Python, TensorFlow/Keras, NumPy, Pandas, Matplotlib, scikit-learn, OpenCV

## Files

- `lumbar-localization-u-cnn-transfer-acc-100.ipynb`

## How to run

Open the notebook in Kaggle, Google Colab or Jupyter and run the cells from top to bottom. Install the libraries listed above (`pip install ...`). Datasets are not stored in this repo; download them from the source named in the Data section and update the paths in the first cells. A GPU is recommended.

---

Part of [DL-Projects](https://github.com/ahmedashraf792002/DL-Projects) by Ahmed Ashraf.
