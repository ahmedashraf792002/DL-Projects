# Pneumonia Detection from Chest X-rays

> Classify chest X-rays as normal or pneumonia with a CNN.

## Overview

A CNN trained on the Chest X-Ray Images (Pneumonia) dataset.

## Goal

Support pneumonia screening from X-rays.

## Data

Chest X-Ray Pneumonia (Kaggle).

## Approach

- Load and resize images, split into train, validation and test sets.
- Train the model with Keras.
- Evaluate with accuracy, a confusion matrix and a classification report.

## Results

About 0.93 test accuracy (test loss 0.17). Educational use only.

## Tech stack

Python, TensorFlow/Keras, NumPy, Pandas, Matplotlib, scikit-learn, OpenCV

## Files

- `chest-x-ray-images-pneumonia.ipynb`

## How to run

Open the notebook in Kaggle, Google Colab or Jupyter and run the cells from top to bottom. Install the libraries listed above (`pip install ...`). Datasets are not stored in this repo; download them from the source named in the Data section and update the paths in the first cells. A GPU is recommended.

---

Part of [DL-Projects](https://github.com/ahmedashraf792002/DL-Projects) by Ahmed Ashraf.
