# ELPV Solar Cell Classification

> Classify solar-cell electroluminescence images with a CNN.

## Overview

A CNN for the ELPV dataset of solar cell images and their defect labels (`labels.csv`).

## Goal

Detect defective solar cells.

## Data

ELPV solar-cell dataset.

## Approach

- Load and resize images, split into train, validation and test sets.
- Train the model with Keras.
- Evaluate with accuracy, a confusion matrix and a classification report.

## Results

Test accuracy is about 0.998 with AUC about 1.0.

## Tech stack

Python, TensorFlow/Keras, NumPy, Pandas, Matplotlib, scikit-learn, OpenCV

## Files

- `elpv-classification-using-cnn.ipynb`

## How to run

Open the notebook in Kaggle, Google Colab or Jupyter and run the cells from top to bottom. Install the libraries listed above (`pip install ...`). Datasets are not stored in this repo; download them from the source named in the Data section and update the paths in the first cells. A GPU is recommended.

---

Part of [DL-Projects](https://github.com/ahmedashraf792002/DL-Projects) by Ahmed Ashraf.
