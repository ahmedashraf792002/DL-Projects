# Brain Tumor MRI Classification

> Classify brain MRI scans with VGG16 and a MobileNet-based model.

## Overview

Two notebooks that classify brain MRI images into tumor classes using transfer learning.

## Goal

Detect and classify brain tumors from MRI.

## Data

Brain Tumor MRI datasets (Kaggle).

## Approach

- Load and resize images, split into train, validation and test sets.
- Train the model with Keras.
- Evaluate with accuracy, a confusion matrix and a classification report.

## Results

- VGG16 notebook: about 0.968 test accuracy.
- `tumor-model.ipynb`: about 0.933 test accuracy.

## Tech stack

Python, TensorFlow/Keras, NumPy, Pandas, Matplotlib, scikit-learn, OpenCV

## Files

- `brain-tumors-using-vgg16-accuracy-97.ipynb`
- `tumor-model.ipynb`

## How to run

Open the notebook in Kaggle, Google Colab or Jupyter and run the cells from top to bottom. Install the libraries listed above (`pip install ...`). Datasets are not stored in this repo; download them from the source named in the Data section and update the paths in the first cells. A GPU is recommended.

---

Part of [DL-Projects](https://github.com/ahmedashraf792002/DL-Projects) by Ahmed Ashraf.
