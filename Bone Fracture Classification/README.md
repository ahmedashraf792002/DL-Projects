# Bone Fracture Classification

> Classify X-ray images as fractured or not with a Keras CNN and a PyTorch CNN.

## Overview

Two notebooks for the same bone-fracture X-ray dataset: a TensorFlow CNN and a PyTorch CNN.

## Goal

Help detect fractures from X-ray images.

## Data

Bone Fracture dataset (train, val and test folders, Kaggle).

## Approach

- Load and resize images, split into train, validation and test sets.
- Train the model with Keras.
- Evaluate with accuracy, a confusion matrix and a classification report.

## Results

TensorFlow CNN: about 0.98 test accuracy and 0.997 AUC. The PyTorch notebook reports validation accuracy close to 1.0. Educational use only.

## Tech stack

Python, TensorFlow/Keras, NumPy, Pandas, Matplotlib, scikit-learn, PyTorch, torchvision, OpenCV

## Files

- `bone-fracture-classification-using-cnn.ipynb`
- `Bone Fracture Classification Using Pytorch CNN .ipynb`

## How to run

Open the notebook in Kaggle, Google Colab or Jupyter and run the cells from top to bottom. Install the libraries listed above (`pip install ...`). Datasets are not stored in this repo; download them from the source named in the Data section and update the paths in the first cells. A GPU is recommended.

---

Part of [DL-Projects](https://github.com/ahmedashraf792002/DL-Projects) by Ahmed Ashraf.
