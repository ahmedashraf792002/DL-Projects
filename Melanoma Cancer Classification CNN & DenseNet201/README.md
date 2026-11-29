# Melanoma Classification with CNN and DenseNet201

> Classify skin lesions as melanoma or not.

## Overview

A custom CNN and a DenseNet201 transfer-learning model on a melanoma image dataset.

## Goal

Detect melanoma from skin images.

## Data

Melanoma Cancer dataset (train and test folders, Kaggle).

## Approach

- Load and resize images, split into train, validation and test sets.
- Train the model with Keras.
- Evaluate with accuracy, a confusion matrix and a classification report.
- Compare a CNN with DenseNet201.

## Tech stack

Python, TensorFlow/Keras, NumPy, Pandas, Matplotlib, scikit-learn, OpenCV

## Files

- `melanoma-cancer-classification-cnn-densenet201.ipynb`

## How to run

Open the notebook in Kaggle, Google Colab or Jupyter and run the cells from top to bottom. Install the libraries listed above (`pip install ...`). Datasets are not stored in this repo; download them from the source named in the Data section and update the paths in the first cells. A GPU is recommended.

---

Part of [DL-Projects](https://github.com/ahmedashraf792002/DL-Projects) by Ahmed Ashraf.
