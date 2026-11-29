# Skin Cancer Classification (9 classes)

> Classify nine types of skin lesions with a CNN.

## Overview

A CNN on the ISIC skin-cancer images, with SMOTE to balance classes.

## Goal

Classify skin lesion types.

## Data

Skin Cancer 9 classes ISIC (Kaggle).

## Approach

- Load and resize images, split into train, validation and test sets.
- Train the model with Keras.
- Evaluate with accuracy, a confusion matrix and a classification report.
- SMOTE for class balance.

## Results

Test accuracy is about 0.50 on this hard 9-class problem (AUC about 0.86), so it is a baseline that needs improvement.

## Tech stack

Python, TensorFlow/Keras, NumPy, Pandas, Matplotlib, scikit-learn, imbalanced-learn, OpenCV

## Files

- `skin-cancer-classification-using-cnn.ipynb`

## How to run

Open the notebook in Kaggle, Google Colab or Jupyter and run the cells from top to bottom. Install the libraries listed above (`pip install ...`). Datasets are not stored in this repo; download them from the source named in the Data section and update the paths in the first cells. A GPU is recommended.

---

Part of [DL-Projects](https://github.com/ahmedashraf792002/DL-Projects) by Ahmed Ashraf.
