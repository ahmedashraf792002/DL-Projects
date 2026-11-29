# Bank Marketing with a Neural Network

> Predict term-deposit subscription with a Keras network, with and without oversampling.

## Overview

A dense neural network on the Bank Marketing data, trained on the original data and on data oversampled with SMOTE.

## Goal

Predict whether a client subscribes to a term deposit.

## Data

Bank Marketing (`bank-additional-full.csv`).

## Approach

- Encode and scale features.
- Dense network (128-256-1) trained for 30 epochs.
- Repeat with SMOTE-balanced data and compare.

## Results

Test accuracy is about 0.88 for the final model (test loss 0.27).

## Tech stack

Python, TensorFlow/Keras, NumPy, Pandas, Matplotlib, scikit-learn, imbalanced-learn

## Files

- `segment.ipynb`

## How to run

Open the notebook in Kaggle, Google Colab or Jupyter and run the cells from top to bottom. Install the libraries listed above (`pip install ...`). Datasets are not stored in this repo; download them from the source named in the Data section and update the paths in the first cells. A GPU is recommended.

---

Part of [DL-Projects](https://github.com/ahmedashraf792002/DL-Projects) by Ahmed Ashraf.
