# Fake vs Real Bank Notes with an ANN

> A small feed-forward network that tells real bank notes from fakes.

## Overview

A Keras ANN (64-32-16-1, sigmoid output) trained on bank-note features.

## Goal

Detect counterfeit bank notes.

## Data

Banknote authentication data (`train.csv`, `test.csv`, Kaggle).

## Approach

- Scale features and split the data.
- Train the ANN for 15 epochs.
- Evaluate loss and accuracy on the test set.

## Tech stack

Python, TensorFlow/Keras, NumPy, Pandas, Matplotlib, scikit-learn

## Files

- `bank-notes-fake-real-classification-using-dl-ann.ipynb`

## How to run

Open the notebook in Kaggle, Google Colab or Jupyter and run the cells from top to bottom. Install the libraries listed above (`pip install ...`). Datasets are not stored in this repo; download them from the source named in the Data section and update the paths in the first cells. A GPU is recommended.

---

Part of [DL-Projects](https://github.com/ahmedashraf792002/DL-Projects) by Ahmed Ashraf.
