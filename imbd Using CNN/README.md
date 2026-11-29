# IMDB Sentiment with a 1D CNN

> Classify IMDB reviews with a CNN.

## Overview

A 1D convolutional network for movie-review sentiment.

## Goal

Predict positive or negative reviews.

## Data

IMDB reviews (Keras dataset).

## Approach

- Pad review sequences.
- 1D CNN with embeddings.
- Evaluate on 25,000 reviews.

## Results

About 0.875 accuracy and AUC 0.875 on 25,000 test reviews.

## Tech stack

Python, TensorFlow/Keras, NumPy, Pandas, Matplotlib, scikit-learn

## Files

- `8.2 CNN.ipynb`

## How to run

Open the notebook in Kaggle, Google Colab or Jupyter and run the cells from top to bottom. Install the libraries listed above (`pip install ...`). Datasets are not stored in this repo; download them from the source named in the Data section and update the paths in the first cells. A GPU is recommended.

---

Part of [DL-Projects](https://github.com/ahmedashraf792002/DL-Projects) by Ahmed Ashraf.
