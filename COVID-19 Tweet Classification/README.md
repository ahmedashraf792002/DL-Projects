# COVID-19 Tweet Classification

> Classify COVID-19 tweets with an LSTM.

## Overview

An LSTM text classifier for COVID-19 tweets, with predictions exported to `prediction.csv`.

## Goal

Classify the tweet label.

## Data

`Train.csv` and `Test.csv`.

## Approach

- Tokenize and pad text.
- LSTM network in Keras.
- Evaluate with a classification report and AUC.

## Results

About 0.89 accuracy and 0.894 AUC on 794 validation tweets.

## Tech stack

Python, TensorFlow/Keras, NumPy, Pandas, Matplotlib, scikit-learn

## Files

- `tweet.ipynb`

## How to run

Open the notebook in Kaggle, Google Colab or Jupyter and run the cells from top to bottom. Install the libraries listed above (`pip install ...`). Datasets are not stored in this repo; download them from the source named in the Data section and update the paths in the first cells. A GPU is recommended.

---

Part of [DL-Projects](https://github.com/ahmedashraf792002/DL-Projects) by Ahmed Ashraf.
