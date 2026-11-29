# Amazon Reviews Sentiment with LSTM

> Classify 3.6M-scale Amazon review text as positive or negative with an LSTM.

## Overview

An LSTM network trained on the Amazon Reviews fastText-format files.

## Goal

Predict review sentiment.

## Data

Amazon Reviews `train.ft.txt.bz2` and `test.ft.txt.bz2` (Kaggle).

## Approach

- Decompress and parse the labeled text files.
- Clean text, tokenize and pad sequences.
- Embedding + LSTM network trained with Keras.
- Evaluate on 400,000 test reviews.

## Results

About 0.944 accuracy on 400,000 test reviews.

## Tech stack

Python, TensorFlow/Keras, NumPy, Pandas, Matplotlib, scikit-learn, NLTK, WordCloud

## Files

- `notebook327f524274.ipynb`

## How to run

Open the notebook in Kaggle, Google Colab or Jupyter and run the cells from top to bottom. Install the libraries listed above (`pip install ...`). Datasets are not stored in this repo; download them from the source named in the Data section and update the paths in the first cells. A GPU is recommended.

---

Part of [DL-Projects](https://github.com/ahmedashraf792002/DL-Projects) by Ahmed Ashraf.
