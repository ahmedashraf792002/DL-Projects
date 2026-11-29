# Text Classification with RNN, LSTM and GRU

> The same BBC news classifier built with three recurrent architectures.

## Overview

Three folders (`Using RNN`, `Using LSTM`, `Using GRU`), each with one notebook that trains a recurrent network on BBC news.

## Goal

Compare simple RNN, LSTM and GRU on a topic-classification task.

## Data

BBC news (`bbc-text.csv`).

## Approach

- Clean text, tokenize and pad sequences.
- Train an RNN, an LSTM and a GRU.
- Compare the results.

## Results

- LSTM: about 0.96 accuracy on 445 test articles.
- GRU: about 0.88 accuracy.

## Tech stack

Python, TensorFlow/Keras, NumPy, Pandas, Matplotlib, scikit-learn, NLTK

## Files

- `Using RNN/7.1 RNN.ipynb`
- `Using LSTM/7.1 RNN.ipynb`
- `Using GRU/7.1 RNN.ipynb`

## How to run

Open the notebook in Kaggle, Google Colab or Jupyter and run the cells from top to bottom. Install the libraries listed above (`pip install ...`). Datasets are not stored in this repo; download them from the source named in the Data section and update the paths in the first cells. A GPU is recommended.

---

Part of [DL-Projects](https://github.com/ahmedashraf792002/DL-Projects) by Ahmed Ashraf.
