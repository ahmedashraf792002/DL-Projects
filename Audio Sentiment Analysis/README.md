# Audio Sentiment Analysis

> Predict sentiment from speech audio with a CNN.

## Overview

Extracts MFCC and Mel-spectrogram features with librosa and trains a 1D CNN.

## Goal

Classify the sentiment of spoken audio.

## Data

Audio Speech Sentiment (`TRAIN.csv` and audio files, Kaggle).

## Approach

- Feature extraction with librosa (128 MFCCs, Mel-spectrogram).
- CNN trained with early stopping and model checkpoints.

## Tech stack

Python, TensorFlow/Keras, NumPy, Pandas, Matplotlib, scikit-learn, librosa

## Files

- `audio-sentiment-analysis.ipynb`

## How to run

Open the notebook in Kaggle, Google Colab or Jupyter and run the cells from top to bottom. Install the libraries listed above (`pip install ...`). Datasets are not stored in this repo; download them from the source named in the Data section and update the paths in the first cells. A GPU is recommended.

---

Part of [DL-Projects](https://github.com/ahmedashraf792002/DL-Projects) by Ahmed Ashraf.
