# Speech Command Recognition

> Recognize spoken words with MFCC features: a dense network and a CNN.

## Overview

Two notebooks on the Synthetic Speech Commands dataset: MFCC features with a dense network, and a CNN.

## Goal

Recognize spoken commands.

## Data

Synthetic Speech Commands (augmented dataset, Kaggle).

## Approach

- Extract MFCC features with librosa.
- Train a dense network and a CNN.
- Evaluate on a held-out set.

## Results

- Dense network on MFCC: about 0.97 accuracy.
- CNN: about 0.987 accuracy.

## Tech stack

Python, TensorFlow/Keras, NumPy, Pandas, Matplotlib, scikit-learn, librosa, SciPy

## Files

- `Using MFCC and Deep/speech-using-Deep.ipynb`
- `Using CNN/speech-using-cnn.ipynb`

## How to run

Open the notebook in Kaggle, Google Colab or Jupyter and run the cells from top to bottom. Install the libraries listed above (`pip install ...`). Datasets are not stored in this repo; download them from the source named in the Data section and update the paths in the first cells. A GPU is recommended.

---

Part of [DL-Projects](https://github.com/ahmedashraf792002/DL-Projects) by Ahmed Ashraf.
