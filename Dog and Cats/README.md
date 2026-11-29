# Dogs vs Cats with ResNet50

> Classify cats and dogs with transfer learning.

## Overview

ResNet50 (ImageNet weights) with a 2-class softmax head, on the Kaggle Dogs vs Cats Redux data, producing a prediction file.

## Goal

Tell cats from dogs.

## Data

Dogs vs Cats Redux (`train.zip`, `test.zip`, Kaggle).

## Approach

- Resize images to 224x224.
- ResNet50 feature extractor plus a Dense softmax layer.
- Predict the test set and write `prediction.csv`.

## Results

Validation accuracy is about 0.98.

## Tech stack

Python, TensorFlow/Keras, NumPy, Pandas, Matplotlib, scikit-learn, OpenCV

## Files

- `dogs-vs-cats-redux-kernels-using-resnet50-98.ipynb`

## How to run

Open the notebook in Kaggle, Google Colab or Jupyter and run the cells from top to bottom. Install the libraries listed above (`pip install ...`). Datasets are not stored in this repo; download them from the source named in the Data section and update the paths in the first cells. A GPU is recommended.

---

Part of [DL-Projects](https://github.com/ahmedashraf792002/DL-Projects) by Ahmed Ashraf.
