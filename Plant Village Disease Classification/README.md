# Plant Disease Classification

> Classify plant leaf diseases (38 classes) with Xception and a CNN.

## Overview

Xception transfer learning (ImageNet weights, 224x224) and a custom CNN on PlantVillage.

## Goal

Identify crop diseases from leaf photos.

## Data

PlantVillage color images (Kaggle).

## Approach

- Load and resize images, split into train, validation and test sets.
- Train the model with Keras.
- Evaluate with accuracy, a confusion matrix and a classification report.

## Results

Xception: about 0.965 accuracy and 0.9955 AUC on the evaluation run.

## Tech stack

Python, TensorFlow/Keras, NumPy, Pandas, Matplotlib, scikit-learn, OpenCV

## Files

- `plant-village-disease-classifiy-using-xception.ipynb`
- `plant-village-disease-classification-using-nn.ipynb`
- `plant-village-disease-classifiy-using-xception (1).ipynb`

## How to run

Open the notebook in Kaggle, Google Colab or Jupyter and run the cells from top to bottom. Install the libraries listed above (`pip install ...`). Datasets are not stored in this repo; download them from the source named in the Data section and update the paths in the first cells. A GPU is recommended.

---

Part of [DL-Projects](https://github.com/ahmedashraf792002/DL-Projects) by Ahmed Ashraf.
