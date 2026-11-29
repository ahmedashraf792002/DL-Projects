# American Sign Language Detection with VGG16

> Recognize ASL hand signs with transfer learning.

## Overview

A VGG16 transfer-learning classifier for American Sign Language images.

## Goal

Recognize sign-language letters and digits from images.

## Data

ASL image dataset (`asl_dataset`, Kaggle).

## Approach

- Load images with OpenCV and resize them.
- VGG16 pretrained on ImageNet as the feature extractor with a new classifier head.
- Train the model with Keras.
- Evaluate with accuracy, a confusion matrix and a classification report.

## Results

Test accuracy is about 0.979 (test loss 0.065).

## Tech stack

Python, TensorFlow/Keras, NumPy, Pandas, Matplotlib, scikit-learn, OpenCV

## Files

- `american-sign-language-detection-using-vgg16.ipynb`

## How to run

Open the notebook in Kaggle, Google Colab or Jupyter and run the cells from top to bottom. Install the libraries listed above (`pip install ...`). Datasets are not stored in this repo; download them from the source named in the Data section and update the paths in the first cells. A GPU is recommended.

---

Part of [DL-Projects](https://github.com/ahmedashraf792002/DL-Projects) by Ahmed Ashraf.
