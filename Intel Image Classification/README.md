# Intel Image Classification App

> A Streamlit app that classifies scene photos into 6 classes.

## Overview

`Intel_deploy.py` loads a trained transfer-learning Keras model and serves a web page where you upload an image and see the prediction. Classes: buildings, forest, glacier, mountain, sea, street.

## Goal

Deploy an image classifier as a simple web app.

## Data

Intel Image Classification dataset (the trained model file is not stored here).

## Approach

- Resize the uploaded image to 150x150.
- Predict with the Keras model and show each class and the final label.

## Tech stack

Python, Streamlit, TensorFlow/Keras, OpenCV, Pillow

## Files

- `Intel_deploy.py`

## How to run

```bash
pip install streamlit tensorflow opencv-python pillow numpy
streamlit run Intel_deploy.py
```

The script expects a trained model saved as `model_transfer.h5`; edit the path in the script to point to yours.

---

Part of [DL-Projects](https://github.com/ahmedashraf792002/DL-Projects) by Ahmed Ashraf.
