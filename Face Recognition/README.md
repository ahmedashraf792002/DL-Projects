# Face Recognition

> Recognize known faces in new images.

## Overview

Uses the `face_recognition` library: encode known faces from a folder, then find and match faces in new images with OpenCV.

## Goal

Match faces in a photo to a set of known people.

## Data

A folder of known faces (not stored in this repo).

## Approach

- Encode known faces.
- Locate faces in a new image and compare encodings.
- Draw the result with OpenCV.

## Tech stack

Python, face_recognition, OpenCV, Matplotlib

## Files

- `Untitled.ipynb`

## How to run

Open the notebook in Kaggle, Google Colab or Jupyter and run the cells from top to bottom. Install the libraries listed above (`pip install ...`). Datasets are not stored in this repo; download them from the source named in the Data section and update the paths in the first cells. A GPU is recommended.

---

Part of [DL-Projects](https://github.com/ahmedashraf792002/DL-Projects) by Ahmed Ashraf.
