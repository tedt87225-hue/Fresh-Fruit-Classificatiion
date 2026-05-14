#  Fruit Freshness Classification App

This project uses a ResNet50 deep learning model to classify fruit images as fresh or spoilt.

## Features

- Drag-and-drop image upload
- Predicts fresh/spoilt fruit classes
- Built using Streamlit
- Transfer learning using ResNet50

## Project Structure

```text
Fruit-Freshness-Classification/

├── app.py
├── best_resnet50_model.pth
├── class_names.txt
├── requirements.txt
└── README.md
```

## Installation

Install dependencies:

```bash
pip install -r requirements.txt
```

## Run the App

```bash
streamlit run app.py
```

## Example Predictions

- Fresh Apple
- Fresh Banana
- Spoilt Mango
- Spoilt Orange

## Model

- ResNet50
- Transfer Learning
- PyTorch
