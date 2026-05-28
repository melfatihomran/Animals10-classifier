# Animals-10 Transfer Learning Benchmark

A comparison of **MobileNetV2**, **ResNet50V2**, and **VGG16** on the [Animals-10 dataset](https://www.kaggle.com/datasets/alessiocorrado99/animals10), built with TensorFlow/Keras.

## Results

| Model       | Test Accuracy | Size   |
| ----------- | ------------- | ------ |
| MobileNetV2 | 96.45         | ~14 MB |
| ResNet50V2  | 98.23         | ~90 MB |
| VGG16       | 96.32         | ~60 MB |

> Fill in your actual accuracy values from `model_comparison.png`

## Classes

Dog, Horse, Elephant, Butterfly, Chicken, Cat, Cow, Sheep, Spider, Squirrel

## Project Structure

## Pipeline

1. Stratified train / val / test split (75 / 15 / 10 %)
2. Data augmentation + model-specific preprocessing
3. Fine-tune three backbone architectures
4. Side-by-side accuracy / speed / size comparison
5. Export best model

## Run the App

```bash
pip install streamlit tensorflow pillow
streamlit run app.py
```

## Setup

1. Download the [Animals-10 dataset](https://www.kaggle.com/datasets/alessiocorrado99/animals10) from Kaggle
2. Place `archive.zip` in the same folder as the notebook
3. Run all cells in order

## Requirements

- Python 3.10+
- TensorFlow 2.x
- Pillow
- Streamlit
- NumPy, Pandas, Matplotlib
