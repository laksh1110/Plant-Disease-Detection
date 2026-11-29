# Plant Disease Detection Using CNN

A deep-learning image classification project that uses a Convolutional Neural Network (CNN) to classify plant leaf images into categories from the PlantVillage dataset. A Streamlit interface lets a user upload a leaf image and view the predicted class.

## Features

- Upload JPG, JPEG, or PNG leaf images.
- Resize images to 224 × 224 pixels and normalize pixel values to the range 0–1.
- Classify images using a trained TensorFlow/Keras CNN.
- Display the predicted plant-disease or healthy-leaf category in a Streamlit app.
- Notebook for dataset preparation, model training, evaluation, and saving model artifacts.

## Technology stack

- Python
- TensorFlow / Keras
- CNN
- NumPy
- Pillow
- Streamlit
- Jupyter Notebook

## Repository structure

```text
Plant-Disease-Detection/
├── main.py
├── Plant_Disease_Prediction_CNN_Image_Classifier.ipynb
├── requirements.txt
├── README.md
├── .gitignore
├── .python-version
├── class_indices.json              # Generate by running the notebook
└── trained_model/
    └── plant_disease_prediction_model.h5  # Generate by running the notebook
```

The model and class mapping are generated artifacts and are not included in the original source ZIP. The Streamlit app will show a helpful message until both files are present.

## Dataset

The notebook downloads the PlantVillage dataset using the Kaggle API and uses the color-image directory. Dataset source: [PlantVillage Dataset on Kaggle](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset).

The notebook identifies 38 classes and uses a 20% validation split.

## Model details

The notebook defines a Sequential CNN with:

1. 2D convolution with 32 filters and ReLU activation.
2. 2 × 2 max pooling.
3. 2D convolution with 64 filters and ReLU activation.
4. 2 × 2 max pooling.
5. Flatten layer.
6. Dense layer with 256 units and ReLU activation.
7. Softmax output layer with one output per dataset class.

Notebook training configuration: 224 × 224 input images, batch size 32, Adam optimizer, categorical cross-entropy loss, and 5 training epochs. The notebook evaluates the model on its validation generator. No accuracy figure is stated here because it should be taken from an actual training run.

## Setup and run locally

### 1. Clone the repository

```bash
git clone https://github.com/laksh1110/Plant-Disease-Detection.git
cd Plant-Disease-Detection
```

### 2. Create and activate a virtual environment

Windows:

```bash
py -3.11 -m venv .venv
.venv\Scripts\activate
```

macOS / Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Generate the model files

Open `Plant_Disease_Prediction_CNN_Image_Classifier.ipynb` in Jupyter or Google Colab and run the notebook's dataset preparation and training cells.

The notebook requires Kaggle API credentials (`kaggle.json`) to download the dataset. Keep this credentials file private; never commit it to GitHub.

At the end of training, save the model and class mapping into the paths expected by the app. Run this in the notebook after `model` and `class_indices` have been created:

```python
from pathlib import Path
import json

Path("trained_model").mkdir(parents=True, exist_ok=True)
model.save("trained_model/plant_disease_prediction_model.h5")

# class_indices maps integer class indexes to class names in the notebook.
with open("class_indices.json", "w", encoding="utf-8") as file:
    json.dump({str(index): name for index, name in class_indices.items()}, file, indent=2)
```

Download/copy both generated files into the repository, preserving the paths shown above. Do not upload `kaggle.json` or the full dataset.

### 5. Start the Streamlit app

```bash
streamlit run main.py
```

Streamlit will print a local URL (usually `http://localhost:8501`) that you can open in your browser.

## Deployment

This app can be deployed using [Streamlit Community Cloud](https://share.streamlit.io/). Push the complete source code and the two required model artifacts to a GitHub repository, then create an app on Streamlit Community Cloud and select `main.py` as the entry point.

Before deploying, check the model file size and the hosting platform's current repository, storage, and resource limits. If the model is too large for a normal Git repository, use Git LFS or external model storage and update the app to download the model securely at startup. Never commit Kaggle credentials, API keys, or other secrets.

## Author

**Lakshya Bhati**  
GitHub: [@laksh1110](https://github.com/laksh1110)
