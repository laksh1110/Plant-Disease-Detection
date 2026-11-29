# 🌿 Plant Disease Detection Using CNN

An image-based Plant Disease Detection application built using **Convolutional Neural Networks (CNN)**, TensorFlow and Streamlit. The application allows users to upload a plant leaf image and predicts its disease category using a trained deep learning model.

## 📌 Project Overview

Plant diseases can significantly affect agricultural productivity. Early identification of plant diseases can help farmers take appropriate preventive measures.

This project uses a CNN-based image classification model to identify plant diseases from leaf images. A Streamlit web interface provides a simple way to upload images and view prediction results.

## ✨ Features

- Upload plant leaf images in JPG, JPEG and PNG formats.
- Automatic image preprocessing and resizing.
- CNN-based plant disease classification.
- Prediction results displayed through a Streamlit interface.
- Supports 38 plant disease and healthy-leaf categories.

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Programming language |
| TensorFlow / Keras | Deep Learning and CNN |
| NumPy | Numerical computations |
| Streamlit | Web application interface |
| Pillow (PIL) | Image processing |
| Matplotlib | Data visualization |
| Jupyter Notebook | Model development and experimentation |

## 🧠 Model Architecture

The project uses a Sequential CNN architecture consisting of:

1. Convolutional Layer (32 filters, 3×3 kernel, ReLU activation)
2. Max Pooling Layer (2×2)
3. Convolutional Layer (64 filters, 3×3 kernel, ReLU activation)
4. Max Pooling Layer (2×2)
5. Flatten Layer
6. Fully Connected Dense Layer (256 neurons, ReLU activation)
7. Output Layer (Softmax activation)

**Model Configuration:**
- Input Image Size: 224 × 224 pixels
- Batch Size: 32
- Optimizer: Adam
- Loss Function: Categorical Crossentropy
- Training Epochs: 5
- Validation Split: 20%

## 📂 Dataset

The project uses the PlantVillage dataset, downloaded through the Kaggle API.

Dataset: [PlantVillage Dataset](https://www.kaggle.com/datasets/abdallahalidev/plantvillage-dataset)

The notebook uses the color images from the dataset for training and validation.

## 📁 Project Structure

```text
Plant-Disease-Detection/
│
├── main.py
├── Plant_Disease_Prediction_CNN_Image_Classifier.ipynb
├── requirements.txt
├── README.md
│
├── trained_model/
│   └── plant_disease_prediction_model.h5
│
└── class_indices.json
```

**Note:** The trained model and class mapping JSON file are required to run the Streamlit application. They must be generated using the notebook and placed in the locations shown above.

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/laksh1110/Plant-Disease-Detection.git
```

### 2. Navigate to the Project Directory

```bash
cd Plant-Disease-Detection
```

### 3. Create a Virtual Environment (Recommended)

```bash
python -m venv venv
```

Activate it:

Windows:
```bash
venv\Scripts\activate
```

Linux / macOS:
```bash
source venv/bin/activate
```

### 4. Install Dependencies

```bash
pip install -r requirements.txt
```

### 5. Prepare Model Files

Run the Jupyter Notebook to train the CNN model and generate the required model and class mapping files.

Place the trained model inside the `trained_model` directory and keep `class_indices.json` in the project root directory.

### 6. Run the Application

```bash
streamlit run main.py
```

The application will open in your browser.

## 🚀 How It Works

1. User uploads a plant leaf image.
2. The image is resized to 224 × 224 pixels.
3. Pixel values are normalized between 0 and 1.
4. The preprocessed image is passed to the trained CNN model.
5. The model predicts the class with the highest output probability.
6. The predicted plant disease category is displayed on the Streamlit interface.

## 📓 Model Training Notebook

The complete model development and training process is available in:

`Plant_Disease_Prediction_CNN_Image_Classifier.ipynb`

It covers:
- Dataset downloading and extraction
- Image preprocessing
- Training and validation data generation
- CNN model development
- Model training and evaluation
- Prediction system implementation
- Saving the trained model

## 🔮 Future Improvements

- Improve model performance through hyperparameter tuning.
- Add prediction confidence scores.
- Provide disease information and suggested preventive measures.
- Deploy the application on a cloud platform.
- Improve the user interface and prediction experience.

## 👨‍💻 Author

**Lakshya Bhati**

GitHub: [@laksh1110](https://github.com/laksh1110)

---

⭐ If you find this project useful, consider giving the repository a star!
