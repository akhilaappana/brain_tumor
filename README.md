# 🧠 Brain Tumor Classification & Localization

A Deep Learning-based web application for **brain tumor classification and tumor region localization** from MRI brain scans.

The system uses a **ResNet-50** convolutional neural network to classify MRI images into four categories and **Grad-CAM** to highlight the regions that influenced the model's prediction.

## 🚀 Features

* 🧠 Brain MRI image classification
* 🔬 Four-class tumor classification
* 📍 Tumor region localization using Grad-CAM
* 📊 Prediction confidence display
* 🌐 Flask-based web application
* 📤 MRI image upload and prediction
* 📈 Model evaluation and performance analysis

## 🏷️ Classes

The model classifies MRI scans into:

1. **Glioma**
2. **Meningioma**
3. **Pituitary Tumor**
4. **No Tumor**

## 🛠️ Technologies Used

### Deep Learning

* Python
* TensorFlow
* Keras
* ResNet-50
* Grad-CAM

### Data Processing

* NumPy
* Pandas
* OpenCV

### Web Application

* Flask
* HTML
* CSS
* JavaScript

## 🔄 Project Workflow

```text
MRI Brain Image
       ↓
Image Preprocessing
       ↓
Resize to 224 × 224
       ↓
ResNet-50 Model
       ↓
Tumor Classification
       ↓
Prediction + Confidence
       ↓
Grad-CAM
       ↓
Tumor Region Visualization
```

## 🧪 Model

A **ResNet-50** based deep learning model was trained to classify brain MRI images into four categories.

### Input

* Brain MRI image
* Resized to **224 × 224 pixels**

### Output

* Predicted tumor class
* Prediction confidence
* Grad-CAM visualization showing important image regions

## 📍 Grad-CAM

**Gradient-weighted Class Activation Mapping (Grad-CAM)** is used to visualize the regions of the MRI image that contributed most to the model's prediction.

This provides a visual explanation of the model's decision instead of displaying only the predicted class.

## 📊 Performance

The model achieved approximately **83.25% test accuracy** on the evaluated dataset.

> Performance can vary depending on the dataset split, preprocessing, and training configuration.

## 📁 Project Structure

```text
brain_tumor_app/
│
├── app.py
├── gradcam.py
├── history.csv
├── requirements.txt
├── README.md
├── .gitignore
│
├── static/
│   └── ...
│
├── templates/
│   └── ...
│
└── model.keras
```

> `model.keras` is excluded from this GitHub repository because the trained model is approximately **226 MB**, which exceeds GitHub's 100 MB individual file limit.

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/akhilaappana/brain_tumor.git
cd brain_tumor
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

### 3. Activate the environment

#### Windows

```bash
venv\Scripts\activate
```

#### Linux / macOS

```bash
source venv/bin/activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

## 🤖 Model Setup

The trained `model.keras` file is not included in this repository because of its large size.

Place the trained model in the project root:

```text
brain_tumor_app/
└── model.keras
```

Then run the application.

## ▶️ Run the Application

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

Upload a brain MRI image to obtain:

* Predicted tumor class
* Prediction confidence
* Grad-CAM visualization

## 📷 Application Screenshots

Add screenshots of your application here:

```text
screenshots/
├── home.png
├── prediction.png
└── gradcam.png
```

You can then display them in the README using:

```markdown
![Home Page](screenshots/home.png)

![Prediction Result](screenshots/prediction.png)

![Grad-CAM Visualization](screenshots/gradcam.png)
```

## 🔮 Future Enhancements

* Improve classification accuracy with additional training data
* Deploy the model as a cloud-based application
* Add automated model/version management
* Improve Grad-CAM visualization
* Add additional explainable AI techniques
* Optimize inference time for deployment

## ⚠️ Disclaimer

This project is developed for **educational and research purposes only**.

It is not intended to replace professional medical diagnosis or clinical decision-making.

## 👩‍💻 Author

**Sai Akhila Appana**

