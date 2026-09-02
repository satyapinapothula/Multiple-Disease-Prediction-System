# 🩺 Multiple Disease Prediction System

A machine learning-based web application for predicting diabetes from commonly used medical diagnostic measurements.

The project combines a **Logistic Regression machine learning model** with a **Flask web application**, allowing users to enter patient health parameters through a simple web interface and receive a diabetes prediction.

> **Current implementation:** The diabetes prediction module is currently implemented and functional. The project is structured so that additional disease prediction models can be integrated in the future.

---

## 📌 Project Overview

Early identification of potential health risks can help people seek appropriate medical guidance sooner. This project demonstrates how machine learning can be used to build a simple predictive healthcare application.

The system takes eight patient-related parameters as input:

* Pregnancies
* Glucose
* Blood Pressure
* Skin Thickness
* Insulin
* BMI
* Diabetes Pedigree Function
* Age

These values are passed to a trained **Logistic Regression** model, which predicts whether the person is likely to be diabetic.

The trained model is serialized using Python's `pickle` module and loaded by the Flask application for real-time predictions.

---

## ✨ Features

* 🧠 Machine learning-based diabetes prediction
* 📊 Logistic Regression classification model
* 🌐 Flask-based web interface
* 📝 Simple patient input form
* ⚡ Real-time prediction using the trained model
* 💾 Pre-trained model stored locally
* 📦 Reproducible Python dependencies
* 🔮 Designed for future integration of additional disease prediction models

---

## 🏗️ System Workflow

```text
                User
                  │
                  ▼
        ┌───────────────────┐
        │  Flask Web UI     │
        │  Patient Inputs   │
        └─────────┬─────────┘
                  │
                  ▼
        ┌───────────────────┐
        │  Input Processing │
        │  NumPy Array      │
        └─────────┬─────────┘
                  │
                  ▼
        ┌───────────────────┐
        │ Logistic Regression│
        │     Model         │
        └─────────┬─────────┘
                  │
                  ▼
        ┌───────────────────┐
        │ Diabetes Prediction│
        └─────────┬─────────┘
                  │
                  ▼
        ┌───────────────────┐
        │ Result Displayed  │
        │ on Web Interface  │
        └───────────────────┘
```

---

## 🤖 Machine Learning Model

### Algorithm

**Logistic Regression**

Logistic Regression is a supervised machine learning algorithm commonly used for binary classification problems.

In this project, the target variable is:

```text
0 → Not diabetic
1 → Diabetic
```

### Dataset

The model is trained using the `diabetes.csv` dataset located inside the `datasets/` directory.

The dataset contains the following input features:

| Feature                  | Description                  |
| ------------------------ | ---------------------------- |
| Pregnancies              | Number of pregnancies        |
| Glucose                  | Plasma glucose concentration |
| BloodPressure            | Diastolic blood pressure     |
| SkinThickness            | Triceps skin fold thickness  |
| Insulin                  | 2-Hour serum insulin         |
| BMI                      | Body Mass Index              |
| DiabetesPedigreeFunction | Diabetes pedigree function   |
| Age                      | Age of the person            |
| Outcome                  | Target variable              |

The `Outcome` column is used as the prediction target.

### Training Process

The dataset is divided into training and testing sets using:

```python
train_test_split(
    X, y,
    test_size=0.2,
    random_state=2
)
```

The model is trained using:

```python
LogisticRegression(max_iter=1000)
```

Model performance is evaluated using **accuracy score**.

After training, the model is saved as:

```text
saved_models/diabetes_model.sav
```

---

## 🛠️ Tech Stack

### Programming Language

* Python

### Machine Learning

* Scikit-learn
* Pandas
* NumPy

### Backend

* Flask

### Frontend

* HTML
* CSS
* Jinja2 Templates

### Model Persistence

* Python Pickle

### Development Tools

* Git
* GitHub
* VS Code

---

## 📂 Project Structure

```text
Multiple-Disease-Prediction-System/
│
├── app.py
│   └── Flask application and prediction endpoint
│
├── train_diabetes_model.py
│   └── Dataset loading, model training and evaluation
│
├── test_model.py
│   └── Model testing
│
├── requirements.txt
│   └── Python dependencies
│
├── datasets/
│   └── diabetes.csv
│
├── saved_models/
│   └── diabetes_model.sav
│
├── templates/
│   └── index.html
│
├── static/
│   └── Frontend static files
│
└── .gitignore
```

---

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/satyapinapothula/Multiple-Disease-Prediction-System.git
```

### 2. Navigate into the project

```bash
cd Multiple-Disease-Prediction-System
```

### 3. Create a virtual environment

```bash
python3 -m venv venv
```

### 4. Activate the virtual environment

#### Linux/macOS

```bash
source venv/bin/activate
```

#### Windows

```bash
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Application

Start the Flask application:

```bash
python app.py
```

The terminal will provide a local address, typically:

```text
http://127.0.0.1:5000/
```

Open the address in your browser.

Enter the required medical parameters and submit the form to receive the prediction.

---

## 🧪 Training the Model

If you want to retrain the diabetes prediction model, run:

```bash
python train_diabetes_model.py
```

The script:

1. Loads the diabetes dataset.
2. Separates features and target.
3. Splits the data into training and testing sets.
4. Creates a Logistic Regression model.
5. Trains the model.
6. Evaluates prediction accuracy.
7. Saves the trained model as `diabetes_model.sav`.

---

## 🔍 Prediction Process

When a user submits the form, Flask collects the eight input values:

```python
input_data = [
    Pregnancies,
    Glucose,
    BloodPressure,
    SkinThickness,
    Insulin,
    BMI,
    DiabetesPedigreeFunction,
    Age
]
```

The values are converted into a NumPy array and reshaped before being passed to the trained model.

The model returns either:

```text
0 → The person is NOT diabetic
```

or:

```text
1 → The person is diabetic
```

The result is then displayed on the web page.

---

## 📊 Model Evaluation

The model is evaluated using **accuracy score** on the held-out test set.

The training script automatically prints:

```text
Model Accuracy: <accuracy>
```

This makes it possible to evaluate the model whenever it is retrained.

> The reported accuracy may vary if the dataset, preprocessing, train/test split, or model configuration is changed.

---

## 🖥️ Application Interface

The Flask application provides a web form where users can enter the required health parameters and receive the model's prediction.

### Example Input

```text
Pregnancies: 2
Glucose: 120
BloodPressure: 70
SkinThickness: 25
Insulin: 80
BMI: 28.5
DiabetesPedigreeFunction: 0.35
Age: 35
```

The application processes these values and displays the corresponding prediction.

---

## 🔮 Future Enhancements

The project can be extended into a complete multi-disease prediction platform by adding additional trained models.

Possible future modules include:

* ❤️ Heart Disease Prediction
* 🧠 Parkinson's Disease Prediction
* 🫁 Lung Disease Prediction
* 🩸 Kidney Disease Prediction
* 🧬 Liver Disease Prediction

Other possible improvements:

* Add probability/confidence scores
* Improve model evaluation with precision, recall and F1-score
* Add data preprocessing and feature scaling
* Compare multiple machine learning algorithms
* Add model performance visualizations
* Add user authentication
* Store prediction history
* Deploy the application to a cloud platform
* Create a unified dashboard for multiple disease predictions

---

## ⚠️ Disclaimer

This project is intended for **educational and demonstration purposes only**.

The predictions generated by this application should **not be considered medical advice, diagnosis, or a substitute for evaluation by a qualified healthcare professional**.

---

## 👩‍💻 Author

**Satya Sai Durga Pinapothula**

B.Tech Computer Science Engineering Student

GitHub: [@satyapinapothula](https://github.com/satyapinapothula)

---

## ⭐ Acknowledgements

This project was developed as a practical application of:

* Machine Learning
* Binary Classification
* Python
* Flask
* Scikit-learn
* Data Processing
* Model Deployment
# Multiple-Disease-Prediction-System
An AI-powered Multiple Disease Prediction System built using Machine Learning and Flask that predicts diseases like Diabetes, Heart Disease, and Parkinson’s Disease based on user medical inputs through an interactive web application.
