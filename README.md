# 🩺 Diabetes Prediction Web Application

A **Machine Learning powered web application** for predicting the
likelihood of diabetes based on patient health information.

The system allows users to enter medical data through a web interface
and select one of several trained machine learning models to generate
predictions.

The backend is built with **FastAPI**, and multiple models are
integrated to allow comparison between traditional machine learning and
deep learning approaches.

------------------------------------------------------------------------

# 📌 Project Overview

Diabetes is a chronic disease that affects millions of people worldwide.
Early detection can help prevent severe complications and improve
patient outcomes.

This project demonstrates how **machine learning models can be
integrated into a web application** to provide real‑time predictions.

Workflow:

1.  User enters medical data in the web interface.
2.  User selects the prediction model.
3.  The backend processes the input.
4.  The selected model generates a prediction.
5.  The result is returned to the user.

------------------------------------------------------------------------

# 🚀 Features

-   Interactive web interface for user input
-   Multiple machine learning models
-   Model selection by the user
-   FastAPI backend
-   Pretrained models for quick predictions
-   Modular backend architecture

------------------------------------------------------------------------

# 🧠 Machine Learning Models

### 1️⃣ Deep Learning Model

A neural network model trained to detect patterns in the dataset and
predict diabetes probability.

### 2️⃣ Random Forest

An ensemble learning method that uses multiple decision trees to improve
prediction accuracy.

### 3️⃣ XGBoost

A powerful gradient boosting algorithm known for high performance in
structured data problems.

Users can **choose which model performs the prediction**.

------------------------------------------------------------------------

# 📊 Dataset

The model was trained using:

\*\*diabetes_dataset\_\_2019.csv\*\*

The dataset contains medical attributes commonly associated with
diabetes prediction.

Typical features include:

-   Pregnancies
-   Glucose Level
-   Blood Pressure
-   Skin Thickness
-   Insulin
-   BMI
-   Diabetes Pedigree Function
-   Age

The target variable indicates whether the patient is likely to have
diabetes.

------------------------------------------------------------------------

# 🏗️ Project Architecture

    User Interface (HTML)
            │
            ▼
    FastAPI Backend
            │
            ▼
    Model Selection Layer
            │
     ┌───────────────┬───────────────┬───────────────┐
     ▼               ▼               ▼
    Deep Learning   Random Forest   XGBoost
    Model           Model           Model
            │
            ▼
    Prediction Result
            │
            ▼
    Returned to User

------------------------------------------------------------------------

# 📂 Project Structure

    DOTPY/
    │
    ├── backend/
    │   ├── api/
    │   ├── assets/
    │   ├── core/
    │   ├── models/
    │   ├── scripts/
    │   ├── services/
    │   └── main.py
    │
    ├── frontend/
    │   └── index.html
    │
    ├── DataSets/
    │   └── diabetes_dataset__2019.csv
    │
    ├── NoteBook/
    │   ├── diabetes-data.ipynb
    │   └── notebook_extra.ipynb
    │
    ├── pretrained_model/
    │
    └── README.md

------------------------------------------------------------------------

# ⚙️ Tech Stack

### Backend

-   FastAPI
-   Python

### Machine Learning

-   Scikit-learn
-   XGBoost
-   Deep Learning

### Frontend

-   HTML
-   JavaScript

### Data Processing

-   Pandas
-   NumPy

------------------------------------------------------------------------

# 🔧 Installation

## 1. Clone the repository

``` bash
git clone https://github.com/zElawady/Diabetes-Machine-Learning-.git
```

## 2. Navigate to the project

``` bash
cd Diabetes-Machine-Learning-
```

## 3. Install dependencies

``` bash
pip install -r requirements.txt
```

------------------------------------------------------------------------

# ▶️ Run the Application

Start the FastAPI server:

``` bash
uvicorn backend.main:app --reload
```

Then open your browser and navigate to:

    http://127.0.0.1:8000

------------------------------------------------------------------------

# 📡 API Endpoint

### Prediction Endpoint

    POST /predict

Example request:

``` json
{
  "pregnancies": 2,
  "glucose": 120,
  "blood_pressure": 70,
  "skin_thickness": 20,
  "insulin": 80,
  "bmi": 28.5,
  "diabetes_pedigree": 0.4,
  "age": 35,
  "model": "random_forest"
}
```

------------------------------------------------------------------------

# 📈 Future Improvements

-   Add model performance comparison
-   Improve frontend UI
-   Add authentication
-   Docker support
-   Cloud deployment
-   Model monitoring

------------------------------------------------------------------------

# 📜 Disclaimer

This project is intended **for educational purposes only** and should
**not be used as a medical diagnostic tool**.

------------------------------------------------------------------------

# 👨‍💻 Author

**Zeyad Elawady**


