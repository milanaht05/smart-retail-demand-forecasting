# 📊 ML-Powered Retail Demand Forecasting System

Predict future product demand using Machine Learning with an interactive, real-time dashboard built using **Streamlit** and **Flask**. This project leverages advanced data preprocessing, feature engineering, and model optimization to deliver accurate demand forecasts for retail businesses.

---

## 🚀 Project Overview

Retail demand forecasting helps businesses optimize inventory, reduce stock shortages, minimize overstocking, and improve supply chain efficiency.

This project develops an end-to-end Machine Learning pipeline that predicts product demand based on historical sales and product-related features. The best-performing model is deployed through interactive web applications that update predictions and visualizations instantly as user inputs change.

---

## ✨ Features

- 📈 Interactive Streamlit dashboard
- ⚡ Real-time demand prediction
- 🌐 Flask REST API
- 🧹 Data cleaning and preprocessing
- 📊 Exploratory Data Analysis (EDA)
- 📦 Outlier detection and handling
- ⚙️ Feature engineering
- 🤖 Model comparison
- 🎯 Hyperparameter tuning using GridSearchCV
- 🌲 Random Forest as the final optimized model
- 📉 Feature importance visualization
- 📊 Dynamic charts and insights

---

## 🛠️ Tech Stack

### Programming Language
- Python

### Libraries
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- Joblib

### Frameworks
- Flask
- Streamlit

### Development Tools
- VS Code
- Jupyter Notebook
- Git
- GitHub

---

## 📂 Project Structure

```text
Retail_Demand_Forecasting/
│
├── app.py
├── flask_api.py
├── train_model.py
├── predict.py
├── requirements.txt
├── README.md
│
├── data/
│   └── retail_sales.csv
│
├── notebooks/
│   ├── EDA.ipynb
│   └── Model_Training.ipynb
│
├── models/
│   ├── random_forest.pkl
│   └── scaler.pkl
│
├── images/
│   ├── dashboard.png
│   ├── prediction.png
│   └── feature_importance.png
│
└── src/
    ├── preprocessing.py
    ├── feature_engineering.py
    ├── evaluation.py
    └── utils.py
```

---

## 📊 Machine Learning Workflow

```
Retail Dataset
       │
       ▼
Data Cleaning
       │
       ▼
Exploratory Data Analysis
       │
       ▼
Outlier Detection
       │
       ▼
Feature Engineering
       │
       ▼
Train-Test Split
       │
       ▼
Model Training
       │
       ▼
Model Comparison
       │
       ▼
GridSearchCV
       │
       ▼
Best Random Forest Model
       │
       ▼
Model Evaluation
       │
       ▼
Deployment
```

---

## 🤖 Models Compared

| Model | Purpose |
|--------|---------|
| Linear Regression | Baseline model |
| Decision Tree Regressor | Non-linear prediction |
| Random Forest Regressor | Final optimized model |
| XGBoost Regressor | Performance comparison |

---

## 📈 Evaluation Metrics

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

---

## 📊 Dashboard Features

- Product selection
- Store selection
- Category filtering
- Promotion toggle
- Holiday impact prediction
- Instant demand prediction
- Historical sales visualization
- Feature importance chart
- Model performance comparison

---

## 📷 Screenshots

### Dashboard

> Add a screenshot here.

```
images/dashboard.png
```

### Prediction

> Add a screenshot here.

```
images/prediction.png
```

### Feature Importance

> Add a screenshot here.

```
images/feature_importance.png
```

---

## ⚙️ Installation

Clone the repository.

```bash
git clone https://github.com/milanaht05/Retail_Demand_Forecasting.git
```

Navigate to the project directory.

```bash
cd Retail_Demand_Forecasting
```

Install dependencies.

```bash
pip install -r requirements.txt
```

---

## ▶️ Running the Project

### Train the Model

```bash
python train_model.py
```

### Start the Flask API

```bash
python flask_api.py
```

### Launch the Streamlit Dashboard

```bash
streamlit run app.py
```

---

## 🎯 Results

- Built a complete end-to-end retail demand forecasting system.
- Achieved improved prediction accuracy using Random Forest with GridSearchCV.
- Compared multiple regression models for performance.
- Delivered real-time predictions through Streamlit and Flask applications.
- Generated interactive visualizations to support business decision-making.

---

## 🔮 Future Improvements

- Integrate deep learning models (LSTM)
- Support multi-store demand forecasting
- Incorporate weather and seasonal trends
- Deploy to Streamlit Community Cloud or Render
- Add user authentication and database integration

---

