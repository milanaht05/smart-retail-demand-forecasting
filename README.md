# 📊 ML-Powered Retail Demand Forecasting System

Predict future product demand using Machine Learning with an interactive, real-time dashboard built using **Streamlit** and **Flask**. This project leverages advanced data preprocessing, feature engineering, and model optimization to deliver accurate demand forecasts for retail businesses.

---

## 🚀 Project Overview

Retail demand forecasting enables businesses to make informed inventory decisions by predicting future product demand using historical sales data. Accurate forecasting helps retailers:

- Reduce stock shortages
- Prevent overstocking
- Optimize inventory management
- Improve supply chain efficiency
- Increase customer satisfaction
- Support data-driven business decisions

This project implements a complete end-to-end Machine Learning pipeline, from data preprocessing to deployment, using Random Forest Regression as the final optimized model.

---

## ✨ Features

- 📈 Interactive Streamlit Dashboard
- ⚡ Real-time Demand Prediction
- 🌐 Flask REST API
- 🧹 Data Cleaning & Preprocessing
- 📊 Exploratory Data Analysis (EDA)
- 📦 Outlier Detection & Handling
- ⚙️ Feature Engineering
- 🤖 Multiple ML Model Comparison
- 🎯 Hyperparameter Tuning using GridSearchCV
- 🌲 Optimized Random Forest Regression Model
- 📉 Feature Importance Visualization
- 📊 Dynamic Business Insights
- 🚀 Live Deployment on Streamlit Cloud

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

- Streamlit
- Flask

### Development Tools

- Jupyter Notebook
- VS Code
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

# 📊 Machine Learning Workflow

```text
                 Retail Sales Dataset
                         │
                         ▼
                 Data Cleaning
                         │
                         ▼
          Exploratory Data Analysis (EDA)
                         │
                         ▼
         Outlier Detection & Handling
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
      Hyperparameter Tuning (GridSearchCV)
                         │
                         ▼
      Best Random Forest Regression Model
                         │
                         ▼
               Model Evaluation
                         │
                         ▼
             Streamlit + Flask Deployment
```

---

# 🤖 Models Compared

| Model | Purpose |
|---------|----------|
| Linear Regression | Baseline Model |
| Decision Tree Regressor | Non-linear Prediction |
| Random Forest Regressor | Final Optimized Model |
| XGBoost Regressor | Performance Comparison |

---

# 📈 Evaluation Metrics

The following regression metrics were used to evaluate model performance:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

---

# 📊 Dashboard Features

The interactive dashboard allows users to:

- Select Product
- Select Store
- Filter by Category
- Toggle Promotion Status
- Predict Holiday Impact
- Generate Instant Demand Predictions
- Visualize Historical Sales
- View Feature Importance
- Compare Model Performance

---

# 📷 Application Screenshots

Add your screenshots inside the **images/** folder.

### Dashboard

```markdown
![Dashboard](images/dashboard.png)
```

### Prediction

```markdown
![Prediction](images/prediction.png)
```

### Feature Importance

```markdown
![Feature Importance](images/feature_importance.png)
```

---

# ⚙️ Installation

Clone the repository.

```bash
git clone https://github.com/milanaht05/Retail_Demand_Forecasting.git
```

Navigate to the project directory.

```bash
cd Retail_Demand_Forecasting
```

Install the required dependencies.

```bash
pip install -r requirements.txt
```

---

# ▶️ Running the Project

## Train the Model

```bash
python train_model.py
```

## Start Flask API

```bash
python flask_api.py
```

## Launch Streamlit Dashboard

```bash
streamlit run app.py
```

---

# 📈 Results

✔ Built a complete end-to-end Retail Demand Forecasting System.

✔ Performed data preprocessing and feature engineering.

✔ Compared multiple regression algorithms.

✔ Improved prediction performance using Random Forest Regression with GridSearchCV.

✔ Developed an interactive Streamlit dashboard for real-time demand prediction.

✔ Created a Flask REST API for model inference.

✔ Visualized feature importance and business insights.

✔ Successfully deployed the application on Streamlit Cloud.

---

# 🌍 Live Application

**Streamlit Deployment**

https://smart-retail-demand-forecastinggit-xj37t4wshnjsj7ncygibd7.streamlit.app/

---

# 🔮 Future Improvements

- Deep Learning-based Forecasting (LSTM)
- Multi-store Demand Forecasting
- Seasonal Trend Analysis
- Weather Data Integration
- Customer Purchase Behavior Analysis
- Database Integration (MySQL/PostgreSQL)
- User Authentication
- Docker Containerization
- CI/CD Pipeline using GitHub Actions
- Cloud Deployment on AWS/Azure/GCP


---
