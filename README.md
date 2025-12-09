📌 Credit Risk Prediction — End-to-End Machine Learning Project

This project builds an end-to-end credit risk prediction system capable of identifying customers likely to default on loans. It includes data preprocessing, outlier handling, class imbalance correction (SMOTE + class weights), model training, hyperparameter tuning, and threshold optimization using Logistic Regression and XGBoost.

🚀 Project Overview

Financial institutions face challenges in predicting whether a customer will default due to imbalanced datasets, where defaulters represent a very small portion of the population.
This project solves that problem by:

Handling data imbalance correctly

Building optimized ML pipelines

Improving recall + F1 of the minority class (defaulters)

Using advanced models and threshold tuning

🧹 Data Preprocessing

The following preprocessing steps were applied:

Handling missing values

Detecting & clipping outliers using the IQR method

Scaling numerical features (StandardScaler)

One-hot encoding categorical features

Stratified train-test split

A Scikit-Learn Pipeline was used to keep transformations clean and reproducible.

⚖️ Handling Class Imbalance

The dataset was highly imbalanced (minority class < 10%).
To improve prediction of defaulters, two approaches were used:

1️⃣ Class Weight Balancing

Weighted the “defaulter” class more during training

Supported by Logistic Regression & XGBoost

2️⃣ SMOTE (Synthetic Minority Oversampling Technique)

Generates synthetic minority samples

Applied only on the training set (never test split)

This significantly increased recall for minority class.

🤖 Models Built
✔ Logistic Regression (Baseline + SMOTE version)

Pipeline with preprocessing

Balanced class weights

Threshold tuning to improve F1

ROC-AUC ≈ 0.81

✔ XGBoost Classifier (Optimized)

Used for final best model.

Optimization steps:

Applied scale_pos_weight

Tuned hyperparameters with GridSearchCV:

learning_rate

max_depth

n_estimators

subsample

colsample_bytree

Best Results:

ROC-AUC ≈ 0.86+

F1-score (minority class) increased from 0.22 → 0.42 after threshold tuning

Best threshold ≈ 0.74

🎯 Threshold Optimization

Instead of using default 0.5, thresholds from 0.01 to 0.99 were evaluated.
The best threshold was chosen based on F1-score, resulting in:

Higher minority recall

More balanced precision–recall tradeoff

Plots included:

Precision vs Threshold

Recall vs Threshold

Precision–Recall Curve

📈 Evaluation Metrics

Accuracy

Precision

Recall

F1-score

ROC-AUC

Confusion Matrix

Precision–Recall Curve

F1 vs Threshold graph

📂 Project Structure
credit-risk-prediction/
│── data/
│   └── sample_dataset.csv
│── notebook/
│   └── credit_risk.ipynb
│── models/
│   └── final_xgb.pkl
│── README.md
│── requirements.txt
│── .gitignore

🧪 How to Run the Notebook

Clone the repository

Install dependencies:

pip install -r requirements.txt


Open the Jupyter notebook:

jupyter notebook notebook/credit_risk.ipynb


Run all cells

🚀 Future Improvements

Add SHAP explainability for feature importance

Create API using FastAPI

Build Streamlit dashboard for deployment

Train LightGBM & CatBoost for comparison

Add model monitoring (drift detection)

📝 Author

Nisarg
Machine Learning Learner | Building end-to-end ML systems