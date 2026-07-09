🚀 Mobile Money Liquidity Stress Prediction System

An end-to-end machine learning pipeline that predicts customer liquidity stress using six months of mobile money transaction history.










Project Overview

Financial hardship is rarely an isolated event—it develops gradually through subtle behavioral changes in how people earn, spend, save, and transfer money.

With the rapid growth of mobile money services across Africa, transaction histories provide a valuable digital footprint that reflects a customer's financial health long before traditional indicators such as loan defaults or missed repayments become visible.

This project builds a production-style machine learning system capable of predicting whether a customer is likely to experience liquidity stress within the next 30 days, using only six months of historical mobile money transactions.

Rather than relying on conventional credit bureau data, the model learns behavioral patterns directly from transactional activity, enabling financial institutions to detect risk earlier and intervene proactively.

Business Problem

Financial institutions often react after customers have already entered financial distress.

By then:

loan repayments have already been missed,
customers may have defaulted,
collections become expensive,
financial hardship has worsened.

The objective of this project is to shift from reactive risk management to predictive financial intelligence.

Using historical transaction behavior, the model estimates the probability that a customer will experience liquidity stress during the following month.

Such predictions can support:

Digital lending
Credit risk monitoring
Early warning systems
Customer financial wellness programs
Personalized financial products
Financial inclusion initiatives
Solution Architecture
                    Mobile Money Transactions
                              │
                              ▼
                    Data Cleaning & Validation
                              │
                              ▼
                     Missing Value Handling
                              │
                              ▼
                    Feature Engineering Pipeline
                              │
                              ▼
                   Behavioral Feature Generation
                              │
                              ▼
                    Feature Selection & Encoding
                              │
                              ▼
                Stratified Cross Validation (5-Fold)
                              │
                              ▼
               Hyperparameter Optimization (Optuna)
                              │
                              ▼
                  LightGBM Classification Model
                              │
                              ▼
                Probability Prediction (0 → 1)
                              │
                              ▼
                Liquidity Stress Risk Score
Dataset

The dataset contains approximately

Dataset	Size
Training Customers	40,000
Testing Customers	30,000
Observation Window	6 Months
Raw Features	180+

Each customer contains six months of historical mobile money activity including:

Deposits
Withdrawals
Money Sent
Money Received
Merchant Payments
Bill Payments
Bank Transfers
Daily Average Balances
Customer Demographics
Customer Segmentation

Target Variable

liquidity_stress_next_30d

Binary Classification

0 → No Liquidity Stress

1 → Liquidity Stress
Feature Engineering Strategy

Raw transaction data rarely captures customer behavior effectively.

The core of this project was transforming monthly transactions into meaningful behavioral indicators.

Over 300 engineered features were generated.

Statistical Features
Total Transaction Value
Mean
Median
Maximum
Minimum
Standard Deviation
Temporal Features

Customer behavior across six months was summarized using

Linear Trend Slopes
Growth Rates
Percentage Change
Rolling Averages
Recent vs Historical Activity

These capture how customer behavior evolves over time rather than relying on isolated monthly snapshots.

Financial Behaviour Features

The project derives higher-level financial indicators such as

Net Cash Flow
Withdrawal-to-Deposit Ratio
Spending Intensity
Liquidity Buffer
Balance Stability
Financial Health Score

These engineered variables significantly improve predictive performance by representing customer financial resilience.

Activity Features

Additional indicators include

Zero-Activity Months
Transaction Consistency
Financial Volatility
Customer Activity Stability
Behavioral Drift
Machine Learning Pipeline

The project follows a production-style machine learning workflow.

Raw Data
      │
      ▼
Data Cleaning
      │
      ▼
Feature Engineering
      │
      ▼
Categorical Encoding
      │
      ▼
Feature Selection
      │
      ▼
Cross Validation
      │
      ▼
Hyperparameter Optimization
      │
      ▼
Model Training
      │
      ▼
Evaluation
      │
      ▼
Prediction
      │
      ▼
Model Serialization
Model Development

The final model was built using LightGBM, a gradient boosting framework designed for structured tabular datasets.

Reasons for choosing LightGBM include:

Fast training speed
Efficient memory usage
Excellent performance on structured data
Native handling of missing values
Strong generalization capability
Feature importance analysis
Hyperparameter Optimization

Model hyperparameters were optimized using Optuna.

The optimization process automatically searched for the best-performing values for parameters including:

Learning Rate
Number of Leaves
Maximum Tree Depth
Feature Fraction
Bagging Fraction
Minimum Child Samples
L1 Regularization
L2 Regularization

This resulted in improved probability calibration and overall predictive performance.

Model Validation

To reduce overfitting and improve robustness, the model was trained using

5-Fold Stratified Cross Validation

Benefits include

Balanced class distribution
Reliable validation scores
Reduced variance
Better model generalization
Model Evaluation

Performance was evaluated using

Log Loss

Measures the quality of predicted probabilities.

Lower is better.

ROC-AUC

Measures the model's ability to rank high-risk customers above low-risk customers.

Higher is better.

Business Insights

One of the strengths of this project is the ability to transform raw transaction histories into actionable financial intelligence.

The model identifies several behavioral patterns commonly associated with future liquidity stress.

Examples include

Declining account balances
Increasing withdrawal frequency
Reduced deposits
Lower incoming transfers
Increased spending relative to income
Greater financial volatility
Irregular transaction behavior
Reduced customer financial activity

These patterns frequently emerge weeks before formal financial distress becomes apparent.

Repository Structure
Mobile-Money-Liquidity-Stress/
│
├── data/
│   ├── Train.csv
│   ├── Test.csv
│   ├── train_feature_engineered.csv
│   ├── test_feature_engineered.csv
│   └── data_dictionary.csv
│
├── notebooks/
│   ├── 01_Data_Exploration.ipynb
│   ├── 02_Data_Cleaning.ipynb
│   ├── 03_Feature_Engineering.ipynb
│   ├── 04_Model_Training.ipynb
│   ├── 05_Hyperparameter_Optimization.ipynb
│   └── 06_Model_Evaluation.ipynb
│
├── models/
│   └── lgbm_model.joblib
│
├── submissions/
│   └── submission.csv
│
├── requirements.txt
├── README.md
└── LICENSE
Technologies Used
Python
Pandas
NumPy
Scikit-learn
LightGBM
Optuna
Joblib
Matplotlib
Key Engineering Decisions

✔ Combined train and test datasets during feature engineering to maintain identical transformations.

✔ Automatically generated temporal features across six months rather than manually engineering each variable.

✔ Used Stratified Cross Validation to preserve class balance during training.

✔ Tuned model hyperparameters using Bayesian Optimization (Optuna) instead of manual search.

✔ Optimized predicted probabilities rather than only classification accuracy due to the importance of Log Loss.

✔ Serialized the trained model using Joblib for reproducible inference and deployment.

Future Improvements

Potential enhancements include

Ensemble Learning (LightGBM + CatBoost + XGBoost)
SHAP Explainability
Time-Series Cross Validation
Automated Feature Selection
Drift Detection
Model Monitoring Dashboard
REST API Deployment using FastAPI
Docker Containerization
CI/CD Integration for Automated Retraining
Lessons Learned

Throughout this project, several important machine learning principles emerged:

Feature engineering often contributes more to predictive performance than increasing model complexity.
Transaction history contains rich behavioral signals that can effectively approximate customer financial health.
Proper cross-validation is critical for obtaining reliable estimates of real-world performance.
Hyperparameter optimization significantly improves both ranking performance and probability calibration.
Building a reproducible, modular pipeline is just as important as achieving strong predictive accuracy.
About This Project

This repository was developed as a demonstration of applied machine learning for financial risk modeling. It showcases an end-to-end workflow encompassing data preprocessing, feature engineering, model optimization, validation, and prediction using structured mobile money transaction data.

The implementation emphasizes reproducibility, modularity, and engineering best practices, making it representative of workflows commonly used in production machine learning systems within the fintech and financial services domains.

 
 
 📊 Feature Engineering Flow Diagram 

Your feature engineering script automatically expands temporal monthly groups into a rich set of robust mathematical indicators to capture user behavior. Below is the structural extraction pipeline:[Raw Input Data: Train.csv / Test.csv]
                   │
                   ▼
     [Group Features by Prefix]
 (paybill, merchantpay, mm_send, etc.)
                   │
                   ▼
     [Statistical Aggregations] ──────────► (Sum, Mean, Std, Max, Min, Median)
                   │
                   ▼
     [Vectorized Trend Tracking] ─────────► (Linear Regression Trend Slope)
                   │
                   ▼
     [Relative Change Indicators] ────────► (Percentage Change & Growth Ratio)
                   │
                   ▼
     [Temporal Phase Shifts] ─────────────► (Recent vs. Older Mean Behaviour)
                   │
                   ▼
     [Volatility & Stability] ────────────► (Rolling 3-Month Averages & Coeff. of Variation)
                   │
                   ▼
     [Transactional Absences] ────────────► (Count Months with Zero Activity)
                   │
                   ▼
     [Domain-Specific Financial Ratios] ──► (Withdraw/Deposit, Sent/Received, Balance/Income)
                   │
                   ▼
     [Macro Health Indicators] ───────────► (Net Cashflow, Spending Intensity, Liquidity Buffer)
                   │
                   ▼
       [Dataset Post-Processing] ─────────► (Inf/NaN Handling, Median Imputation, Label Encoding)


       
🧠 Model Training Architecture Diagram

The architecture relies on a rigorous 5-Fold Stratified Cross-Validation framework driving an optimized LightGBM Classifier.       [Feature Engineered Train Data (40,000 Rows × 484 Features)]
                                     │
                 ┌───────────────────┴───────────────────┐
                 ▼ (Stratified K-Fold Splits: 5 Folds)   ▼
        ┌────────────────────────────────────────────────────────┐
        │ Fold 1  │  Fold 2  │  Fold 3  │  Fold 4  │  Fold 5     │
        └────────────────────────────────────────────────────────┘
            │                                          │
            ▼ (Train on 4 Folds)                       ▼ (Validate on 1 Fold)
    ┌──────────────────────────────┐           ┌──────────────────────────────┐
    │     Training Subset          │           │     Validation Subset        │
    │     (32,000 Rows)            │           │     (8,000 Rows)             │
    └──────────────────────────────┘           └──────────────────────────────┘
            │                                          │
            ▼                                          ▼
   [LightGBM Classification]                    [Out-of-Fold (OOF) Prediction]
   • num_leaves, learning_rate                  • Evaluate: ROC AUC & LogLoss
   • Early Stopping (100 rounds)
            │
            ▼
    [Final Inference Engine] ─────────────────► [Averaged Test Predictions]
   (Ensemble of 5 Fold-Models)                  (30,000 Rows Test Submission)
