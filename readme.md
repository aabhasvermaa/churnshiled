# ChurnShield: Customer Retention Prediction Engine

## Project Overview
An end-to-end machine learning pipeline that predicts whether a Telecom customer will cancel their service (Churn). This tool helps businesses identify at-risk customers proactively.

## Workflow
1. ETL: Fetches live data from IBM's repository.
2. Preprocessing: Handles missing values, One-Hot Encoding, and Feature Scaling.
3. Modeling: Trains a Random Forest Classifier (optimized for tabular data).
4. Serialization: Saves the trained model (churn_model.pkl) for future API deployment.

## Key Metrics
* Precision/Recall: Focused on identifying 'True Positives' (Actual Churners).
* Impact: Aims to reduce customer acquisition costs by improving retention.