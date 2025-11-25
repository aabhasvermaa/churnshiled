import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import joblib

# --- STEP 1: DATA INGESTION ---
def load_data():
    print("Loading Telco Customer Dataset...")
    # Direct raw CSV link from IBM's GitHub
    url = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"
    df = pd.read_csv(url)
    
    # Data Cleaning: 'TotalCharges' has some blank strings
    df['TotalCharges'] = pd.to_numeric(df['TotalCharges'], errors='coerce')
    df.dropna(inplace=True)
    
    print(f"Data Loaded. Shape: {df.shape}")
    return df

# --- STEP 2: PREPROCESSING ---
def preprocess_data(df):
    print("Preprocessing Features...")
    
    # Drop irrelevant ID column
    df = df.drop('customerID', axis=1)
    
    # Encode Target Variable (Yes/No -> 1/0)
    le = LabelEncoder()
    df['Churn'] = le.fit_transform(df['Churn'])
    
    # One-Hot Encode Categorical Variables
    df = pd.get_dummies(df, drop_first=True)
    
    # Split Data
    X = df.drop('Churn', axis=1)
    y = df['Churn']
    
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale Numerical Features
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    return X_train, X_test, y_train, y_test, scaler

# --- STEP 3: MODEL TRAINING ---
def train_model(X_train, y_train):
    print("Training Random Forest Classifier...")
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    return model

# --- EXECUTION ---
if __name__ == "__main__":
    # 1. Load
    df = load_data()
    
    # 2. Process
    X_train, X_test, y_train, y_test, scaler = preprocess_data(df)
    
    # 3. Train
    model = train_model(X_train, y_train)
    
    # 4. Evaluate
    print("\nModel Evaluation:")
    predictions = model.predict(X_test)
    print(classification_report(y_test, predictions))
    
    # 5. Save Artifacts (The "Deployment" aspect)
    joblib.dump(model, "churn_model.pkl")
    joblib.dump(scaler, "scaler.pkl")
    print("Model & Scaler saved for production!")