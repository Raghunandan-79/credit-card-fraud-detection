"""
Credit Card Fraud Detection - Model Training Script
Uses Isolation Forest (Unsupervised Learning) for anomaly detection
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os

def load_data(data_path=None):
    """
    Load credit card transaction data.
    If no path provided, generates synthetic data for demonstration.
    """
    if data_path and os.path.exists(data_path):
        print(f"Loading data from {data_path}...")
        df = pd.read_csv(data_path)
    else:
        print("No data file provided. Generating synthetic data for demonstration...")
        # Generate synthetic credit card transaction data
        np.random.seed(42)
        n_samples = 10000
        
        # Normal transactions (inliers)
        n_normal = int(0.97 * n_samples)
        normal_data = {
            'Time': np.random.uniform(0, 172792, n_normal),
            'V1': np.random.normal(0, 1, n_normal),
            'V2': np.random.normal(0, 1, n_normal),
            'V3': np.random.normal(0, 1, n_normal),
            'V4': np.random.normal(0, 1, n_normal),
            'V5': np.random.normal(0, 1, n_normal),
            'V6': np.random.normal(0, 1, n_normal),
            'V7': np.random.normal(0, 1, n_normal),
            'V8': np.random.normal(0, 1, n_normal),
            'V9': np.random.normal(0, 1, n_normal),
            'V10': np.random.normal(0, 1, n_normal),
            'V11': np.random.normal(0, 1, n_normal),
            'V12': np.random.normal(0, 1, n_normal),
            'V13': np.random.normal(0, 1, n_normal),
            'V14': np.random.normal(0, 1, n_normal),
            'V15': np.random.normal(0, 1, n_normal),
            'V16': np.random.normal(0, 1, n_normal),
            'V17': np.random.normal(0, 1, n_normal),
            'V18': np.random.normal(0, 1, n_normal),
            'V19': np.random.normal(0, 1, n_normal),
            'V20': np.random.normal(0, 1, n_normal),
            'V21': np.random.normal(0, 1, n_normal),
            'V22': np.random.normal(0, 1, n_normal),
            'V23': np.random.normal(0, 1, n_normal),
            'V24': np.random.normal(0, 1, n_normal),
            'V25': np.random.normal(0, 1, n_normal),
            'V26': np.random.normal(0, 1, n_normal),
            'V27': np.random.normal(0, 1, n_normal),
            'V28': np.random.normal(0, 1, n_normal),
            'Amount': np.random.exponential(88, n_normal)
        }
        
        # Fraudulent transactions (outliers)
        n_fraud = n_samples - n_normal
        fraud_data = {
            'Time': np.random.uniform(0, 172792, n_fraud),
            'V1': np.random.normal(2, 2, n_fraud),  # Different distribution
            'V2': np.random.normal(-2, 2, n_fraud),
            'V3': np.random.normal(1.5, 2, n_fraud),
            'V4': np.random.normal(-1.5, 2, n_fraud),
            'V5': np.random.normal(2, 2, n_fraud),
            'V6': np.random.normal(-2, 2, n_fraud),
            'V7': np.random.normal(1.5, 2, n_fraud),
            'V8': np.random.normal(-1.5, 2, n_fraud),
            'V9': np.random.normal(2, 2, n_fraud),
            'V10': np.random.normal(-2, 2, n_fraud),
            'V11': np.random.normal(1.5, 2, n_fraud),
            'V12': np.random.normal(-1.5, 2, n_fraud),
            'V13': np.random.normal(2, 2, n_fraud),
            'V14': np.random.normal(-2, 2, n_fraud),
            'V15': np.random.normal(1.5, 2, n_fraud),
            'V16': np.random.normal(-1.5, 2, n_fraud),
            'V17': np.random.normal(2, 2, n_fraud),
            'V18': np.random.normal(-2, 2, n_fraud),
            'V19': np.random.normal(1.5, 2, n_fraud),
            'V20': np.random.normal(-1.5, 2, n_fraud),
            'V21': np.random.normal(2, 2, n_fraud),
            'V22': np.random.normal(-2, 2, n_fraud),
            'V23': np.random.normal(1.5, 2, n_fraud),
            'V24': np.random.normal(-1.5, 2, n_fraud),
            'V25': np.random.normal(2, 2, n_fraud),
            'V26': np.random.normal(-2, 2, n_fraud),
            'V27': np.random.normal(1.5, 2, n_fraud),
            'V28': np.random.normal(-1.5, 2, n_fraud),
            'Amount': np.random.exponential(200, n_fraud)  # Higher amounts
        }
        
        df_normal = pd.DataFrame(normal_data)
        df_fraud = pd.DataFrame(fraud_data)
        df = pd.concat([df_normal, df_fraud], ignore_index=True)
        
        # Shuffle the dataset
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)
    
    return df

def preprocess_data(df):
    """
    Preprocess the data for model training.
    """
    # Remove Time column as it's not useful for unsupervised learning
    if 'Time' in df.columns:
        df = df.drop('Time', axis=1)
    
    # If Class column exists (for evaluation), separate it
    y = None
    if 'Class' in df.columns:
        y = df['Class']
        df = df.drop('Class', axis=1)
    
    # Scale the features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(df)
    
    return X_scaled, scaler, y

def train_isolation_forest(X, contamination=0.03, random_state=42):
    """
    Train Isolation Forest model for anomaly detection.
    
    Parameters:
    - X: Scaled feature matrix
    - contamination: Expected proportion of outliers (default 0.03 = 3%)
    - random_state: Random seed for reproducibility
    """
    print("Training Isolation Forest model...")
    model = IsolationForest(
        contamination=contamination,
        random_state=random_state,
        n_estimators=100,
        max_samples='auto'
    )
    model.fit(X)
    print("Model training completed!")
    return model

def evaluate_model(model, X, y=None):
    """
    Evaluate the model performance if labels are available.
    """
    predictions = model.predict(X)
    # Convert predictions: -1 (outlier/fraud) -> 1, 1 (inlier/normal) -> 0
    fraud_predictions = (predictions == -1).astype(int)
    
    if y is not None:
        from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
        print("\n" + "="*50)
        print("Model Evaluation Results")
        print("="*50)
        print(f"\nAccuracy: {accuracy_score(y, fraud_predictions):.4f}")
        print("\nConfusion Matrix:")
        print(confusion_matrix(y, fraud_predictions))
        print("\nClassification Report:")
        print(classification_report(y, fraud_predictions, target_names=['Normal', 'Fraud']))
        print("="*50)
    
    return fraud_predictions

def main():
    """
    Main training pipeline.
    """
    print("="*50)
    print("Credit Card Fraud Detection - Model Training")
    print("="*50)
    
    # Load data
    data_path = "data/creditcard.csv"  # Change this to your data path
    df = load_data(data_path)
    
    print(f"\nDataset shape: {df.shape}")
    print(f"Dataset columns: {list(df.columns)}")
    
    # Preprocess data
    X, scaler, y = preprocess_data(df)
    
    # Split data if labels are available
    if y is not None:
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"\nTraining set: {X_train.shape[0]} samples")
        print(f"Test set: {X_test.shape[0]} samples")
    else:
        X_train = X
        X_test = None
        y_test = None
    
    # Train model
    contamination = 0.03  # Expect 3% fraud rate (adjust based on your data)
    model = train_isolation_forest(X_train, contamination=contamination)
    
    # Evaluate on test set if available
    if X_test is not None:
        evaluate_model(model, X_test, y_test)
    
    # Save model and scaler
    os.makedirs("models", exist_ok=True)
    model_path = "models/isolation_forest_model.pkl"
    scaler_path = "models/scaler.pkl"
    
    joblib.dump(model, model_path)
    joblib.dump(scaler, scaler_path)
    print(f"\nModel saved to: {model_path}")
    print(f"Scaler saved to: {scaler_path}")
    
    # Save feature names for reference
    feature_names = [col for col in df.columns if col not in ['Time', 'Class']]
    joblib.dump(feature_names, "models/feature_names.pkl")
    print(f"Feature names saved to: models/feature_names.pkl")
    
    print("\nTraining pipeline completed successfully!")

if __name__ == "__main__":
    main()

