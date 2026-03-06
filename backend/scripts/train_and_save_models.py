import os
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import MinMaxScaler, LabelEncoder
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb

def train_and_save_models():
    base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
    data_path = os.path.join(base_dir, 'DataSets', 'diabetes_dataset__2019.csv')
    models_dir = os.path.join(base_dir, 'pretrained_model')
    
    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    
    # Preprocessing as per notebook
    df["Diabetic"] = df["Diabetic"].replace(' no', 'no')
    df["Pdiabetes"] = df["Pdiabetes"].replace('0', 'no')
    df["BPLevel"] = df["BPLevel"].replace('normal ', 'normal')
    df["BPLevel"] = df["BPLevel"].replace('High', 'high')
    df["BPLevel"] = df["BPLevel"].replace('Low', 'low')
    df["RegularMedicine"] = df["RegularMedicine"].replace('o', 'no')
    
    # Fix target variable (ensure it's 0 and 1)
    df["Diabetic"] = df["Diabetic"].astype(str).str.strip().map({"no": 0, "yes": 1})
    
    df = df.dropna()
    
    # Get categorical features (excluding Diabetic)
    categorical_features = [col for col in df.select_dtypes(include=['object', 'string', 'category']).columns if col != "Diabetic"]
    
    # We will save the label encoders and scaler to use during inference
    label_encoders = {}
    for col in categorical_features:
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col])
        label_encoders[col] = le
        
    X = df.drop(columns=["Diabetic"])
    y = df["Diabetic"].astype(int)
    
    scaler = MinMaxScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Save the scaler and encoders for inference
    joblib.dump(scaler, os.path.join(models_dir, 'scaler.pkl'))
    joblib.dump(label_encoders, os.path.join(models_dir, 'label_encoders.pkl'))
    
    print("Training Random Forest...")
    # Best params from notebook:
    # Just training a good model since grid search takes too long in script, 
    # we will use the default or reasonable parameters similar to notebook best.
    rf_model = RandomForestClassifier(n_estimators=150, max_depth=10, min_samples_split=2, min_samples_leaf=1)
    rf_model.fit(X_scaled, y)
    
    rf_path = os.path.join(models_dir, 'rf_model.pkl')
    joblib.dump(rf_model, rf_path)
    print(f"Random Forest saved to {rf_path}")
    
    print("Training XGBoost...")
    # Best params approx
    xgb_model = xgb.XGBClassifier(n_estimators=100, max_depth=5, learning_rate=0.1)
    xgb_model.fit(X_scaled, y)
    
    xgb_path = os.path.join(models_dir, 'xgb_model.pkl')
    joblib.dump(xgb_model, xgb_path)
    print(f"XGBoost saved to {xgb_path}")

if __name__ == "__main__":
    train_and_save_models()
