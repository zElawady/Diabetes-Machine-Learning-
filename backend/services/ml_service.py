import os
import numpy as np
import tensorflow as tf
import joblib
from models.schemas import DiabetesPredictionInput

class MLService:
    def __init__(self):
        # Determine the path to the model, supporting relative execution
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        self.models_dir = os.path.join(base_dir, 'pretrained_model')
        model_path = os.path.join(self.models_dir, 'my_model.h5')
        
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Deep learning model not found at {model_path}. Please ensure it exists.")
        
        self.model_dl = tf.keras.models.load_model(model_path)
        
        # Load RF, XGB and scaler if they exist
        rf_path = os.path.join(self.models_dir, 'rf_model.pkl')
        xgb_path = os.path.join(self.models_dir, 'xgb_model.pkl')
        scaler_path = os.path.join(self.models_dir, 'scaler.pkl')
        
        self.model_rf = None
        self.model_xgb = None
        self.scaler = None
        
        try:
            if os.path.exists(rf_path):
                self.model_rf = joblib.load(rf_path)
            if os.path.exists(xgb_path):
                self.model_xgb = joblib.load(xgb_path)
            if os.path.exists(scaler_path):
                self.scaler = joblib.load(scaler_path)
        except Exception as e:
            print(f"Warning: Could not load additional models: {e}")
    
    def predict(self, input_data: DiabetesPredictionInput):
        # Convert Pydantic object to feature list matching notebook's order
        features = [
            input_data.Age,
            input_data.Gender,
            input_data.Family_Diabetes,
            input_data.highBP,
            input_data.PhysicallyActive,
            input_data.BMI,
            input_data.Smoking,
            input_data.Alcohol,
            input_data.Sleep,
            input_data.SoundSleep,
            input_data.RegularMedicine,
            input_data.JunkFood,
            input_data.Stress,
            input_data.BPLevel,
            input_data.Pregancies,
            input_data.Pdiabetes,
            input_data.UriationFreq
        ]
        
        # Reshape to (1, number_of_features) for prediction
        feature_array = np.array(features).reshape(1, -1)
        
        # Scale features if scaler is available
        scaled_features = feature_array
        if self.scaler is not None:
            scaled_features = self.scaler.transform(feature_array)
            
        prob = 0.0
        pred_class = 0
        
        model_type = getattr(input_data, 'model_type', 'dl')
        
        if model_type == 'rf' and self.model_rf is not None:
            prob = float(self.model_rf.predict_proba(scaled_features)[0][1])
            pred_class = 1 if prob >= 0.5 else 0
        elif model_type == 'xgb' and self.model_xgb is not None:
            prob = float(self.model_xgb.predict_proba(scaled_features)[0][1])
            pred_class = 1 if prob >= 0.5 else 0
        else: # defalts to DL
            # Use scaled_features since the DL model was trained on normalized data
            prediction_prob = self.model_dl.predict(scaled_features)
            prob = float(prediction_prob[0][0])
            pred_class = 1 if prob >= 0.5 else 0
            model_type = 'dl' # Fallback to dl if others are not loaded
        
        message = "High risk of Diabetes" if pred_class == 1 else "Low risk of Diabetes"
        
        return {
            "prediction": pred_class,
            "probability": prob,
            "message": message,
            "model_used": model_type
        }

ml_service = MLService()
