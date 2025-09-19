import logging
import os

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# Configuration
MODEL_PATH = os.getenv("MODEL_PATH", "models/california_housing_model.pkl")
SCALER_PATH = os.getenv("SCALER_PATH", "models/scaler.pkl")

# Global variable for the model
model = None
scaler = None


# Load Model and Scaler
def load_model():
    global model, scaler
    try:
        model = joblib.load(MODEL_PATH)
        scaler = joblib.load(SCALER_PATH)
        logging.info(f"Model loaded from {MODEL_PATH}")
        logging.info(f"Scaler loaded from {SCALER_PATH}")
    except FileNotFoundError as e:
        logging.error(f"Error loading model or scaler: {e}. Make sure model_engineering.py has run.")
    except Exception as e:
        logging.error(f"An unexpected error occurred while loading model/scaler: {e}")


# FastAPI Application
app = FastAPI(
    title="California Housing Price Prediction API",
    description="API for predicting California housing prices using a trained ML model.",
    version="1.0.0",
)

# Pydantic Model for Request Body
class HousingFeatures(BaseModel):
    MedInc: float
    HouseAge: float
    AveRooms: float
    AveBedrms: float
    Population: float
    AveOccup: float
    Latitude: float
    Longitude: float

# Routes
@app.get("/health", summary="Health Check")
async def health_check():
    """
    Checks if the API is running and the model/scaler are loaded.
    """
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Model or scaler not loaded yet.")
    return {"status": "ok", "model_loaded": model is not None, "scaler_loaded": scaler is not None}

@app.post("/predict", summary="Predict Housing Price")
async def predict_housing_price(features: HousingFeatures):
    """
    Predicts the median house value based on input features.
    """
    if model is None or scaler is None:
        raise HTTPException(status_code=503, detail="Model or scaler not loaded. Cannot make predictions.")

    try:
        # Convert Pydantic model to a pandas DataFrame
        input_df = pd.DataFrame([features.model_dump()])

        # Ensure feature order matches training order (important for StandardScaler)
        # Assuming the order is consistent based on data_engineering.py output
        expected_features = [
            'MedInc', 'HouseAge', 'AveRooms', 'AveBedrms',
            'Population', 'AveOccup', 'Latitude', 'Longitude'
        ]
        input_df = input_df[expected_features]

        # Scale the input features
        scaled_features = scaler.transform(input_df)

        # Make prediction
        prediction = model.predict(scaled_features)[0]

        return {"prediction": float(prediction)}
    except Exception as e:
        logging.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction error: {str(e)}")

@app.post("/reload-model", summary="Reload model")
async def reload_model():
    """
    Reloads the model if it exists.
    """
    load_model()
    return {"status": "success", "message": "Model reloaded"}

@app.on_event("startup")
async def startup_event():
    load_model()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host=os.getenv("API_HOST", "0.0.0.0"), port=int(os.getenv("API_PORT", 8000)))
