import os
import joblib
import numpy as np
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from app.schemas import HouseFeatures, PredictionResponse

MODEL_PATH = os.path.join(os.path.dirname(__file__), "model.joblib")
ml_models = {}

@asynccontextmanager
async def lifespan(app: FastAPI):
    if not os.path.exists(MODEL_PATH):
        raise RuntimeError(f"Model file not found at {MODEL_PATH}. Run train.py first.")
    ml_models["house_price"] = joblib.load(MODEL_PATH)
    yield
    ml_models.clear()

app = FastAPI(
    title="California House Price Predictor API",
    description="Predicts median house value for California districts using Scikit-Learn.",
    version="1.0.0",
    lifespan=lifespan,
)

STATIC_DIR = os.path.join(os.path.dirname(__file__), "static")
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

@app.get("/", include_in_schema=False)
def serve_ui():
    return FileResponse(os.path.join(STATIC_DIR, "index.html"))

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "model_loaded": "house_price" in ml_models
    }

@app.post("/predict", response_model=PredictionResponse)
def predict_price(features: HouseFeatures):
    model = ml_models.get("house_price")
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    input_array = np.array([[
        features.med_inc,
        features.house_age,
        features.ave_rooms,
        features.ave_bedrms,
        features.population,
        features.ave_occup,
        features.latitude,
        features.longitude,
    ]])

    prediction_100k = float(model.predict(input_array)[0])
    prediction_usd = round(prediction_100k * 100_000, 2)

    return PredictionResponse(
        predicted_house_price_usd=prediction_usd,
        predicted_value_100k=round(prediction_100k, 4),
    )
