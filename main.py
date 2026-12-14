from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from catboost import CatBoostRegressor
import pandas as pd

app = FastAPI()

#allow requests
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

#secret key
API_SECRET = "AlishkaAI123!"

#load the model
model = CatBoostRegressor()
model.load_model("alishka.ai_model.cbm")

#exact parametres
FEATURE_COLUMNS = [
    'brand', 'model', 'engine_volume', 'fuel', 'awd', 'leather', 'sunroof',
    'air_suspension', 'climate', 'navigation', 'rear_camera',
    'adaptive_cruise', 'keyless', 'service_book', 'tow_bar',
    'alloy_wheels', 'xenon', 'led', 'year', 'mileage', 'transmission',
    'body_type', 'age', 'gears'
]

#model request params
class CarRequest(BaseModel):
    brand: str
    model: str
    engine_volume: float
    fuel: str
    awd: int
    leather: int
    sunroof: int
    air_suspension: int
    climate: int
    navigation: int
    rear_camera: int
    adaptive_cruise: int
    keyless: int
    service_book: int
    tow_bar: int
    alloy_wheels: int
    xenon: int
    led: int
    year: int
    mileage: int
    transmission: str
    body_type: str
    age: int
    gears: int
    access_code: str  # minimum security

@app.post("/predict")
def predict_price(req: CarRequest):
    # 1. chech the code
    if req.access_code != API_SECRET:
        raise HTTPException(status_code=403, detail="ACCESS DECLINED")

    car_data = req.model_dump(exclude={"access_code"})

    df = pd.DataFrame([car_data])[FEATURE_COLUMNS]


    predicted_price = model.predict(df)[0]

    return {
        "predicted_price": round(float(predicted_price)),
        "currency": "EUR"
    }