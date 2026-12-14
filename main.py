from fastapi import FastAPI, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
import os
import secrets
from pydantic import BaseModel
from catboost import CatBoostRegressor
import pandas as pd

app = FastAPI()

API_SECRET = os.environ["API_SECRET"]
if not API_SECRET.strip():
    raise RuntimeError("API_SECRET must be set")


@app.exception_handler(RequestValidationError)
async def invalid_input(request, exc):
    return JSONResponse({"detail": "Invalid car data"}, 422)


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
    if not secrets.compare_digest(req.access_code.encode(), API_SECRET.encode()):
        raise HTTPException(status_code=403, detail="ACCESS DECLINED")

    car_data = req.model_dump(exclude={"access_code"})

    df = pd.DataFrame([car_data])[FEATURE_COLUMNS]


    predicted_price = model.predict(df)[0]

    return {
        "predicted_price": round(float(predicted_price)),
        "currency": "EUR"
    }
