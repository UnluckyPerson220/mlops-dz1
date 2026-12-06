import pickle
from contextlib import asynccontextmanager
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.schema import FEATURES, NUMERIC_FEATURES
from src.settings import get_model_path

model = None


class PredictRequest(BaseModel):
    snapshot_date: str = Field(..., examples=["2026-09-17"])
    latitude: float = Field(..., examples=[51.5111])
    longitude: float = Field(..., examples=[-0.19825])
    accommodates: int = Field(..., examples=[2])
    bathrooms: Optional[float] = Field(None, examples=[1.0])
    bedrooms: Optional[float] = Field(None, examples=[1.0])
    beds: Optional[float] = Field(None, examples=[1.0])
    minimum_nights: Optional[float] = Field(None, examples=[4.0])
    neighbourhood_cleansed: str = Field(..., examples=["Kensington and Chelsea"])
    property_type: str = Field(..., examples=["Entire rental unit"])
    room_type: str = Field(..., examples=["Entire home/apt"])


class PredictResponse(BaseModel):
    predicted_price: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    global model
    path = get_model_path()
    if not path.is_file():
        raise RuntimeError(
            f"Файл модели не найден: {path}. Сначала должен завершиться сервис train."
        )
    with path.open("rb") as file:
        model = pickle.load(file)
    yield
    model = None


app = FastAPI(title="Прогноз цены объявления", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=PredictResponse)
def predict(payload: PredictRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Модель ещё не загружена")
    frame = pd.DataFrame([payload.model_dump()])
    for column in NUMERIC_FEATURES:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    frame = frame[FEATURES]
    predicted = float(model.predict(frame)[0])
    return PredictResponse(predicted_price=round(predicted, 2))
