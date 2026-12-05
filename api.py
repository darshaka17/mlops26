"""Prediction API: load an already trained Pipeline at startup."""

import os
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from model_utils import FEATURES, load_model


class Listing(BaseModel):
    latitude: float
    longitude: float
    accommodates: int = Field(ge=1)
    bathrooms: float | None = None
    bedrooms: float | None = None
    beds: float | None = None
    minimum_nights: float | None = None
    neighbourhood_cleansed: str
    property_type: str
    room_type: str


def create_app(model=None, model_path: str | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.model = model if model is not None else load_model(model_path or os.getenv("MODEL_PATH", "/artifacts/model.pkl"))
        yield

    app = FastAPI(title="Listings price prediction", lifespan=lifespan)

    @app.post("/predict")
    def predict(listing: Listing):
        frame = pd.DataFrame([listing.model_dump()])[FEATURES]
        value = float(app.state.model.predict(frame)[0])
        return {"prediction": value}

    return app


app = create_app()
