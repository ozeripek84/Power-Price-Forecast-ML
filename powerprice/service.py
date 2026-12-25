"""A small web service around the small model. Start it with: uv run powerprice serve"""

from __future__ import annotations

from datetime import date
from functools import cache

import holidays
from fastapi import FastAPI
from pydantic import BaseModel, ConfigDict, Field

from . import webmodel

app = FastAPI(title="Day-ahead power price", description="Demonstration only. Not financial advice.")


class Day(BaseModel):
    """What is known at noon about the day to be forecast. Impossible values are refused with an error."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    day: date = Field(description="delivery day")
    wind: float = Field(ge=0, le=120, description="forecast of German wind power, daily mean in GW")
    solar: float = Field(ge=0, le=60, description="forecast of German solar power, daily mean in GW")
    load: float = Field(ge=20, le=100, description="forecast of German demand, daily mean in GW")
    price_yesterday: float = Field(ge=-500, le=4000, description="mean price of the day before, EUR/MWh")
    price_week: float = Field(ge=-500, le=4000, description="mean price of the past seven days, EUR/MWh")


class Hour(BaseModel):
    hour: int
    low: float
    middle: float
    high: float


class Forecast(BaseModel):
    day: date
    unit: str = "EUR/MWh"
    band: str = "low to high should hold the real price in 80% of the hours"
    warnings: list[str]
    hours: list[Hour]


@cache
def model() -> dict:
    return webmodel.load()


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": model()["about"]}


@app.post("/forecast")
def forecast(d: Day) -> Forecast:
    inputs = d.model_dump(exclude={"day"})
    warnings = [
        f"{k}={inputs[k]:g} lies outside the training range {low:g} to {high:g}; do not trust the result"
        for k, (low, _, high) in model()["limits"].items()
        if not low <= inputs[k] <= high
    ]
    closed = d.day in holidays.country_holidays("DE", years=d.day.year)
    rows = webmodel.predict(
        model(), inputs | {"weekday": d.day.weekday(), "holiday": int(closed), "month": d.day.month}
    )
    hours = [
        Hour(hour=h, low=round(a, 2), middle=round(b, 2), high=round(c, 2))
        for h, (a, b, c) in enumerate(rows)
    ]
    return Forecast(day=d.day, warnings=warnings, hours=hours)
