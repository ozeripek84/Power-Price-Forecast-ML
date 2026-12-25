import pytest
from fastapi.testclient import TestClient

from powerprice.service import app

client = TestClient(app)
GOOD = {"day": "2026-05-13", "wind": 15, "solar": 10, "load": 55, "price_yesterday": 85, "price_week": 80}


def test_a_good_day_gives_24_ordered_hours():
    r = client.post("/forecast", json=GOOD)
    assert r.status_code == 200, r.text
    hours = r.json()["hours"]
    assert [h["hour"] for h in hours] == list(range(24))
    assert all(h["low"] <= h["middle"] <= h["high"] for h in hours) and r.json()["warnings"] == []


@pytest.mark.parametrize(
    "change",
    [
        {"wind": -1},
        {"wind": 500},
        {"load": 0},
        {"day": "soon"},
        {"solar": None},
        {"gas": 30},
        {"wind": "NaN"},
    ],
)
def test_impossible_input_is_refused(change):
    assert client.post("/forecast", json=GOOD | change).status_code == 422


def test_unusual_input_gets_a_warning():
    r = client.post("/forecast", json=GOOD | {"wind": 80}).json()
    assert len(r["warnings"]) == 1 and "wind=80" in r["warnings"][0]


def test_health():
    assert client.get("/health").json()["status"] == "ok"
