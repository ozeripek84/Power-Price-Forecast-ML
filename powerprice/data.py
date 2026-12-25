"""Download the public series and turn them into one table of days by hours.

Nothing here needs an account or a key, and nothing that is downloaded goes into the repository.
"""

from __future__ import annotations

import io
import json
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import numpy as np
import pandas as pd

from .config import DATA, HISTORY_START, OWN_FORECAST, PLACES, TZ, WEATHER_START

SMARD = "https://www.smard.de/app/chart_data"
ELIA = "https://opendata.elia.be/api/explore/v2.1/catalog/datasets"
WEATHER = "https://single-runs-api.open-meteo.com/v1/forecast"

# our name: (SMARD filter, region)
SMARD_SERIES = {
    "price_de": (4169, "DE-LU"),
    "price_be": (4996, "DE-LU"),
    "price_no2": (4997, "DE-LU"),  # southern Norway: only used as the wrong history in a control
    "load_fc_de": (411, "DE"),
    "wind_on_tso_de": (123, "DE"),
    "wind_off_tso_de": (3791, "DE"),
    "solar_tso_de": (125, "DE"),
    "wind_on_actual_de": (4067, "DE"),
    "wind_off_actual_de": (1225, "DE"),
    "solar_actual_de": (4068, "DE"),
}
WEATHER_VARS = ["wind_speed_100m", "shortwave_radiation", "temperature_2m"]


def _get(client: httpx.Client, url: str, params=None, tries: int = 6, ok=(200,)) -> httpx.Response:
    attempt = 0
    while attempt < tries:
        try:
            r = client.get(url, params=params)
            if r.status_code in ok:
                return r
            if r.status_code == 429 and "aily" not in r.text:  # the free hourly quota: wait, do not give up
                time.sleep(60)
                continue
            if r.status_code not in (408, 429, 500, 502, 503, 504):
                r.raise_for_status()
        except httpx.TransportError:
            pass
        time.sleep(min(60, 2**attempt))
        attempt += 1
    raise RuntimeError(f"no answer after {tries} tries: {url}")


def _client() -> httpx.Client:
    return httpx.Client(
        timeout=90, follow_redirects=True, headers={"User-Agent": "powerprice research script"}
    )


def smard(name: str, start: pd.Timestamp = HISTORY_START) -> pd.Series:
    """Hourly series in UTC. From October 2025 the auction clears quarter-hours; SMARD averages them."""
    code, region = SMARD_SERIES[name]
    with _client() as c, ThreadPoolExecutor(8) as pool:
        weeks = _get(c, f"{SMARD}/{code}/{region}/index_hour.json").json()["timestamps"]
        first = start.tz_localize(TZ).timestamp() * 1000 - 8 * 86_400_000
        urls = [f"{SMARD}/{code}/{region}/{code}_{region}_hour_{w}.json" for w in weeks if w >= first]
        parts = pool.map(lambda u: _get(c, u).json()["series"], urls)
        rows = [x for part in parts for x in part]
    s = pd.Series(dict(rows), dtype=float).sort_index()
    s.index = pd.to_datetime(s.index, unit="ms", utc=True)
    return s.rename(name)


def elia(start: pd.Timestamp = WEATHER_START) -> pd.DataFrame:
    """Belgian load, wind and solar with the 11:00 forecast and the evening forecast side by side."""
    day = (start - pd.Timedelta(days=8)).strftime("%Y-%m-%d")

    def export(c, dataset, select, where=""):
        q = {
            "select": f"datetime,{select}",
            "where": f"datetime>='{day}'" + (f" and {where}" if where else ""),
            "group_by": "datetime",
            "delimiter": ";",
        }
        text = _get(c, f"{ELIA}/{dataset}/exports/csv", q).text
        df = pd.read_csv(io.StringIO(text), sep=";")
        df["datetime"] = pd.to_datetime(df["datetime"], utc=True)
        return df.set_index("datetime").sort_index()

    with _client() as c:
        wind = export(
            c, "ods031",
            "sum(dayahead11hforecast) as wind_11h_be,sum(dayaheadforecast) as wind_18h_be,"
            "sum(measured) as wind_actual_be",
        )  # fmt: skip
        solar = [
            export(
                c, dataset,
                "sum(dayahead11hforecast) as solar_11h_be,sum(dayaheadforecast) as solar_18h_be,"
                f"sum({measured}) as solar_actual_be",
                where,
            )
            for dataset, measured, where in (
                ("ods032", "measured", "region='Belgium'"),
                ("ods209", "measured_upscaled", "region='Belgium' and gridconnectiontype='Total'"),
            )
        ]  # fmt: skip
        load = export(c, "ods001", "sum(dayaheadforecast) as load_fc_be")
    solar = pd.concat(solar)
    solar = solar[~solar.index.duplicated()].sort_index()
    return pd.concat([wind, solar, load], axis=1).resample("1h").mean()


def weather(days: pd.DatetimeIndex) -> pd.DataFrame:
    """For every delivery day: the ECMWF run that started at 00:00 UTC on the day before.

    That run is what a trader can have before the noon gate. Finished days are kept on disk, so a broken
    download goes on where it stopped.
    """
    folder = DATA / "weather"
    folder.mkdir(parents=True, exist_ok=True)

    def one(day: pd.Timestamp):
        path = folder / f"{day:%Y-%m-%d}.json"
        if not path.exists():
            for back in (1, 2, 3):  # if a run is missing from the archive, take the one before it
                q = {
                    "latitude": ",".join(str(p[1]) for p in PLACES),
                    "longitude": ",".join(str(p[2]) for p in PLACES),
                    "hourly": ",".join(WEATHER_VARS),
                    "models": "ecmwf_ifs",
                    "run": (day - pd.Timedelta(days=back)).strftime("%Y-%m-%dT00:00"),
                    "forecast_days": back + 1,
                    "timezone": "UTC",
                    "wind_speed_unit": "ms",
                }
                r = _get(c, WEATHER, q, ok=(200, 400))
                if r.status_code == 200:
                    path.write_text(json.dumps([p["hourly"] for p in r.json()]))
                    break
            else:
                raise RuntimeError(f"no weather run for {day:%Y-%m-%d}")
        return json.loads(path.read_text())

    frames = []
    with _client() as c, ThreadPoolExecutor(4) as pool:
        for day, places in zip(days, pool.map(one, days), strict=True):
            index = pd.to_datetime(places[0]["time"], utc=True)
            cols = {
                f"{short}_{name}": p[var]
                for (name, _, _), p in zip(PLACES, places, strict=True)
                for var, short in zip(WEATHER_VARS, ("wind", "sun", "temp"), strict=True)
            }
            local = index.tz_convert(TZ)
            df = pd.DataFrame(cols, index=index)
            frames.append(df[local.normalize().tz_localize(None) == day])
    return pd.concat(frames).astype(float)


def to_days(s: pd.Series) -> pd.DataFrame:
    """UTC hours to a table of local days by 24 hours.

    The hour that is missing in March is the mean of its neighbours; the double hour in October is averaged.
    """
    local = s.index.tz_convert(TZ)
    t = pd.DataFrame({"day": local.normalize().tz_localize(None), "hour": local.hour, "v": s.to_numpy()})
    wide = t.pivot_table(index="day", columns="hour", values="v", aggfunc="mean", dropna=False)
    wide = wide.reindex(columns=range(24))
    spring = wide[2].isna() & wide[1].notna() & wide[3].notna()
    wide.loc[spring, 2] = (wide.loc[spring, 1] + wide.loc[spring, 3]) / 2
    return wide


def tidy(hourly: pd.DataFrame) -> pd.DataFrame:
    """Onshore and offshore wind become one series."""
    for kind in ("tso", "actual"):
        hourly[f"wind_{kind}_de"] = hourly[f"wind_on_{kind}_de"] + hourly[f"wind_off_{kind}_de"]
    return hourly.drop(columns=[c for c in hourly if c.startswith(("wind_on_", "wind_off_"))])


def download_market() -> None:
    """Prices, load, wind and solar from SMARD and Elia. A few minutes."""
    DATA.mkdir(exist_ok=True)
    hourly = tidy(pd.concat([smard(n) for n in SMARD_SERIES], axis=1))
    hourly.join(elia(), how="outer").to_parquet(DATA / "market.parquet")


def download_weather(until: pd.Timestamp | None = None) -> None:
    """One weather run per day since 2024. About half an hour, and most of the free daily quota."""
    until = until or pd.Timestamp.now(TZ).tz_localize(None).normalize()
    weather(pd.date_range(WEATHER_START, until)).to_parquet(DATA / "weather.parquet")


def load(weather: bool = False) -> dict[str, pd.DataFrame]:
    """Every series as a table of days by hours.

    Our own wind and solar forecast is stored in the repository, so the weather is only needed to rebuild it.
    """
    path = DATA / "market.parquet"
    if not path.exists():
        raise FileNotFoundError("no data yet; run: uv run powerprice download")
    hourly = pd.read_parquet(path)
    if weather:
        hourly = hourly.join(pd.read_parquet(DATA / "weather.parquet"), how="outer")
    days = {c: to_days(hourly[c]) for c in hourly}
    if OWN_FORECAST.exists():
        own = pd.read_parquet(OWN_FORECAST)
        days |= {c: own[c].unstack().astype(float) for c in own}
    index = pd.date_range(min(d.index[0] for d in days.values()), max(d.index[-1] for d in days.values()))
    return {c: d.reindex(index).astype(np.float64) for c, d in days.items()}
