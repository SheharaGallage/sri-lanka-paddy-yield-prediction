import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
WEATHER_FILE = ROOT / "data" / "raw" / "weather_monthly.csv"
CLEAN_FILE = ROOT / "data" / "processed" / "paddy_clean.csv"
FINAL_FILE = ROOT / "data" / "processed" / "sri_lanka_paddy_yield.csv"

URL = "https://archive-api.open-meteo.com/v1/archive"
START, END = "1978-09-01", "2026-08-31"

# One point (latitude, longitude) for each district, near its main town
LOCATIONS = {
    "Ampara": (7.28, 81.67), "Anuradhapura": (8.31, 80.40), "Badulla": (6.99, 81.06),
    "Batticaloa": (7.72, 81.70), "Colombo": (6.90, 79.95), "Galle": (6.10, 80.25),
    "Gampaha": (7.09, 80.00), "Hambantota": (6.20, 81.10), "Jaffna": (9.67, 80.02),
    "Kalutara": (6.58, 80.05), "Kandy": (7.29, 80.64), "Kegalle": (7.25, 80.35),
    "Kilinochchi": (9.38, 80.40), "Kurunegala": (7.49, 80.36), "Mannar": (8.90, 80.05),
    "Matale": (7.47, 80.62), "Matara": (5.97, 80.55), "Monaragala": (6.87, 81.35),
    "Mullativu": (9.27, 80.81), "Nuwara Eliya": (6.95, 80.79), "Polonnaruwa": (7.94, 81.00),
    "Puttalam": (8.03, 79.84), "Ratnapura": (6.68, 80.40), "Trincomalee": (8.57, 81.23),
    "Vavuniya": (8.75, 80.50),
}


def download_district(district):
    """Download daily weather for one district and reduce it to monthly values."""
    lat, lon = LOCATIONS[district]
    query = urllib.parse.urlencode({
        "latitude": lat, "longitude": lon, "start_date": START, "end_date": END,
        "daily": "precipitation_sum,temperature_2m_mean",
        "models": "era5_seamless",  # same weather model for every year
        "timezone": "Asia/Colombo",
    })
    for attempt in range(20):
        try:
            with urllib.request.urlopen(f"{URL}?{query}", timeout=90) as response:
                daily = pd.DataFrame(json.load(response)["daily"])
            break
        except urllib.error.HTTPError as error:
            if error.code != 429:  # 429 means "too many requests, wait"
                raise
            print("  Limit reached, waiting 60 seconds...", flush=True)
            time.sleep(60)
    else:
        raise RuntimeError("Still limited. Run the script again later; it will continue.")

    dates = pd.to_datetime(daily["time"])
    monthly = daily.groupby([dates.dt.year.rename("year"), dates.dt.month.rename("month")]).agg(
        rainfall_mm=("precipitation_sum", lambda s: s.sum(skipna=False)),
        avg_temp_c=("temperature_2m_mean", lambda s: s.mean(skipna=False)),
    ).round(2).reset_index()
    monthly.insert(0, "district", district)
    return monthly


def get_weather():
    """Download the districts we do not have yet, saving after each one."""
    weather = pd.read_csv(WEATHER_FILE) if WEATHER_FILE.exists() else pd.DataFrame()
    done = set(weather["district"]) if len(weather) else set()
    for district in LOCATIONS:
        if district not in done:
            print("Downloading", district, flush=True)
            weather = pd.concat([weather, download_district(district)], ignore_index=True)
            weather.to_csv(WEATHER_FILE, index=False)
    return weather


def season_weather(weather):
    """Total rainfall and average temperature for each district and season."""
    weather = weather.copy()
    month = weather["month"]

    # Maha: September to March. Yala: May to August. April is between seasons.
    weather["season"] = None
    weather.loc[(month >= 9) | (month <= 3), "season"] = "Maha"
    weather.loc[month.between(5, 8), "season"] = "Yala"

    # September to December belong to the Maha harvested in the next year
    weather["year"] = weather["year"] + (month >= 9).astype(int)

    return weather.dropna(subset=["season"]).groupby(
        ["district", "year", "season"], as_index=False
    ).agg(
        rainfall_mm=("rainfall_mm", "sum"),
        avg_temp_c=("avg_temp_c", "mean"),
        months=("month", "count"),
    )


if __name__ == "__main__":
    paddy = pd.read_csv(CLEAN_FILE)
    seasons = season_weather(get_weather())
    data = paddy.merge(seasons, on=["district", "year", "season"], how="left",
                       validate="one_to_one")

    # Every Maha must have 7 months of weather and every Yala 4
    expected = data["season"].map({"Maha": 7, "Yala": 4})
    assert (data["months"] == expected).all(), "Some seasons have incomplete weather"

    data = data[["district", "year", "season", "area_sown_ha",
                 "rainfall_mm", "avg_temp_c", "yield_kg_ha"]].round(1)
    data.to_csv(FINAL_FILE, index=False)

    print(data.head())
    print("Rows:", len(data))
    print("Missing values:", data.isna().sum().sum())
    print(data.groupby("season")[["rainfall_mm", "avg_temp_c"]].mean().round(1))
