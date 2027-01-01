# Data card: Sri Lanka Paddy Yield and Weather (1979–2026)

Paddy yield, area sown and seasonal weather for the 25 districts of Sri Lanka. Each row is one district in one growing season (Maha or Yala).

**File:** [`processed/sri_lanka_paddy_yield.csv`](processed/sri_lanka_paddy_yield.csv)

| | |
|---|---|
| Records | 2,274 (1,178 Maha and 1,096 Yala) |
| Districts | 25 |
| Period | Maha 1978/79 to 2025/26, Yala 1979 to 2025 |
| Missing values | None (incomplete rows were removed) |
| Intended use | Predicting paddy yield (regression) |

## Columns

| Column | Type | Unit | Description |
|---|---|---|---|
| `district` | text | – | District name |
| `year` | integer | – | Harvest year. Maha 2019/2020 is stored as 2020 |
| `season` | text | – | `Maha` or `Yala` |
| `area_sown_ha` | number | hectares | Total area sown with paddy |
| `rainfall_mm` | number | mm | Total rainfall in the season |
| `avg_temp_c` | number | °C | Average temperature in the season |
| `yield_kg_ha` | number | kg per hectare | Average paddy yield (the prediction target) |

Weather months: Maha is September to March, and Yala is May to August. April is not used.

## Sources

- **Yield and area sown:** Department of Census and Statistics, Sri Lanka, [Paddy Statistics](https://www.statistics.gov.lk/Agriculture/StaticalInformation/PaddyStatistics). Downloaded on 1 January 2027. The original Excel files are in [`raw/`](raw/).
- **Rainfall and temperature:** [Open-Meteo Historical Weather API](https://open-meteo.com/en/docs/historical-weather-api), based on ERA5 reanalysis data from Copernicus/ECMWF. Monthly values are in [`raw/weather_monthly.csv`](raw/weather_monthly.csv).

## How the data was prepared

1. Converted four wide Excel tables into one table with a row for each district and season.
2. Used the "Total" figures, which combine major irrigation, minor irrigation and rainfed paddy.
3. Corrected a year label ("2000/2021" to 2020/2021) and different spellings of Kilinochchi.
4. Removed the national total and two irrigation schemes (Udawalawe and Mahaweli H), which are not districts.
5. Removed 85 rows with a missing yield or area sown, and 16 rows with a yield of zero.
6. Added seasonal rainfall and temperature for each district.

The code is in [`preprocessing.py`](../src/preprocessing.py) and [`add_weather.py`](../src/add_weather.py).

## Known limitations

- **Gaps in the north and east:** some seasons are missing, mainly in Jaffna (50 records) and Kilinochchi (70), compared with 95 for most districts.
- **Zero yields:** the 16 removed rows had area sown but zero yield. They were treated as missing, although some may have been real crop losses.
- **Weather is estimated:** values come from a weather model, not rain gauges, and use one point per district.
- **Shared weather grid:** Colombo and Gampaha have identical rainfall because they fall in the same grid square.
- **Missing factors:** fertiliser use, seed variety, soil, pests and flood damage are not included. Yields around 2021 and 2022 were affected by the fertiliser import ban.

## Credit and reuse

Department of Census and Statistics, Sri Lanka, and Open-Meteo when using this dataset. The original data belongs to its providers, and their terms of use apply.
