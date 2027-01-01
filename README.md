# Sri Lanka Paddy Yield Prediction

A machine learning project that predicts paddy yield (kg per hectare) for a district and season in Sri Lanka, using area sown, rainfall, temperature and past yields.

Paddy is Sri Lanka's staple crop. Estimating yield can help with planning rice supply and imports.

**Status:** the dataset is complete. Model training and the application are in progress.

## Dataset

2,274 records covering 25 districts from 1979 to 2026, in the Maha and Yala seasons.

- **Dataset:** [sri_lanka_paddy_yield.csv](https://github.com/SheharaGallage/sri-lanka-paddy-yield-prediction/blob/main/data/processed/sri_lanka_paddy_yield.csv)
- **Data card:** [data/README.md](data/README.md), with sources, columns and limitations

## Project structure

```
data/raw/               Original Excel files and monthly weather
data/processed/         Cleaned data and the final dataset
src/preprocessing.py    Cleans the paddy data
src/add_weather.py      Adds rainfall and temperature
```

## Setup

These commands are for Windows PowerShell and need Python 3.12.

```powershell
git clone https://github.com/SheharaGallage/sri-lanka-paddy-yield-prediction.git
cd sri-lanka-paddy-yield-prediction
python -m venv .venv
.venv\Scripts\python -m pip install pandas openpyxl
```

## Create the dataset

```powershell
.venv\Scripts\python src\preprocessing.py
.venv\Scripts\python src\add_weather.py
```

The weather data is already saved in `data/raw`, so nothing needs to be downloaded.

## Data sources

- Department of Census and Statistics, Sri Lanka: [Paddy Statistics](https://www.statistics.gov.lk/Agriculture/StaticalInformation/PaddyStatistics)
- [Open-Meteo](https://open-meteo.com/) Historical Weather API (ERA5)
