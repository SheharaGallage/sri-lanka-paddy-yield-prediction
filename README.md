# Sri Lanka Paddy Yield Prediction

This project predicts the paddy yield (kg per hectare) of a district in Sri Lanka for the next Maha or Yala season. It uses past yields, area sown, rainfall and temperature.

## Dataset

2,274 records from 25 districts, 1979 to 2026.

- Dataset: [sri_lanka_paddy_yield.csv](https://github.com/SheharaGallage/sri-lanka-paddy-yield-prediction/blob/main/data/processed/sri_lanka_paddy_yield.csv)
- Data card: [data/README.md](data/README.md)

## Setup (Windows, Python 3.12)

```powershell
git clone https://github.com/SheharaGallage/sri-lanka-paddy-yield-prediction.git
cd sri-lanka-paddy-yield-prediction
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```

## Run the app

```powershell
.venv\Scripts\python -m streamlit run app\app.py
```

Then open http://localhost:8501. The trained models are already in the `models` folder.

## Run the other steps (optional)

```powershell
.venv\Scripts\python src\preprocessing.py   # clean the paddy data
.venv\Scripts\python src\add_weather.py     # add rainfall and temperature
.venv\Scripts\python src\train.py           # train the models (about 3 minutes)
.venv\Scripts\python src\evaluate.py        # test results and charts
```

## Results

The main model is a voting ensemble, which averages CatBoost and Linear Regression. Linear Regression is the baseline. The models were trained on data up to 2018 and tested on 2019 to 2026.

| Model | MAE (kg/ha) | R² |
|---|---|---|
| Same as last year | 585 | 0.343 |
| Linear Regression | 455 | 0.560 |
| CatBoost | 480 | 0.528 |
| Voting ensemble | 460 | 0.553 |

The ensemble was slightly better than Linear Regression in validation, but about the same on the test years. The largest errors were in 2021/22, when yields dropped during the fertiliser import ban.

## Deployment

- Online app: https://sri-lanka-paddy-yield-prediction-l4d75lrz7apphukgeq5xrr.streamlit.app/
- It also runs locally with the command above. If the online app is asleep, click the button to wake it up.

## Data sources

- [Department of Census and Statistics, Sri Lanka](https://www.statistics.gov.lk/Agriculture/StaticalInformation/PaddyStatistics)
- [Open-Meteo Historical Weather API](https://open-meteo.com/)
