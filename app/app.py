# Streamlit app: predicts paddy yield for the next season in a district.
# Run with: streamlit run app/app.py

import sys
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from catboost import CatBoostRegressor

# The app reuses features.py, which is in the src folder
ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT / "src"))
from features import DATA_FILE, FEATURES, TARGET, add_features


# Load the data and models once, not every time the user clicks something
@st.cache_resource
def load_files():
    data = pd.read_csv(DATA_FILE)
    linear = joblib.load(ROOT / "models" / "linear_regression.joblib")
    catboost = CatBoostRegressor().load_model(ROOT / "models" / "catboost_model.cbm")
    return data, linear, catboost


data, linear, catboost = load_files()

st.title("Sri Lanka Paddy Yield Prediction")
st.write("Predict the paddy yield of a district for the next season.")

# 1. The user chooses a district and season
district = st.selectbox("District", sorted(data["district"].unique()))
season = st.selectbox("Season", ["Maha", "Yala"])

# The year to predict is the one after the last year in the data
year = int(data[data["season"] == season]["year"].max()) + 1
history = data[(data["district"] == district) & (data["season"] == season)]

# The model needs last year's yield. Jaffna has no recent Yala data.
if year - 1 not in history["year"].values:
    st.warning(f"There is no recent {season} data for {district}, so it cannot be predicted.")
    st.stop()

# 2. The user enters the conditions. The boxes start with the 10-year average.
normal = history[history["year"] >= year - 10].mean(numeric_only=True)
st.subheader(f"Conditions for {season} {year}")
st.caption("The starting values are the averages of the last 10 years.")
area = st.number_input("Area sown (hectares)", min_value=1.0,
                       value=round(normal["area_sown_ha"], 1), key=f"area {district} {season}")
rainfall = st.number_input("Total rainfall in the season (mm)", min_value=0.0,
                           value=round(normal["rainfall_mm"], 1), key=f"rain {district} {season}")
temperature = st.number_input("Average temperature (°C)", min_value=10.0, max_value=40.0,
                              value=round(normal["avg_temp_c"], 1), key=f"temp {district} {season}")

if st.button("Predict yield"):
    # 3. Add the new season to the old data, so the past yields can be calculated.
    # Its yield is empty because that is what we want to predict.
    new_row = pd.DataFrame([{
        "district": district, "year": year, "season": season, "area_sown_ha": area,
        "rainfall_mm": rainfall, "avg_temp_c": temperature, TARGET: None,
    }]).astype({TARGET: float})
    row = add_features(pd.concat([data, new_row])).tail(1)

    # For Maha, the Yala just before it is not in the data yet.
    # Use the national average of last year's same season instead.
    last_year = data[(data["season"] == season) & (data["year"] == year - 1)]
    row = row.fillna({"national_prev_season": last_year[TARGET].mean()})

    # 4. Voting ensemble: the average of the two models
    prediction = (linear.predict(row[FEATURES])[0] + catboost.predict(row[FEATURES])[0]) / 2

    # 5. Show the result and compare it with the last 5 years
    average = row["yield_avg_5yr"].iloc[0]
    change = (prediction - average) / average * 100
    st.subheader("Result")
    st.metric("Predicted yield", f"{prediction:,.0f} kg/ha", f"{change:+.1f}% vs 5-year average")
    st.write(f"Expected harvest from {area:,.0f} ha sown: about "
             f"**{prediction * area / 1000:,.0f} tonnes**, if all of it is harvested.")
    st.caption("On the test years, predictions were wrong by about 460 kg/ha on average.")

    # 6. Show the past yields as a chart
    st.subheader(f"Past {season} yields in {district} (kg/ha)")
    past = history[history["year"] >= year - 15]
    st.line_chart(past.assign(year=past["year"].astype(str)), x="year", y=TARGET,
                  x_label="Harvest year", y_label="Yield (kg/ha)")
