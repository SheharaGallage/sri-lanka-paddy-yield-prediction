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


st.set_page_config(page_title="Paddy Yield Prediction", page_icon="🌾", layout="wide")
data, linear, catboost = load_files()

st.title("🌾 Sri Lanka Paddy Yield Prediction")
st.write("Predict the paddy yield of a district for the next season.")

# 1. The user chooses a district and season in the left panel
st.sidebar.header("Inputs")
district = st.sidebar.selectbox("District", sorted(data["district"].unique()))
season = st.sidebar.selectbox("Season", ["Maha", "Yala"])

# The year to predict is the one after the last year in the data
year = int(data[data["season"] == season]["year"].max()) + 1
history = data[(data["district"] == district) & (data["season"] == season)]

# The model needs last year's yield. Jaffna has no recent Yala data.
if year - 1 not in history["year"].values:
    st.warning(f"There is no recent {season} data for {district}, so it cannot be predicted.")
    st.stop()

# 2. The user enters the conditions. The boxes start with the 10-year average.
normal = history[history["year"] >= year - 10].mean(numeric_only=True)
area = st.sidebar.number_input("Area sown (hectares)", min_value=1.0, format="%.0f", step=100.0,
                               value=round(normal["area_sown_ha"], 0), key=f"area {district} {season}")
rainfall = st.sidebar.number_input("Total rainfall (mm)", min_value=0.0, format="%.0f", step=10.0,
                                   value=round(normal["rainfall_mm"], 0), key=f"rain {district} {season}")
temperature = st.sidebar.number_input("Average temperature (°C)", min_value=10.0, max_value=40.0,
                                      format="%.1f", step=0.1, value=round(normal["avg_temp_c"], 1),
                                      key=f"temp {district} {season}")
st.sidebar.caption("The starting values are the averages of the last 10 years.")
clicked = st.sidebar.button("Predict yield", type="primary", width="stretch")

st.subheader(f"{district}, {season} {year}")

# Past yields for the chart
chart = history[history["year"] >= year - 15][["year", TARGET]]
chart = chart.rename(columns={TARGET: "Actual yield"})
chart["Predicted yield"] = None

if not clicked:
    st.info("Check the inputs on the left, then click **Predict yield**.")
else:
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
    col1, col2, col3 = st.columns(3)
    col1.metric("Predicted yield", f"{prediction:,.0f} kg/ha",
                f"{change:+.1f}% vs 5-year average", border=True, height="stretch")
    col2.metric("5-year average", f"{average:,.0f} kg/ha", border=True, height="stretch")
    col3.metric("Expected harvest", f"{prediction * area / 1000:,.0f} tonnes",
                help="If all of the sown area is harvested", border=True, height="stretch")
    st.caption("On the test years, predictions were wrong by about 460 kg/ha on average.")

    # Add the prediction as the last bar in the chart
    chart.loc[len(data)] = [year, None, prediction]

# 6. Show the past yields and the prediction in one chart
st.write("**Yield by harvest year (kg/ha)**")
chart["year"] = chart["year"].astype(int).astype(str)
st.bar_chart(chart.astype({"Actual yield": float, "Predicted yield": float}), x="year",
             y=["Actual yield", "Predicted yield"], color=["#2a78d6", "#eb6834"],
             x_label="Harvest year", y_label="Yield (kg/ha)")
