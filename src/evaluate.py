import joblib
import matplotlib.pyplot as plt
import pandas as pd
from catboost import CatBoostRegressor

from features import FEATURES, TARGET, load_data, split_by_time
from train import MODELS, REPORTS, get_scores

_, test = split_by_time(load_data())
linear = joblib.load(MODELS / "linear_regression.joblib")
catboost = CatBoostRegressor().load_model(MODELS / "catboost_model.cbm")

predictions = pd.DataFrame({
    "Same as last year": test["yield_last_year"],
    "Linear Regression": linear.predict(test[FEATURES]),
    "CatBoost": catboost.predict(test[FEATURES]),
})
predictions["Voting ensemble"] = (predictions["Linear Regression"] + predictions["CatBoost"]) / 2

# Scores for all test years, and without the fertiliser ban years
normal = ~test["year"].isin([2021, 2022])
rows = []
for name in predictions:
    rows.append({"model": name, "years": "2019-2026", **get_scores(test[TARGET], predictions[name])})
    rows.append({"model": name, "years": "without 2021-2022",
                 **get_scores(test[TARGET][normal], predictions[name][normal])})
results = pd.DataFrame(rows).round(3).sort_values("years", kind="stable")
results.to_csv(REPORTS / "test_results.csv", index=False)
print(results.to_string(index=False))

# Chart 1: actual and predicted yield
plt.figure(figsize=(6, 6))
plt.scatter(test[TARGET], predictions["Voting ensemble"], s=25, alpha=0.6, color="#2a78d6")
plt.plot([1500, 6800], [1500, 6800], color="gray", linestyle="--")
plt.text(6050, 6350, "Perfect\nprediction", ha="right", color="dimgray")
plt.xlabel("Actual yield (kg/ha)")
plt.ylabel("Predicted yield (kg/ha)")
plt.title("Voting ensemble on test years (2019-2026)")
plt.tight_layout()
plt.savefig(REPORTS / "actual_vs_predicted.png", dpi=150)

# Chart 2: feature importance
importance = pd.Series(catboost.get_feature_importance(), index=FEATURES).sort_values()
plt.figure(figsize=(7, 5))
plt.barh(importance.index, importance, height=0.6, color="#2a78d6")
plt.xlabel("Importance (%)")
plt.title("CatBoost feature importance")
plt.tight_layout()
plt.savefig(REPORTS / "feature_importance.png", dpi=150)
