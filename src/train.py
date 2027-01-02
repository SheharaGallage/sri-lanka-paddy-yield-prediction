import json
from pathlib import Path

import joblib
import pandas as pd
from catboost import CatBoostRegressor
from joblib import Parallel, delayed
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import ParameterSampler
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CATEGORICAL, FEATURES, NUMERIC, TARGET, load_data, split_by_time

ROOT = Path(__file__).resolve().parent.parent
MODELS = ROOT / "models"
REPORTS = ROOT / "reports"

# CatBoost settings to try: 10 random settings x 3 tree counts = 30 combinations
SETTINGS = {
    "depth": [3, 4, 5, 6],
    "learning_rate": [0.03, 0.05, 0.1],
    "l2_leaf_reg": [1, 3, 5, 10],
}
TREE_COUNTS = [150, 300, 500]

# Each fold trains on all years before the first year, then checks on these years
VALIDATION_YEARS = [(2007, 2010), (2011, 2014), (2015, 2018)]


def time_folds(train):
    """Give the training and validation rows for each period."""
    for first, last in VALIDATION_YEARS:
        fit_rows = train[train["year"] < first]
        check_rows = train[train["year"].between(first, last)]
        yield fit_rows, check_rows


def get_scores(actual, predicted):
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": root_mean_squared_error(actual, predicted),
        "R2": r2_score(actual, predicted),
    }


def predict_last_year(fit_rows, check_rows):
    """Simplest guess: the same yield as last year."""
    return check_rows["yield_last_year"]


def make_linear_regression():
    """Turn text columns into 0/1 columns, scale the numbers, then fit a line."""
    prepare = ColumnTransformer([
        ("text", OneHotEncoder(drop="first"), CATEGORICAL),
        ("numbers", StandardScaler(), NUMERIC),
    ])
    return make_pipeline(prepare, LinearRegression())


def predict_linear_regression(fit_rows, check_rows):
    model = make_linear_regression()
    model.fit(fit_rows[FEATURES], fit_rows[TARGET])
    return model.predict(check_rows[FEATURES])


def validate(predict, train):
    """Average the scores over the validation periods."""
    scores = [get_scores(check[TARGET], predict(fit, check)) for fit, check in time_folds(train)]
    return pd.DataFrame(scores).mean()


def make_catboost(settings, trees):
    return CatBoostRegressor(
        **settings, iterations=trees, cat_features=CATEGORICAL, random_seed=42,
        thread_count=1, verbose=False, allow_writing_files=False,
    )


def score_settings(settings, fit_rows, check_rows):
    """Train once with the most trees, then score using the first 150, 300 and 500."""
    model = make_catboost(settings, max(TREE_COUNTS))
    model.fit(fit_rows[FEATURES], fit_rows[TARGET])
    return [
        {**settings, "trees": trees,
         **get_scores(check_rows[TARGET], model.predict(check_rows[FEATURES], ntree_end=trees))}
        for trees in TREE_COUNTS
    ]


def tune_catboost(train):
    """Score every combination on each validation period and sort by average MAE."""
    options = list(ParameterSampler(SETTINGS, n_iter=10, random_state=42))
    jobs = [delayed(score_settings)(settings, fit, check)
            for settings in options for fit, check in time_folds(train)]
    rows = [row for result in Parallel(n_jobs=6)(jobs) for row in result]
    names = list(SETTINGS) + ["trees"]
    return pd.DataFrame(rows).groupby(names, as_index=False).mean().sort_values("MAE")


def split_settings(best):
    """Separate the CatBoost settings from the number of trees."""
    settings = {"depth": int(best["depth"]), "learning_rate": float(best["learning_rate"]),
                "l2_leaf_reg": int(best["l2_leaf_reg"])}
    return settings, int(best["trees"])


def combine(linear_prediction, catboost_prediction):
    """Voting ensemble: the average of the two predictions."""
    return (linear_prediction + catboost_prediction) / 2


if __name__ == "__main__":
    # The test rows are not used here. They are kept for the final evaluation.
    train, _ = split_by_time(load_data())

    for fit_rows, check_rows in time_folds(train):
        print(f"Train up to {fit_rows['year'].max()} ({len(fit_rows)} rows), "
              f"check {check_rows['year'].min()}-{check_rows['year'].max()} ({len(check_rows)} rows)")

    print("Tuning CatBoost (this takes a few minutes)...", flush=True)
    tuning = tune_catboost(train)
    settings, trees = split_settings(tuning.iloc[0])
    print(tuning.head(5).round(3).to_string(index=False))

    def predict_catboost(fit_rows, check_rows):
        model = make_catboost(settings, trees).fit(fit_rows[FEATURES], fit_rows[TARGET])
        return model.predict(check_rows[FEATURES])

    def predict_ensemble(fit_rows, check_rows):
        return combine(predict_linear_regression(fit_rows, check_rows),
                       predict_catboost(fit_rows, check_rows))

    results = pd.DataFrame({
        "Same as last year": validate(predict_last_year, train),
        "Linear Regression": validate(predict_linear_regression, train),
        "CatBoost (tuned)": validate(predict_catboost, train),
        "Voting ensemble": validate(predict_ensemble, train),
    }).T
    print(results.round({"MAE": 0, "RMSE": 0, "R2": 3}))

    # Train both models on all training years and save everything
    linear = make_linear_regression().fit(train[FEATURES], train[TARGET])
    catboost = make_catboost(settings, trees).fit(train[FEATURES], train[TARGET])

    MODELS.mkdir(exist_ok=True)
    REPORTS.mkdir(exist_ok=True)
    joblib.dump(linear, MODELS / "linear_regression.joblib")
    catboost.save_model(MODELS / "catboost_model.cbm")
    (MODELS / "best_settings.json").write_text(json.dumps({**settings, "trees": trees}, indent=2))
    tuning.round(4).to_csv(REPORTS / "tuning_results.csv", index=False)
    results.round(4).to_csv(REPORTS / "validation_results.csv", index_label="model")
