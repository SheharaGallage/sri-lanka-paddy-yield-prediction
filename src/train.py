import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import CATEGORICAL, FEATURES, NUMERIC, TARGET, load_data, split_by_time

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


if __name__ == "__main__":
    # The test rows are not used here. They are kept for the final evaluation.
    train, _ = split_by_time(load_data())

    for fit_rows, check_rows in time_folds(train):
        print(f"Train up to {fit_rows['year'].max()} ({len(fit_rows)} rows), "
              f"check {check_rows['year'].min()}-{check_rows['year'].max()} ({len(check_rows)} rows)")

    results = pd.DataFrame({
        "Same as last year": validate(predict_last_year, train),
        "Linear Regression": validate(predict_linear_regression, train),
    }).T
    print(results.round({"MAE": 0, "RMSE": 0, "R2": 3}))
