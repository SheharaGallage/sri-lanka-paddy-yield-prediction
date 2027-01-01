from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "processed" / "sri_lanka_paddy_yield.csv"

TARGET = "yield_kg_ha"
CATEGORICAL = ["district", "season"]
NUMERIC = ["area_sown_ha", "rainfall_mm", "avg_temp_c", "yield_last_year", "yield_avg_3yr"]
FEATURES = CATEGORICAL + NUMERIC

LAST_TRAIN_YEAR = 2018


def add_past_yields(data):
    """Add yields from earlier years for the same district and season."""
    keys = ["district", "season", "year"]
    data = data.copy()

    for gap in [1, 2, 3]:
        # Move each yield forward by 1, 2 or 3 years, then match it on the year.
        # Matching on the year is safe even when some years are missing.
        past = data[keys + [TARGET]].rename(columns={TARGET: f"past_{gap}"})
        past["year"] = past["year"] + gap
        data = data.merge(past, on=keys, how="left", validate="one_to_one")

    data["yield_last_year"] = data["past_1"]
    # Average of the years available out of the last 3
    data["yield_avg_3yr"] = data[["past_1", "past_2", "past_3"]].mean(axis=1).round(1)
    return data.drop(columns=["past_1", "past_2", "past_3"])


def load_data():
    """Load the dataset, add the features and remove rows without last year's yield."""
    data = add_past_yields(pd.read_csv(DATA_FILE))
    data = data.dropna(subset=["yield_last_year"])
    return data.sort_values(["year", "season", "district"]).reset_index(drop=True)


def split_by_time(data):
    """Older years are for training, recent years are for the final test."""
    train = data[data["year"] <= LAST_TRAIN_YEAR].reset_index(drop=True)
    test = data[data["year"] > LAST_TRAIN_YEAR].reset_index(drop=True)
    return train, test


if __name__ == "__main__":
    data = load_data()
    train, test = split_by_time(data)

    example = data[(data["district"] == "Anuradhapura") & (data["season"] == "Maha")]
    print(example[["year", TARGET, "yield_last_year", "yield_avg_3yr"]].head(5))
    print("Rows with features:", len(data))
    print("Training rows:", len(train), "| years", train["year"].min(), "to", train["year"].max())
    print("Test rows:", len(test), "| years", test["year"].min(), "to", test["year"].max())
    print("Missing values:", data[FEATURES + [TARGET]].isna().sum().sum())
