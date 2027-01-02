from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "processed" / "sri_lanka_paddy_yield.csv"

TARGET = "yield_kg_ha"
KEYS = ["district", "season", "year"]
CATEGORICAL = ["district", "season"]
NUMERIC = [
    # Conditions this season
    "area_sown_ha", "rainfall_mm", "avg_temp_c",
    # Past yields
    "yield_last_year", "yield_avg_3yr", "yield_avg_5yr",
    "yield_prev_season", "national_prev_season",
    # This season compared with what is normal for the district
    "rainfall_vs_normal", "temp_vs_normal", "area_vs_normal",
]
FEATURES = CATEGORICAL + NUMERIC

LAST_TRAIN_YEAR = 2018


def past_average(data, column, years):
    """Average of a column over the last few years, for the same district and season."""
    result = data[KEYS]
    for gap in range(1, years + 1):
        # Move each value forward by 'gap' years, then match it on the year.
        # Matching on the year is safe even when some years are missing.
        past = data[KEYS + [column]].rename(columns={column: gap})
        past["year"] = past["year"] + gap
        result = result.merge(past, on=KEYS, how="left", validate="one_to_one")
    return result.drop(columns=KEYS).mean(axis=1)


def previous_season(data):
    """Yield in the season just before: Maha comes before Yala, and Yala before the next Maha."""
    before = data[KEYS + [TARGET]].copy()
    before["national"] = before.groupby(["season", "year"])[TARGET].transform("mean")
    before["year"] = before["year"] + (before["season"] == "Yala").astype(int)
    before["season"] = before["season"].map({"Maha": "Yala", "Yala": "Maha"})

    district = data[KEYS].merge(before, on=KEYS, how="left", validate="one_to_one")[TARGET]
    national = before.drop_duplicates(["season", "year"])[["season", "year", "national"]]
    national = data[KEYS].merge(national, on=["season", "year"], how="left")["national"]
    return district, national


def add_features(data):
    """Add all features. They only use earlier seasons, never the yield being predicted."""
    data = data.reset_index(drop=True)
    data["yield_last_year"] = past_average(data, TARGET, 1)
    data["yield_avg_3yr"] = past_average(data, TARGET, 3)
    data["yield_avg_5yr"] = past_average(data, TARGET, 5)

    district, national = previous_season(data)
    # If the previous season is missing, use last year's yield instead
    data["yield_prev_season"] = district.fillna(data["yield_last_year"])
    data["national_prev_season"] = national

    # Above 1 means wetter, or more land sown, than normal
    data["rainfall_vs_normal"] = data["rainfall_mm"] / past_average(data, "rainfall_mm", 10)
    data["area_vs_normal"] = data["area_sown_ha"] / past_average(data, "area_sown_ha", 3)
    # Above 0 means hotter than normal
    data["temp_vs_normal"] = data["avg_temp_c"] - past_average(data, "avg_temp_c", 10)
    return data


def load_data():
    """Load the dataset, add the features and remove rows without last year's yield."""
    data = add_features(pd.read_csv(DATA_FILE))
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

    example = data[(data["district"] == "Anuradhapura") & (data["year"].between(2015, 2017))]
    print(example[["year", "season", TARGET, "yield_last_year", "yield_prev_season",
                   "yield_avg_5yr", "rainfall_vs_normal"]].round(2).to_string(index=False))
    print("Rows with features:", len(data))
    print("Training rows:", len(train), "| years", train["year"].min(), "to", train["year"].max())
    print("Test rows:", len(test), "| years", test["year"].min(), "to", test["year"].max())
    print("Missing values:", data[FEATURES + [TARGET]].isna().sum().sum())
