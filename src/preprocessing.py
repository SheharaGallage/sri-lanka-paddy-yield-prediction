from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"

# Rows in the Excel files that are not districts
NOT_DISTRICTS = ["SRI LANKA", "UDAWALAWE", "MAHAWELI 'H'"]

# Different spellings of the same district
NAME_FIXES = {"KILLINOCHCHI": "KILINOCHCHI", "KILINOCHCHIYA": "KILINOCHCHI"}


def read_table(filename, season, value_name):
    """Turn one wide Excel table into a long table with one row per district and year."""
    raw = pd.read_excel(RAW / filename, header=None)

    # Find the row that contains the word "District"
    names = raw[1].astype("string").str.strip().str.upper()
    header_row = names[names == "DISTRICT"].index[0]

    # The year is written once per 4 columns, so copy it across
    years = raw.loc[header_row].ffill()
    types = raw.loc[header_row + 1].astype("string").str.strip()

    parts = []
    for col in raw.columns[2:]:
        if types[col] == "Total":
            parts.append(pd.DataFrame({
                "district": names[header_row + 2:],
                "year": years[col],
                "season": season,
                value_name: pd.to_numeric(raw.loc[header_row + 2:, col], errors="coerce"),
            }))

    table = pd.concat(parts, ignore_index=True)
    return table.dropna(subset=["district"])


def clean_table(table):
    """Fix district names and years, and remove rows that are not districts."""
    table = table.copy()
    table["district"] = table["district"].str.replace(r"\s+", " ", regex=True)
    table["district"] = table["district"].replace(NAME_FIXES)
    table = table[~table["district"].isin(NOT_DISTRICTS)].copy()
    table["district"] = table["district"].str.title()

    # Keep the harvest year: "2019/2020" becomes 2020.
    # This also fixes the typo "2000/2021", which becomes 2021.
    table["year"] = table["year"].astype(str).str.strip().str[-4:].astype(int)
    return table


def build_dataset():
    """Read all four files and join yield with area sown."""
    yields = pd.concat([
        read_table("yield_maha.xlsx", "Maha", "yield_kg_ha"),
        read_table("yield_yala.xlsx", "Yala", "yield_kg_ha"),
    ])
    sown = pd.concat([
        read_table("sown_maha.xlsx", "Maha", "area_sown_ha"),
        read_table("sown_yala.xlsx", "Yala", "area_sown_ha"),
    ])

    keys = ["district", "year", "season"]
    data = clean_table(yields).merge(
        clean_table(sown), on=keys, how="left", validate="one_to_one"
    )

    print("Rows before removing missing values:", len(data))
    data = data.dropna(subset=["yield_kg_ha", "area_sown_ha"])

    # A yield of 0 means no harvest was recorded, so treat it as missing
    print("Rows with zero yield:", (data["yield_kg_ha"] == 0).sum())
    data = data[data["yield_kg_ha"] > 0]
    data = data[keys + ["area_sown_ha", "yield_kg_ha"]].round(1)
    return data.sort_values(keys).reset_index(drop=True)


if __name__ == "__main__":
    data = build_dataset()
    PROCESSED.mkdir(parents=True, exist_ok=True)
    data.to_csv(PROCESSED / "paddy_clean.csv", index=False)

    print(data.head())
    print("Rows:", len(data))
    print("Districts:", data["district"].nunique())
    print("Years:", data["year"].min(), "to", data["year"].max())
    print("Duplicates:", data.duplicated(["district", "year", "season"]).sum())
