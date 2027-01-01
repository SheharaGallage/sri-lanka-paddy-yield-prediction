from pathlib import Path

import pandas as pd

RAW = Path(__file__).resolve().parent.parent / "data" / "raw"


def read_table(filename, season, value_name):
    """Turn one wide Excel table into a long table with one row per district and year."""
    raw = pd.read_excel(RAW / filename, header=None)

    # Find the row that contains the word "District"
    names = raw[1].astype(str).str.strip().str.upper()
    header_row = names[names == "DISTRICT"].index[0]

    # The year is written once per 4 columns, so copy it across
    years = raw.loc[header_row].ffill()
    types = raw.loc[header_row + 1].astype(str).str.strip()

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
    return table[table["district"] != "NAN"]


if __name__ == "__main__":
    yield_maha = read_table("yield_maha.xlsx", "Maha", "yield_kg_ha")
    print(yield_maha.head())
    print("Rows:", len(yield_maha))
    print("Seasons:", yield_maha["year"].nunique())
    print("Missing yields:", yield_maha["yield_kg_ha"].isna().sum())