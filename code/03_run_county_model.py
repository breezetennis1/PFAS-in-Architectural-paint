"""
03_run_county_model.py

County-level PFAS flow and stock modeling for architectural paints.

This script applies the same PFAS flow and stock model independently to each
county using county-specific building stock, demolition, construction, and
population inputs.

Main outputs:
- results/county/in_use_stock_county.csv
- results/county/in_use_emission_county.csv
- results/county/landfill_accu_county.csv
- results/county/landfill_emission_county.csv
- results/county/landfill_PaintMass_accu_county.csv
- results/county/pc_in_use_stock_county.csv
- results/county/pc_in_use_emission_county.csv
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
sys.path.append(str(CODE_DIR))

from config import (
    BUILDING_DIR,
    POPULATION_DIR,
    PROCESSED_NATIONAL_DIR,
    COUNTY_RESULTS_DIR,
)

from utils.data_loader import (
    load_hist_2000_2019,
    load_and_merge_full,
    build_national,
    year_columns,
)

from utils.model_functions import compute_pfas_predict


START_YEAR = 2000
END_YEAR = 2060


def load_county_building_inputs():
    """
    Load county-level residential building stock, construction, and demolition data.

    Returns
    -------
    ResStock_National : pd.DataFrame
        County-level total residential building stock.
        Unit: m2

    ResCon_National : pd.DataFrame
        County-level total residential construction.
        Unit: m2/year

    ResDem_National : pd.DataFrame
        County-level total residential demolition.
        Unit: m2/year
    """

    # Alaska and Hawaii county codes removed to keep contiguous U.S.
    drop_codes = [
        2013, 2016, 2020, 2050, 2060, 2068, 2070, 2090, 2100, 2105,
        2110, 2122, 2130, 2150, 2158, 2164, 2170, 2180, 2185, 2188,
        2195, 2198, 2220, 2230, 2240, 2261, 2275, 2282, 2290,
        15001, 15003, 15005, 15007, 15009
    ]

    hist_path = BUILDING_DIR / "building_2000_to_2020"
    full_path = BUILDING_DIR

    groups = {
        "Stock": ["Stock_SF_m2.csv", "Stock_MF_m2.csv", "Stock_MH_m2.csv"],
        "Con": ["Con_SF_m2.csv", "Con_MF_m2.csv", "Con_MH_m2.csv"],
        "Dem": ["Dem_SF_m2.csv", "Dem_MF_m2.csv", "Dem_MH_m2.csv"],
    }

    hist_dfs = {}
    full_dfs = {}

    for _, files in groups.items():
        for file in files:
            key = file.replace(".csv", "")
            hist_dfs[key] = load_hist_2000_2019(hist_path, file, drop_codes)
            full_dfs[key] = load_and_merge_full(hist_dfs[key], full_path, file)

    ResStock_National = build_national(
        full_dfs["Stock_SF_m2"],
        full_dfs["Stock_MF_m2"],
        full_dfs["Stock_MH_m2"],
    )

    ResCon_National = build_national(
        full_dfs["Con_SF_m2"],
        full_dfs["Con_MF_m2"],
        full_dfs["Con_MH_m2"],
    )

    ResDem_National = build_national(
        full_dfs["Dem_SF_m2"],
        full_dfs["Dem_MF_m2"],
        full_dfs["Dem_MH_m2"],
    )

    return ResStock_National, ResCon_National, ResDem_National


def load_county_population():
    """
    Load county-level population data for the contiguous United States.

    Returns
    -------
    pop_county_conti : pd.DataFrame
        Columns:
        GeoID, 2000, 2001, ..., 2060

    county_metadata : pd.DataFrame
        Columns:
        GeoID, StID, County,State, 2000, ..., 2060
    """

    pop = pd.read_csv(POPULATION_DIR / "Contiguous US population 1990-2060.csv")

    # Keep metadata for output table
    county_metadata = pop.copy()
    county_metadata = county_metadata.drop(
        columns=[str(y) for y in range(1990, 2000)],
        errors="ignore"
    )

    # Prepare clean population table for calculation
    pop_county_conti = pop.drop(
        columns=[
            "StID",
            "County,State",
            "1990", "1991", "1992", "1993", "1994",
            "1995", "1996", "1997", "1998", "1999"
        ],
        errors="ignore"
    )

    # Make sure GeoID is present
    if "GeoID" not in pop_county_conti.columns:
        raise ValueError("Population file must contain a 'GeoID' column.")

    return pop_county_conti, county_metadata


def initialize_output_table(county_metadata):
    """
    Create a county-by-year output table.

    The output format is:
    GeoID | StID | County,State | 2000 | 2001 | ... | 2060
    """

    out = county_metadata.copy()

    # Keep only metadata + 2000–2060 year columns
    keep_cols = []

    for col in ["GeoID", "StID", "County,State"]:
        if col in out.columns:
            keep_cols.append(col)

    keep_cols += [str(y) for y in range(START_YEAR, END_YEAR + 1) if str(y) in out.columns]

    out = out[keep_cols].copy()

    # Clear year values, keep only metadata
    years = year_columns(out, START_YEAR, END_YEAR)
    out[years] = np.nan

    return out


def make_county_input_series(source_df, county_index, value_name, scale=1.0):
    """
    Convert one row of a county-level wide dataframe into a year-indexed dataframe.

    Parameters
    ----------
    source_df : pd.DataFrame
        County-level dataframe with year columns.

    county_index : int
        Row index for the county.

    value_name : str
        Name of the output column.

    scale : float
        Scaling factor. For example, m2 to million m2 uses scale=1e-6.

    Returns
    -------
    pd.DataFrame
        Index: year
        Column: value_name
    """

    year_cols = [str(y) for y in range(START_YEAR, END_YEAR + 1)]

    values = source_df.loc[county_index, year_cols].astype(float) * scale

    df = values.rename(value_name).to_frame()
    df.index = df.index.astype(int)
    df.index.name = "year"

    return df


def make_county_population_series(pop_county_conti, county_index):
    """
    Convert one county population row into a year-indexed dataframe.

    Returns
    -------
    pd.DataFrame
        Index: year
        Column: national_pop

    Note
    ----
    The model function uses the name 'national_pop'. At county level,
    this column represents county population.
    """

    year_cols = [str(y) for y in range(START_YEAR, END_YEAR + 1)]

    values = pop_county_conti.loc[county_index, year_cols].astype(float)

    df = values.rename("national_pop").to_frame()
    df.index = df.index.astype(int)
    df.index.name = "year"

    return df


def calculate_county_model_outputs():
    """
    Run county-level PFAS model for each county.
    """

    print("Loading county-level building inputs...")
    ResStock_National, ResCon_National, ResDem_National = load_county_building_inputs()

    print("Loading county-level population inputs...")
    pop_county_conti, county_metadata = load_county_population()

    print("Loading processed PFAS parameter table...")
    params_scenarios = pd.read_csv(
        PROCESSED_NATIONAL_DIR / "pfas_parameters_processed.csv",
        index_col="parameter"
    )

    in_use_stock_county = initialize_output_table(county_metadata)
    in_use_emission_county = initialize_output_table(county_metadata)
    landfill_accu_county = initialize_output_table(county_metadata)
    landfill_emission_county = initialize_output_table(county_metadata)
    landfill_PaintMass_accu_county = initialize_output_table(county_metadata)

    year_cols = [str(y) for y in range(START_YEAR, END_YEAR + 1)]

    n_counties = len(pop_county_conti)

    for i in range(n_counties):
        geoid = pop_county_conti.loc[i, "GeoID"]

        try:
            county_pop = make_county_population_series(pop_county_conti, i)

            county_stock = make_county_input_series(
                ResStock_National,
                i,
                value_name="stock_million_m2",
                scale=1 / 1_000_000
            )

            county_dem = make_county_input_series(
                ResDem_National,
                i,
                value_name="dem_million_m2",
                scale=1 / 1_000_000
            )

            # Construction is loaded and prepared for consistency.
            # The current compute_pfas_predict() mainly uses stock and demolition.
            county_con = make_county_input_series(
                ResCon_National,
                i,
                value_name="con_million_m2",
                scale=1 / 1_000_000
            )

            pfas_county_mean = compute_pfas_predict(
                "mean",
                params_scenarios=params_scenarios,
                National_pop=county_pop,
                National_StockSum=county_stock,
                National_DemSum=county_dem,
            )

            pfas_county_mean = pfas_county_mean.set_index("year")

            in_use_stock_county.loc[i, year_cols] = (
                pfas_county_mean.loc[range(START_YEAR, END_YEAR + 1), "in_use_stock_total"]
                .astype(float)
                .to_numpy()
            )

            in_use_emission_county.loc[i, year_cols] = (
                pfas_county_mean.loc[range(START_YEAR, END_YEAR + 1), "in_use_emission_total"]
                .astype(float)
                .to_numpy()
            )

            landfill_accu_county.loc[i, year_cols] = (
                pfas_county_mean.loc[range(START_YEAR, END_YEAR + 1), "landfill_accu_total"]
                .astype(float)
                .to_numpy()
            )

            landfill_emission_county.loc[i, year_cols] = (
                pfas_county_mean.loc[range(START_YEAR, END_YEAR + 1), "landfill_emission_total"]
                .astype(float)
                .to_numpy()
            )

            landfill_PaintMass_accu_county.loc[i, year_cols] = (
                pfas_county_mean.loc[range(START_YEAR, END_YEAR + 1), "demo_paintMass_accum"]
                .astype(float)
                .to_numpy()
            )

        except Exception as exc:
            print(f"Warning: failed for county GeoID={geoid}. Error: {exc}")

        if (i + 1) % 100 == 0:
            print(f"Finished {i + 1}/{n_counties} counties")

    in_use_stock_county.to_csv(COUNTY_RESULTS_DIR / "in_use_stock_county.csv", index=False)
    in_use_emission_county.to_csv(COUNTY_RESULTS_DIR / "in_use_emission_county.csv", index=False)
    landfill_accu_county.to_csv(COUNTY_RESULTS_DIR / "landfill_accu_county.csv", index=False)
    landfill_emission_county.to_csv(COUNTY_RESULTS_DIR / "landfill_emission_county.csv", index=False)
    landfill_PaintMass_accu_county.to_csv(
        COUNTY_RESULTS_DIR / "landfill_PaintMass_accu_county.csv",
        index=False
    )

    print("Saved county-level model outputs.")


def calculate_per_capita_outputs():
    """
    Calculate county-level per-capita in-use stock and in-use emission.

    Units
    -----
    in_use_stock_county:
        tonnes

    pc_in_use_stock_county:
        g/person

    in_use_emission_county:
        tonnes/year

    pc_in_use_emission_county:
        mg/person/year
    """

    pop_county_conti, _ = load_county_population()

    in_use_stock = pd.read_csv(COUNTY_RESULTS_DIR / "in_use_stock_county.csv")
    in_use_emission = pd.read_csv(COUNTY_RESULTS_DIR / "in_use_emission_county.csv")

    year_cols = [str(y) for y in range(START_YEAR, END_YEAR + 1)]

    # Avoid negative stock values caused by numerical artifacts
    in_use_stock[year_cols] = (
        in_use_stock[year_cols]
        .apply(pd.to_numeric, errors="coerce")
        .clip(lower=0)
    )

    in_use_emission[year_cols] = (
        in_use_emission[year_cols]
        .apply(pd.to_numeric, errors="coerce")
    )

    pop_values = pop_county_conti[year_cols].astype(float).to_numpy()

    pc_stock = in_use_stock.copy()
    pc_emission = in_use_emission.copy()

    # tonnes -> g/person
    pc_stock[year_cols] = (
        in_use_stock[year_cols].astype(float).to_numpy() * 1_000_000
        / pop_values
    )

    # tonnes/year -> mg/person/year
    pc_emission[year_cols] = (
        in_use_emission[year_cols].astype(float).to_numpy() * 1_000_000_000
        / pop_values
    )

    pc_stock.to_csv(COUNTY_RESULTS_DIR / "pc_in_use_stock_county.csv", index=False)
    pc_emission.to_csv(COUNTY_RESULTS_DIR / "pc_in_use_emission_county.csv", index=False)

    print("Saved per-capita county-level outputs.")


def main():
    calculate_county_model_outputs()
    calculate_per_capita_outputs()
    print("County-level workflow finished.")


if __name__ == "__main__":
    main()