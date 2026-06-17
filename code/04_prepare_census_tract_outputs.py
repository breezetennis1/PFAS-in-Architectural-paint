"""
04_prepare_census_tract_outputs.py

Generate census-tract-level landfill PFAS accumulation and discarded paint mass
from county-level results.

Method:
1. Calculate county-level per-capita landfill PFAS accumulation.
2. Calculate county-level per-capita discarded paint mass accumulation.
3. Multiply county per-capita values by census-tract population for each year.
4. Rescale census-tract totals to match the national model totals.

Inputs:
- results/county/landfill_accu_county.csv
- results/county/landfill_PaintMass_accu_county.csv
- results/national/PFAS_predict_national_mean.csv
- data/input/population/Contiguous US population 1990-2060.csv
- data/input/census_tract/County_W_CapArea.csv
- data/input/census_tract/census_tract_population_2000_2060/CT_Population_YYYY.csv

Outputs:
- results/county/annual_landfill_pfas_accumulation/landfill_accu_PFAS_YYYY.csv
- results/county/annual_discarded_paint_mass/landfill_accu_PaintMass_YYYY.csv
"""

import sys
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
sys.path.append(str(CODE_DIR))

from config import (
    CENSUS_TRACT_INPUT_DIR,
    POPULATION_DIR,
    COUNTY_RESULTS_DIR,
    NATIONAL_RESULTS_DIR,
    RESULTS_DIR,
)

START_YEAR = 2000
END_YEAR = 2060

CT_POPULATION_DIR = CENSUS_TRACT_INPUT_DIR / "census_tract_population_2000_2060"
CT_CAPAREA_FILE = CENSUS_TRACT_INPUT_DIR / "County_W_CapArea.csv"

CT_RESULTS_DIR = RESULTS_DIR / "census_tract"

CT_PFAS_OUT_DIR = CT_RESULTS_DIR / "annual_landfill_pfas_accumulation"
CT_PAINT_OUT_DIR = CT_RESULTS_DIR / "annual_discarded_paint_mass"

CT_PFAS_OUT_DIR.mkdir(parents=True, exist_ok=True)
CT_PAINT_OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_county_population():
    pop_county = pd.read_csv(POPULATION_DIR / "Contiguous US population 1990-2060.csv")

    pop_county_conti = pop_county.drop(
        columns=[
            "StID",
            "County,State",
            "1990", "1991", "1992", "1993", "1994",
            "1995", "1996", "1997", "1998", "1999",
        ],
        errors="ignore",
    )

    return pop_county_conti


def load_county_info():
    df_county_info = pd.read_csv(CT_CAPAREA_FILE)

    if "Cap_area" in df_county_info.columns:
        df_county_info = df_county_info.drop(columns=["Cap_area"])

    # Drop Alaska and Hawaii by state name if available
    if "State" in df_county_info.columns:
        df_county_info = df_county_info[
            ~df_county_info["State"].isin(["Alaska", "Hawaii"])
        ].reset_index(drop=True)

    return df_county_info


def check_required_inputs():
    required_files = [
        COUNTY_RESULTS_DIR / "landfill_accu_county.csv",
        COUNTY_RESULTS_DIR / "landfill_PaintMass_accu_county.csv",
        NATIONAL_RESULTS_DIR / "PFAS_predict_national_mean.csv",
        POPULATION_DIR / "Contiguous US population 1990-2060.csv",
        CT_CAPAREA_FILE,
    ]

    missing = [str(p) for p in required_files if not p.exists()]

    if missing:
        raise FileNotFoundError(
            "Missing required input files:\n" + "\n".join(missing)
        )

    missing_ct_pop = []
    for year in range(START_YEAR, END_YEAR + 1):
        f = CT_POPULATION_DIR / f"CT_Population_{year}.csv"
        if not f.exists():
            missing_ct_pop.append(year)

    if missing_ct_pop:
        raise FileNotFoundError(
            f"Missing CT population files for years: {missing_ct_pop}"
        )


def calculate_county_per_capita_results(
    landfill_accu_county,
    landfill_paintmass_accu_county,
    pop_county_conti,
    county_info_conti,
):
    year_cols = [str(y) for y in range(START_YEAR, END_YEAR + 1)]

    per_cap_landfill_accu_pfas_county = landfill_accu_county.copy()
    per_cap_landfill_accu_paintmass_county = landfill_paintmass_accu_county.copy()

    # PFAS: tonnes -> g/person
    per_cap_landfill_accu_pfas_county[year_cols] = (
        per_cap_landfill_accu_pfas_county[year_cols].astype(float).to_numpy()
        * 1_000_000
        / pop_county_conti[year_cols].astype(float).to_numpy()
    )

    # Paint mass: million kg -> g/person
    # Original logic: *1,000,000 / population
    per_cap_landfill_accu_paintmass_county[year_cols] = (
        per_cap_landfill_accu_paintmass_county[year_cols].astype(float).to_numpy()
        * 1_000_000
        / pop_county_conti[year_cols].astype(float).to_numpy()
    )

    # Insert County and State for merging with census tracts
    if "County" not in per_cap_landfill_accu_pfas_county.columns:
        per_cap_landfill_accu_pfas_county.insert(2, "County", county_info_conti["County"])

    if "State" not in per_cap_landfill_accu_pfas_county.columns:
        per_cap_landfill_accu_pfas_county.insert(3, "State", county_info_conti["State"])

    if "County" not in per_cap_landfill_accu_paintmass_county.columns:
        per_cap_landfill_accu_paintmass_county.insert(2, "County", county_info_conti["County"])

    if "State" not in per_cap_landfill_accu_paintmass_county.columns:
        per_cap_landfill_accu_paintmass_county.insert(3, "State", county_info_conti["State"])

    return per_cap_landfill_accu_pfas_county, per_cap_landfill_accu_paintmass_county


def generate_ct_pfas_outputs(per_cap_pfas_county, pfas_national_mean):
    for i, year in enumerate(range(START_YEAR, END_YEAR + 1)):
        year_col = str(year)

        df = pd.read_csv(CT_POPULATION_DIR / f"CT_Population_{year}.csv")

        if "State" in df.columns:
            df = df[~df["State"].isin(["Alaska", "Hawaii"])].copy()

        df = df.rename(columns={year_col: f"pop_{year}"})

        df = pd.merge(
            df,
            per_cap_pfas_county[["County", "State", year_col]],
            how="left",
            left_on=["County", "State"],
            right_on=["County", "State"],
        )

        df["landfill_accu_PFAS"] = df[f"pop_{year}"].astype(float) * df[year_col].astype(float)

        national_total = float(
            pfas_national_mean.loc[pfas_national_mean["year"] == year, "landfill_accu_total"].iloc[0]
        )

        current_total = df["landfill_accu_PFAS"].sum() / 1_000_000

        if current_total > 0 and national_total > 0:
            scale = current_total / national_total
            df["landfill_accu_PFAS"] = df["landfill_accu_PFAS"] / scale

        df.to_csv(
            CT_PFAS_OUT_DIR / f"landfill_accu_PFAS_{year}.csv",
            index=False,
        )

        if (year - START_YEAR) % 10 == 0:
            print(f"Generated CT PFAS accumulation for {year}")


def generate_ct_paintmass_outputs(per_cap_paintmass_county, pfas_national_mean):
    for i, year in enumerate(range(START_YEAR, END_YEAR + 1)):
        year_col = str(year)

        df = pd.read_csv(CT_POPULATION_DIR / f"CT_Population_{year}.csv")

        if "State" in df.columns:
            df = df[~df["State"].isin(["Alaska", "Hawaii"])].copy()

        df = df.rename(columns={year_col: f"pop_{year}"})

        df = pd.merge(
            df,
            per_cap_paintmass_county[["County", "State", year_col]],
            how="left",
            left_on=["County", "State"],
            right_on=["County", "State"],
        )

        df["landfill_accu_PaintMass"] = (
            df[f"pop_{year}"].astype(float) * df[year_col].astype(float)
        )

        national_total = float(
            pfas_national_mean.loc[pfas_national_mean["year"] == year, "demo_paintMass_accum"].iloc[0]
        )

        current_total = df["landfill_accu_PaintMass"].sum() / 1_000_000

        if current_total > 0 and national_total > 0:
            scale = current_total / national_total
            df["landfill_accu_PaintMass"] = df["landfill_accu_PaintMass"] / scale

        df.to_csv(
            CT_PAINT_OUT_DIR / f"landfill_accu_PaintMass_{year}.csv",
            index=False,
        )

        if (year - START_YEAR) % 10 == 0:
            print(f"Generated CT paint mass accumulation for {year}")


def main():
    print("Checking required inputs...")
    check_required_inputs()

    print("Loading county-level landfill results...")
    landfill_accu_county = pd.read_csv(COUNTY_RESULTS_DIR / "landfill_accu_county.csv")
    landfill_paintmass_accu_county = pd.read_csv(
        COUNTY_RESULTS_DIR / "landfill_PaintMass_accu_county.csv"
    )

    print("Loading county population and county metadata...")
    pop_county_conti = load_county_population()
    county_info_conti = load_county_info()

    print("Loading national model results...")
    pfas_national_mean = pd.read_csv(NATIONAL_RESULTS_DIR / "PFAS_predict_national_mean.csv")

    print("Calculating county-level per-capita landfill accumulation results...")
    per_cap_pfas_county, per_cap_paintmass_county = calculate_county_per_capita_results(
        landfill_accu_county=landfill_accu_county,
        landfill_paintmass_accu_county=landfill_paintmass_accu_county,
        pop_county_conti=pop_county_conti,
        county_info_conti=county_info_conti,
    )

    print("Generating census-tract-level PFAS accumulation outputs...")
    generate_ct_pfas_outputs(per_cap_pfas_county, pfas_national_mean)

    print("Generating census-tract-level discarded paint mass outputs...")
    generate_ct_paintmass_outputs(per_cap_paintmass_county, pfas_national_mean)

    print("Census-tract-level outputs generated successfully.")
    print(f"PFAS outputs: {CT_PFAS_OUT_DIR}")
    print(f"Paint mass outputs: {CT_PAINT_OUT_DIR}")


if __name__ == "__main__":
    main()