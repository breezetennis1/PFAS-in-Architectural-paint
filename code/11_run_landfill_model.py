"""
11_run_landfill_model.py

Run landfill-level PFAS accumulation, emission, and validation analysis.

Inputs:
- data/processed/landfill/cd_landfills_filtered.csv
- data/input/landfill/Precipitation_County_inch_1990-2060.csv
- data/input/landfill/landfilllmopdata.xlsx
- results/landfill/transportation_assignment/landfills_paint_assignment_v2.csv
- results/landfill/transportation_assignment/landfills_pfas_assignment_v2.csv
- data/input/shapefiles/USA_Counties/USA_Counties.shp
  or data/input/shapefiles/tl_2018_us_county/tl_2018_us_county.shp

Outputs:
- results/landfill/landfill_pfas_assignment_final.csv
- results/landfill/landfill_paint_assignment_final.csv
- results/landfill/landfill_leachate_final.csv
- results/landfill/landfill_LFG_final.csv
- results/landfill/landfill_emission_final.csv
- results/landfill/landfill_assignment_validation_data.csv
- results/landfill/landfill_assignment_validation.png
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import scipy.stats as stats
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score

CODE_DIR = Path(__file__).resolve().parent
sys.path.append(str(CODE_DIR))

from config import (
    LANDFILL_INPUT_DIR,
    PROCESSED_LANDFILL_DIR,
    LANDFILL_RESULTS_DIR,
    SHAPEFILE_DIR,
    PROCESSED_NATIONAL_DIR,
    LANDFILL_SA,
)

mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42


START_YEAR = 2000
END_YEAR = 2060
YEAR_COLS = [str(y) for y in range(START_YEAR, END_YEAR + 1)]


TRANSPORTATION_ASSIGNMENT_DIR = LANDFILL_RESULTS_DIR / "transportation_assignment"


def find_county_shapefile():
    """
    Find county shapefile.

    Preferred:
    data/input/shapefiles/USA_Counties/USA_Counties.shp

    Fallback:
    data/input/shapefiles/tl_2018_us_county/tl_2018_us_county.shp
    """
    candidates = [
        SHAPEFILE_DIR / "USA_Counties" / "USA_Counties.shp",
        SHAPEFILE_DIR / "tl_2018_us_county" / "tl_2018_us_county.shp",
    ]

    for p in candidates:
        if p.exists():
            return p

    raise FileNotFoundError(
        "County shapefile not found. Please provide one of:\n"
        "- data/input/shapefiles/USA_Counties/USA_Counties.shp\n"
        "- data/input/shapefiles/tl_2018_us_county/tl_2018_us_county.shp"
    )


def check_required_files():
    required = [
        PROCESSED_LANDFILL_DIR / "cd_landfills_filtered.csv",
        LANDFILL_INPUT_DIR / "Precipitation_County_inch_1990-2060.csv",
        LANDFILL_INPUT_DIR / "landfilllmopdata.xlsx",
        TRANSPORTATION_ASSIGNMENT_DIR / "landfills_paint_assignment_v2.csv",
        TRANSPORTATION_ASSIGNMENT_DIR / "landfills_pfas_assignment_v2.csv",
        PROCESSED_NATIONAL_DIR / "pfas_parameters_processed.csv",
    ]

    missing = [str(p) for p in required if not p.exists()]

    if missing:
        raise FileNotFoundError(
            "Missing required input files:\n" + "\n".join(missing)
        )


def clean_cd_landfills_for_join(cd_landfills_filtered):
    """
    Clean landfill metadata before spatial join.
    """
    df = cd_landfills_filtered.copy()

    cols_to_drop = [
        "Phone",
        "Recovery",
        "Landfill",
        "C&D",
        "Composting",
        "Demolition",
        "Electronics",
        "HHW",
        "Metals",
        "Tires",
        "Transfer Station",
        "Vehicles",
        "LF-C&D",
        "LF-HW",
        "FRS_ID",
        "FRS_REPORT_URL",
    ]

    df = df.drop(columns=cols_to_drop, errors="ignore")

    if "Zip" in df.columns:
        df["Zip"] = (
            df["Zip"]
            .astype(str)
            .str.replace("\xa0", "", regex=False)
            .str.strip()
            .str.zfill(5)
        )

    if "State" in df.columns:
        df = df[df["State"] != "VI"].copy()

    if "DDRT_ID" in df.columns:
        df["DDRT_ID"] = df["DDRT_ID"].astype(str).str.strip("{}")

    df["Latitude"] = pd.to_numeric(df["Latitude"], errors="coerce")
    df["Longitude"] = pd.to_numeric(df["Longitude"], errors="coerce")
    df = df.dropna(subset=["Latitude", "Longitude"]).reset_index(drop=True)

    return df


def spatial_join_landfills_to_counties(cd_landfills_clean):
    """
    Spatially join landfill points to counties to obtain County, State, and GeoID.
    """
    gdf_landfills = gpd.GeoDataFrame(
        cd_landfills_clean,
        geometry=gpd.points_from_xy(
            cd_landfills_clean["Longitude"],
            cd_landfills_clean["Latitude"],
        ),
        crs="EPSG:4326",
    )

    county_shp = find_county_shapefile()
    counties = gpd.read_file(county_shp).to_crs("EPSG:4326")

    # Support both USA_Counties.shp and Census TIGER county shapefile
    if {"NAME", "STATE_NAME", "FIPS"}.issubset(counties.columns):
        counties_sub = counties[["NAME", "STATE_NAME", "FIPS", "geometry"]].copy()
        counties_sub = counties_sub.rename(
            columns={
                "NAME": "County",
                "STATE_NAME": "State",
                "FIPS": "GeoID",
            }
        )

    elif {"NAME", "STATEFP", "GEOID"}.issubset(counties.columns):
        counties_sub = counties[["NAME", "STATEFP", "GEOID", "geometry"]].copy()
        counties_sub = counties_sub.rename(
            columns={
                "NAME": "County",
                "STATEFP": "State",
                "GEOID": "GeoID",
            }
        )

    else:
        raise ValueError(
            "County shapefile must contain either "
            "['NAME', 'STATE_NAME', 'FIPS'] or ['NAME', 'STATEFP', 'GEOID']."
        )

    joined = gpd.sjoin(
        gdf_landfills,
        counties_sub,
        how="left",
        predicate="within",
    )

    joined = joined.drop(columns=["index_right"], errors="ignore")

    # Avoid duplicate City/State columns from original landfill table
    joined = joined.drop(columns=["City"], errors="ignore")

    # If original State exists and joined State exists, keep joined State as State
    if "State_left" in joined.columns and "State_right" in joined.columns:
        joined = joined.rename(columns={"State_right": "State"})
        joined = joined.drop(columns=["State_left"], errors="ignore")

    joined["GeoID"] = joined["GeoID"].astype(str).str.zfill(5)

    return pd.DataFrame(joined.drop(columns="geometry"))


def insert_joined_columns_after_facility_y(assignment_df, joined_df):
    """
    Merge landfill county metadata into assignment file and place new columns after facility_y.
    """
    out = assignment_df.merge(
        joined_df,
        on="DDRT_ID",
        how="left",
        suffixes=("", "_gdf"),
    )

    cols = list(out.columns)
    original_cols = list(assignment_df.columns)
    new_cols = [c for c in cols if c not in original_cols]

    if "facility_y" in cols:
        pos = cols.index("facility_y") + 1
    else:
        pos = len(original_cols)

    new_order = (
        cols[:pos]
        + new_cols
        + [c for c in cols if c not in new_cols and cols.index(c) >= pos]
    )

    out = out[new_order]

    return out


def load_precipitation():
    precipitation = pd.read_csv(
        LANDFILL_INPUT_DIR / "Precipitation_County_inch_1990-2060.csv"
    )

    precipitation = precipitation.drop(
        columns=[str(y) for y in range(1990, 2000)],
        errors="ignore",
    )

    precipitation["GeoID"] = precipitation["GeoID"].astype(str).str.zfill(5)

    return precipitation


def calculate_landfill_emissions(landfill_paint_assignment_final, params_scenarios):
    """
    Calculate landfill leachate and landfill gas emissions.

    Input paint mass assignment:
    - kg

    Leachate output:
    - gram/year

    LFG output:
    - gram/year

    Total landfill emission output:
    - gram/year
    """
    precipitation = load_precipitation()

    cd_landfill_precip = landfill_paint_assignment_final[["DDRT_ID", "GeoID"]].copy()

    cd_landfill_precip_final = cd_landfill_precip.merge(
        precipitation,
        on="GeoID",
        how="left",
    )

    landfill_leachate_final = landfill_paint_assignment_final.copy()

    landfill_leachate_final.loc[:, "2000":"2060"] = (
        landfill_paint_assignment_final.loc[:, "2000":"2060"].astype(float) / 1e3
        * params_scenarios.loc["Leachate_con_nonVola", "mean"]
        * 1000
        * (
            2
            * cd_landfill_precip_final.loc[:, "2000":"2060"].astype(float)
            * 2.54
            / 47
        )
        * 365
        / LANDFILL_SA
        / 1e9
    )

    landfill_LFG_final = landfill_paint_assignment_final.copy()

    msw_factor = (
        landfill_paint_assignment_final["LF-MSW"]
        .fillna("No")
        .map({"Yes": 1, "No": 0.1})
        .fillna(0.1)
        .to_numpy()[:, None]
    )

    landfill_LFG_final.loc[:, "2000":"2060"] = (
        landfill_paint_assignment_final.loc[:, "2000":"2060"].astype(float)
        * 1e-3
        * params_scenarios.loc["LFG_con_vola", "mean"]
        * (
            params_scenarios.loc["LFG_gen_rate", "mean"]
            * msw_factor
        )
        * 365
        / LANDFILL_SA
        / 1e9
    )

    landfill_emission_final = landfill_paint_assignment_final.copy()

    landfill_emission_final.loc[:, "2000":"2060"] = (
        landfill_leachate_final.loc[:, "2000":"2060"].astype(float)
        + landfill_LFG_final.loc[:, "2000":"2060"].astype(float)
    )

    return landfill_leachate_final, landfill_LFG_final, landfill_emission_final


def run_validation(landfill_paint_assignment_final):
    """
    Validate landfill allocation model using LMOP annual waste acceptance data.
    """
    lmop_file = LANDFILL_INPUT_DIR / "landfilllmopdata.xlsx"

    LMOP_validate = pd.read_excel(
        lmop_file,
        sheet_name="LMOP Database",
        engine="openpyxl",
    )

    LMOP_validate = LMOP_validate.rename(columns={"Zip Code": "Zip"})

    LMOP_validate_2022 = LMOP_validate[
        LMOP_validate["Annual Waste Acceptance Year"] == 2022
    ].copy()

    landfill_paint_assignment_final["Latitude"] = (
        landfill_paint_assignment_final["Latitude"].astype(float)
    )
    landfill_paint_assignment_final["Longitude"] = (
        landfill_paint_assignment_final["Longitude"].astype(float)
    )

    LMOP_validate_2022["Latitude"] = LMOP_validate_2022["Latitude"].astype(float)
    LMOP_validate_2022["Longitude"] = LMOP_validate_2022["Longitude"].astype(float)

    LMOP_sub_2022 = LMOP_validate_2022[
        [
            "Landfill Name",
            "Physical Address",
            "Latitude",
            "Longitude",
            "Annual Waste Acceptance Rate (tons per year)",
        ]
    ].copy()

    LMOP_sub_2022 = LMOP_sub_2022.drop_duplicates(
        subset=["Latitude", "Longitude"]
    )

    for df in (landfill_paint_assignment_final, LMOP_sub_2022):
        df["lat_r"] = df["Latitude"].round(2)
        df["lon_r"] = df["Longitude"].round(2)

    merged_validate = landfill_paint_assignment_final.merge(
        LMOP_sub_2022,
        on=["lat_r", "lon_r"],
        how="left",
    )

    subset = merged_validate[
        merged_validate["Annual Waste Acceptance Rate (tons per year)"].notna()
    ].copy()

    # Manually remove mismatched facilities identified in original workflow
    subset_drop_DDRT_ID = [
        "344a755f-134a-411a-a6f2-2e353e747475",
        "259dc448-40ca-49c8-bb2f-fc3fbf723742",
        "479d0f70-97c9-473d-a24a-692055242cf2",
        "f1a98f87-20d0-4f8d-a6af-5b97e4e38582",
        "b71be4fc-d68e-4601-a5b8-aaba90c45840",
    ]

    subset = subset[~subset["DDRT_ID"].isin(subset_drop_DDRT_ID)].copy()

    if "2022" not in subset.columns or "2021" not in subset.columns:
        print("Validation skipped: 2021 or 2022 column missing.")
        return None

    subset = subset[subset["2022"] != 0].copy()

    subset["paint_accepted_2022"] = (
        subset["2022"].astype(float) - subset["2021"].astype(float)
    ) / 1000

    subset["paint_accepted_2022_log"] = np.log1p(subset["paint_accepted_2022"])

    subset["Annual Waste Acceptance Rate (metric tonnes)"] = (
        subset["Annual Waste Acceptance Rate (tons per year)"] * 0.907184
    )

    subset["waste_acceptance_log"] = np.log1p(
        subset["Annual Waste Acceptance Rate (metric tonnes)"]
    )

    clean = subset[
        ["paint_accepted_2022_log", "waste_acceptance_log"]
    ].copy()

    clean = clean.replace([np.inf, -np.inf], np.nan).dropna()

    if len(clean) < 3:
        print("Validation skipped: not enough matched validation records.")
        return subset

    corr_coeff, p_value = stats.pearsonr(
        clean["waste_acceptance_log"],
        clean["paint_accepted_2022_log"],
    )

    print(f"Pearson correlation coefficient: {corr_coeff:.4f}")
    print(f"P-value: {p_value:.4f}")

    X = clean[["paint_accepted_2022_log"]].values
    y = clean["waste_acceptance_log"].values

    model = LinearRegression()
    model.fit(X, y)

    y_pred = model.predict(X)
    r2 = r2_score(y, y_pred)

    sort_idx = np.argsort(X.flatten())
    X_sorted = X.flatten()[sort_idx]
    y_pred_sorted = y_pred[sort_idx]

    plt.rcParams["font.family"] = "Arial"
    plt.rcParams["font.size"] = 10

    plt.figure(figsize=(10, 8), constrained_layout=True)

    plt.scatter(
        X,
        y,
        color="blue",
        alpha=0.6,
        label="Data",
        edgecolors="k",
    )

    plt.plot(
        X_sorted,
        y_pred_sorted,
        color="red",
        linewidth=2,
        label="Linear fit",
    )

    plt.xlabel(
        "Log-transformed predicted paint mass assigned in 2022\nln(1 + tonnes)",
        fontsize=16,
    )

    plt.ylabel(
        "Log-transformed waste accepted in 2022 from LMOP\nln(1 + tonnes)",
        fontsize=16,
    )

    plt.text(
        0.05,
        0.90,
        f"Pearson r = {corr_coeff:.2f}\n"
        f"p-value = {p_value:.3g}\n"
        f"$R^2$ = {r2:.2f}",
        transform=plt.gca().transAxes,
        fontsize=14,
        fontdict={"family": "Arial"},
    )

    plt.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.7)
    plt.legend()
    plt.tight_layout()

    fig_path = LANDFILL_RESULTS_DIR / "landfill_assignment_validation.png"
    plt.savefig(fig_path, dpi=600, bbox_inches="tight")
    plt.close()

    print(f"Saved: {fig_path}")

    subset.to_csv(
        LANDFILL_RESULTS_DIR / "landfill_assignment_validation_data.csv",
        index=False,
    )

    print("Saved: landfill_assignment_validation_data.csv")

    return subset


def main():
    print("Checking required files...")
    check_required_files()

    print("Loading assignment files...")
    landfill_paint_assignment = pd.read_csv(
        TRANSPORTATION_ASSIGNMENT_DIR / "landfills_paint_assignment_v2.csv"
    )

    landfill_pfas_assignment = pd.read_csv(
        TRANSPORTATION_ASSIGNMENT_DIR / "landfills_pfas_assignment_v2.csv"
    )

    # Clean DDRT_ID
    for df in (landfill_paint_assignment, landfill_pfas_assignment):
        if "DDRT_ID" in df.columns:
            df["DDRT_ID"] = df["DDRT_ID"].astype(str).str.strip("{}")

    print("Loading processed C&D landfill metadata...")
    cd_landfills_filtered = pd.read_csv(
        PROCESSED_LANDFILL_DIR / "cd_landfills_filtered.csv"
    )

    cd_landfills_clean = clean_cd_landfills_for_join(cd_landfills_filtered)

    print("Spatially joining landfills to county information...")
    gdf_joined = spatial_join_landfills_to_counties(cd_landfills_clean)

    print("Merging county information to PFAS assignment...")
    landfill_pfas_assignment_final = insert_joined_columns_after_facility_y(
        landfill_pfas_assignment,
        gdf_joined,
    )

    # Assignment input is gram; convert to tonnes
    landfill_pfas_assignment_final.loc[:, "2000":"2060"] = (
        landfill_pfas_assignment_final.loc[:, "2000":"2060"].astype(float)
        / 1_000_000
    )

    pfas_out = LANDFILL_RESULTS_DIR / "landfill_pfas_assignment_final.csv"
    landfill_pfas_assignment_final.to_csv(pfas_out, index=False)
    print(f"Saved: {pfas_out}")

    print("Merging county information to paint mass assignment...")
    landfill_paint_assignment_final = insert_joined_columns_after_facility_y(
        landfill_paint_assignment,
        gdf_joined,
    )

    paint_out = LANDFILL_RESULTS_DIR / "landfill_paint_assignment_final.csv"
    landfill_paint_assignment_final.to_csv(paint_out, index=False)
    print(f"Saved: {paint_out}")

    print("Loading processed PFAS parameter table...")
    params_scenarios = pd.read_csv(
        PROCESSED_NATIONAL_DIR / "pfas_parameters_processed.csv",
        index_col="parameter",
    )

    print("Calculating landfill leachate and LFG emissions...")
    landfill_leachate_final, landfill_LFG_final, landfill_emission_final = (
        calculate_landfill_emissions(
            landfill_paint_assignment_final,
            params_scenarios,
        )
    )

    leachate_out = LANDFILL_RESULTS_DIR / "landfill_leachate_final.csv"
    lfg_out = LANDFILL_RESULTS_DIR / "landfill_LFG_final.csv"
    emission_out = LANDFILL_RESULTS_DIR / "landfill_emission_final.csv"

    landfill_leachate_final.to_csv(leachate_out, index=False)
    landfill_LFG_final.to_csv(lfg_out, index=False)
    landfill_emission_final.to_csv(emission_out, index=False)

    print(f"Saved: {leachate_out}")
    print(f"Saved: {lfg_out}")
    print(f"Saved: {emission_out}")

    print("Running landfill allocation validation...")
    run_validation(landfill_paint_assignment_final)

    print("Landfill model finished.")


if __name__ == "__main__":
    main()