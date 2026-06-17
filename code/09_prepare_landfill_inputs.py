"""
09_prepare_landfill_inputs.py

Prepare C&D landfill input data for transportation allocation and landfill-level modeling.

Input:
- data/input/landfill/Landfills Construction and Demolition Debris (EPA 2022).xlsx

Output:
- data/processed/landfill/cd_landfills_filtered.csv
- data/processed/landfill/cd_landfills_duplicate_coordinate_report.csv
"""

import sys
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
sys.path.append(str(CODE_DIR))

from config import LANDFILL_INPUT_DIR, PROCESSED_LANDFILL_DIR


def main():
    input_file = LANDFILL_INPUT_DIR / "Landfills Construction and Demolition Debris (EPA 2022).xlsx"

    if not input_file.exists():
        raise FileNotFoundError(
            f"Missing input file:\n{input_file}\n\n"
            "Please place the EPA C&D landfill Excel file under data/input/landfill/."
        )

    print("Loading EPA C&D landfill dataset...")
    cd_landfills = pd.read_excel(input_file, engine="openpyxl")

    print(f"Original records: {len(cd_landfills)}")

    # Remove Alaska and Hawaii
    if "State" in cd_landfills.columns:
        cd_landfills = cd_landfills[~cd_landfills["State"].isin(["AK", "HI"])].copy()

    # Ensure numeric coordinates
    df = cd_landfills.copy()
    df["Latitude"] = pd.to_numeric(df["Latitude"], errors="coerce")
    df["Longitude"] = pd.to_numeric(df["Longitude"], errors="coerce")
    df = df.dropna(subset=["Latitude", "Longitude"])

    print(f"Records with valid coordinates: {len(df)}")

    # Check exact coordinate duplicates
    dupe_mask = df.duplicated(subset=["Latitude", "Longitude"], keep=False)
    overlap_exact = df.loc[dupe_mask].sort_values(["Latitude", "Longitude"])

    exact_counts = (
        overlap_exact
        .groupby(["Latitude", "Longitude"])
        .size()
        .reset_index(name="n_sites")
    )

    duplicate_report = PROCESSED_LANDFILL_DIR / "cd_landfills_duplicate_coordinate_report.csv"
    exact_counts.to_csv(duplicate_report, index=False)

    print(f"{len(overlap_exact)} rows involved in exact-coordinate overlaps")
    print(f"Duplicate coordinate report saved to: {duplicate_report}")

    # Keep one facility per exact coordinate pair
    before = len(df)
    cd_landfills_filtered = (
        df.drop_duplicates(subset=["Latitude", "Longitude"], keep="first")
        .reset_index(drop=True)
    )

    removed = before - len(cd_landfills_filtered)
    print(f"Removed {removed} exact-duplicate rows.")
    print(f"Final C&D landfill records: {len(cd_landfills_filtered)}")

    # Clean DDRT_ID if present
    if "DDRT_ID" in cd_landfills_filtered.columns:
        cd_landfills_filtered["DDRT_ID"] = (
            cd_landfills_filtered["DDRT_ID"]
            .astype(str)
            .str.strip("{}")
        )

    output_file = PROCESSED_LANDFILL_DIR / "cd_landfills_filtered.csv"
    cd_landfills_filtered.to_csv(output_file, index=False)

    print(f"Saved: {output_file}")
    print("Landfill input preparation finished.")


if __name__ == "__main__":
    main()