import sys
from pathlib import Path

import pandas as pd
import numpy as np
import scipy.stats as st

CODE_DIR = Path(__file__).resolve().parent
sys.path.append(str(CODE_DIR))

from config import (
    BUILDING_DIR,
    POPULATION_DIR,
    LANDFILL_INPUT_DIR,
    PARAMETER_DIR,
    PROCESSED_NATIONAL_DIR,
)
from utils.data_loader import load_hist_2000_2019, load_and_merge_full, build_national


def main():
    drop_codes = [
        2013, 2016, 2020, 2050, 2060, 2068, 2070, 2090, 2100, 2105, 2110, 2122,
        2130, 2150, 2158, 2164, 2170, 2180, 2185, 2188, 2195, 2198, 2220, 2230,
        2240, 2261, 2275, 2282, 2290, 15001, 15003, 15005, 15007, 15009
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

    National_StockSum = pd.DataFrame(
        ResStock_National.iloc[:, 1:].sum(), columns=["stock_million_m2"]
    ) / 1_000_000

    National_ConsSum = pd.DataFrame(
        ResCon_National.iloc[:, 1:].sum(), columns=["con_million_m2"]
    ) / 1_000_000

    National_DemSum = pd.DataFrame(
        ResDem_National.iloc[:, 1:].sum(), columns=["dem_million_m2"]
    ) / 1_000_000

    pop_county = pd.read_csv(POPULATION_DIR / "Contiguous US population 1990-2060.csv")
    pop_county = pop_county.drop(
        columns=[
            "StID", "County,State", "1990", "1991", "1992", "1993", "1994",
            "1995", "1996", "1997", "1998", "1999"
        ],
        errors="ignore"
    )

    National_pop = pd.DataFrame(pop_county.iloc[:, 1:].sum(), columns=["national_pop"])
    National_pop.index = pd.to_numeric(National_pop.index, errors="coerce").astype(int)
    National_pop.index.name = "year"

    sales_data = {
        "year": [2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025],
        "sales": [815.2, 824.9, 856.5, 839.3, 813.2, 790.7, 812, 827.6],
    }
    sales_df = pd.DataFrame(sales_data).set_index("year")
    sales_df = sales_df.rename(columns={"sales": "sales_million_gallons"})

    # Make sure all year indices are integers before joining
    sales_df.index = sales_df.index.astype(int)
    National_StockSum.index = National_StockSum.index.astype(int)
    National_ConsSum.index = National_ConsSum.index.astype(int)
    National_DemSum.index = National_DemSum.index.astype(int)
    National_pop.index = National_pop.index.astype(int)

    df_sales = (
        sales_df[["sales_million_gallons"]]
        .join(National_StockSum, how="inner")
        .join(National_ConsSum, how="inner")
        .join(National_pop, how="inner")
    )

    df_sales = df_sales.loc[[2020, 2021, 2022, 2023, 2024, 2025]].dropna()

    df_sales["PerCap_sales"] = (
        df_sales["sales_million_gallons"] * 1_000_000 / df_sales["national_pop"]
    )

    n = len(df_sales)
    mean = df_sales["PerCap_sales"].mean()
    std = df_sales["PerCap_sales"].std(ddof=1)
    t_crit = st.t.ppf(0.975, df=n - 1)
    ci_lower = mean - t_crit * std / np.sqrt(n)
    ci_upper = mean + t_crit * std / np.sqrt(n)

    lmop = pd.read_excel(
        LANDFILL_INPUT_DIR / "landfilllmopdata.xlsx",
        sheet_name="LMOP Database",
        engine="openpyxl"
    )
    lmop = lmop.dropna(subset=["LFG Generated (mmscfd)", "Current Landfill Area (acres)"])

    lmop["LFG_gen_rate"] = (
        lmop["LFG Generated (mmscfd)"] * 0.02833 * 1_000_000
        / lmop["Current Landfill Area (acres)"] / 0.404686
    )

    s = lmop["LFG_gen_rate"].astype(float).dropna()
    q1 = s.quantile(0.25)
    q3 = s.quantile(0.75)
    iqr = q3 - q1
    s_iqr = s[(s >= q1 - 1.5 * iqr) & (s <= q3 + 1.5 * iqr)]

    lfg_low = s_iqr.quantile(0.25)
    lfg_mean = s_iqr.median()
    lfg_high = s_iqr.quantile(0.75)

    params = pd.read_csv(PARAMETER_DIR / "pfas_parameters.csv").set_index("parameter")
    params.loc["Per capital sales", ["low", "mean", "high"]] = [ci_lower, mean, ci_upper]
    params.loc["LFG_gen_rate", ["low", "mean", "high"]] = [lfg_low, lfg_mean, lfg_high]

    National_pop.to_csv(PROCESSED_NATIONAL_DIR / "national_population.csv")
    National_StockSum.to_csv(PROCESSED_NATIONAL_DIR / "national_stock_sum.csv")
    National_ConsSum.to_csv(PROCESSED_NATIONAL_DIR / "national_construction_sum.csv")
    National_DemSum.to_csv(PROCESSED_NATIONAL_DIR / "national_demolition_sum.csv")
    params.to_csv(PROCESSED_NATIONAL_DIR / "pfas_parameters_processed.csv")

    print("Prepared national inputs and processed parameter table.")


if __name__ == "__main__":
    main()