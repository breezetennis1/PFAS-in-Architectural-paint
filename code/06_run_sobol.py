"""
06_run_sobol.py

Sobol global sensitivity analysis for national-level PFAS estimates.

Outputs are saved to:
results/uncertainty/
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from joblib import Parallel, delayed
from SALib.sample import sobol
from SALib.analyze import sobol as sobol_analyze

CODE_DIR = Path(__file__).resolve().parent
sys.path.append(str(CODE_DIR))

from config import PROCESSED_NATIONAL_DIR, UNCERTAINTY_RESULTS_DIR
from utils.model_functions import compute_pfas_predict

mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42


def main():
    years_to_analyze = [2020, 2040, 2060]

    # For quick testing, use N = 32.
    # For final results, use N = 512.
    N = 512

    n_jobs = -1
    top_n_evolution = 5

    National_pop = pd.read_csv(
        PROCESSED_NATIONAL_DIR / "national_population.csv",
        index_col="year",
    )

    National_StockSum = pd.read_csv(
        PROCESSED_NATIONAL_DIR / "national_stock_sum.csv",
        index_col=0,
    )

    National_DemSum = pd.read_csv(
        PROCESSED_NATIONAL_DIR / "national_demolition_sum.csv",
        index_col=0,
    )

    params_scenarios = pd.read_csv(
        PROCESSED_NATIONAL_DIR / "pfas_parameters_processed.csv",
        index_col="parameter",
    )

    param_names = params_scenarios.index.tolist()

    problem = {
        "num_vars": len(param_names),
        "names": param_names,
        "bounds": [
            [
                min(
                    float(params_scenarios.loc[p, "low"]),
                    float(params_scenarios.loc[p, "high"]),
                ),
                max(
                    float(params_scenarios.loc[p, "low"]),
                    float(params_scenarios.loc[p, "high"]),
                ),
            ]
            for p in param_names
        ],
    }

    print("Generating Sobol samples...")
    param_values = sobol.sample(problem, N, calc_second_order=False)

    def run_model_extract_years(X):
        params = dict(zip(param_names, X))

        df = compute_pfas_predict(
            params=params,
            params_scenarios=params_scenarios,
            National_pop=National_pop,
            National_StockSum=National_StockSum,
            National_DemSum=National_DemSum,
        )

        outputs = {}

        for yr in years_to_analyze:
            row = df.loc[df["year"] == yr].iloc[0]

            outputs[(yr, "stock")] = row["in_use_stock_total"]
            outputs[(yr, "emission")] = row["in_use_emission_total"]
            outputs[(yr, "landfill_accu")] = row["landfill_accu_total"]
            outputs[(yr, "landfill_emission")] = row["landfill_emission_total"]

        return outputs

    print("Running Sobol model evaluations...")
    results_list = Parallel(n_jobs=n_jobs, verbose=10)(
        delayed(run_model_extract_years)(X) for X in param_values
    )

    Y = {}

    for yr in years_to_analyze:
        for out in ["stock", "emission", "landfill_accu", "landfill_emission"]:
            Y[(yr, out)] = np.array([r[(yr, out)] for r in results_list])

    sobol_tables = {}

    print("Calculating Sobol indices...")

    for yr in years_to_analyze:
        for out in ["stock", "emission", "landfill_accu", "landfill_emission"]:

            Si = sobol_analyze.analyze(
                problem,
                Y[(yr, out)],
                calc_second_order=False,
                print_to_console=False,
            )

            df = pd.DataFrame({
                "parameter": param_names,
                "S1": Si["S1"],
                "S1_conf": Si["S1_conf"],
                "ST": Si["ST"],
                "ST_conf": Si["ST_conf"],
            })

            df["year"] = yr
            df["output"] = out

            sobol_tables[(yr, out)] = (
                df.sort_values("ST", ascending=False)
                .reset_index(drop=True)
            )

    sobol_all = pd.concat(sobol_tables.values(), ignore_index=True)

    sobol_all.to_csv(
        UNCERTAINTY_RESULTS_DIR / "sobol_results_all_years.csv",
        index=False,
    )

    print("Saved: sobol_results_all_years.csv")

    for yr in years_to_analyze:
        print(f"\n===== Sobol ranking for landfill emission ({yr}) =====")
        print(
            sobol_tables[(yr, "landfill_emission")]
            [["parameter", "S1", "ST"]]
            .head(10)
        )

    output_order = [
        "stock",
        "emission",
        "landfill_accu",
        "landfill_emission",
    ]

    output_titles = {
        "stock": "(a) In-use stock",
        "emission": "(b) In-use emission",
        "landfill_accu": "(c) Landfill accumulation",
        "landfill_emission": "(d) Landfill emission",
    }

    for yr in years_to_analyze:
        fig, axes = plt.subplots(2, 2, figsize=(12, 9))
        axes = axes.flatten()

        for ax, out in zip(axes, output_order):
            df_plot = sobol_tables[(yr, out)].sort_values("ST", ascending=True)

            ax.barh(df_plot["parameter"], df_plot["ST"])
            ax.set_title(f"{output_titles[out]} ({yr})", fontsize=12)
            ax.set_xlabel("Total Sobol index (ST)", fontsize=11)
            ax.tick_params(axis="both", labelsize=9)
            ax.grid(True, alpha=0.3)

        plt.tight_layout()

        output_png = UNCERTAINTY_RESULTS_DIR / f"sobol_2x2_{yr}.png"
        output_pdf = UNCERTAINTY_RESULTS_DIR / f"Sobol_2x2_{yr}.pdf"

        plt.savefig(output_png, dpi=600, bbox_inches="tight")
        plt.savefig(output_pdf, bbox_inches="tight")
        plt.close()

        print(f"Saved: {output_png}")
        print(f"Saved: {output_pdf}")

    print("Saved yearly 2x2 Sobol figures.")

    if len(years_to_analyze) >= 2:
        year_1 = years_to_analyze[0]
        year_2 = years_to_analyze[-1]

        fig, axes = plt.subplots(2, 4, figsize=(20, 10), sharex=False, sharey=False)

        panel_labels = {
            (0, 0): "(a)",
            (0, 1): "(b)",
            (0, 2): "(c)",
            (0, 3): "(d)",
            (1, 0): "(e)",
            (1, 1): "(f)",
            (1, 2): "(g)",
            (1, 3): "(h)",
        }

        year_order = [year_1, year_2]

        for r, yr in enumerate(year_order):
            for c, out in enumerate(output_order):
                ax = axes[r, c]
                df_plot = sobol_tables[(yr, out)].sort_values("ST", ascending=True)

                ax.barh(df_plot["parameter"], df_plot["ST"])
                ax.set_title(
                    f"{panel_labels[(r, c)]} {output_titles[out][4:]} ({yr})",
                    fontsize=12,
                )
                ax.set_xlabel("Total Sobol index (ST)", fontsize=10)
                ax.tick_params(axis="both", labelsize=9)
                ax.grid(True, alpha=0.3)

                if c == 0:
                    ax.set_ylabel("Parameter", fontsize=10)

        plt.tight_layout()

        output_compare = (
            UNCERTAINTY_RESULTS_DIR
            / f"sobol_2x4_compare_{year_1}_{year_2}.png"
        )

        plt.savefig(output_compare, dpi=600, bbox_inches="tight")
        plt.close()

        print(f"Saved: {output_compare}")

    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    axes = axes.flatten()

    evolution_titles = {
        "stock": "(a) In-use stock",
        "emission": "(b) In-use emission",
        "landfill_accu": "(c) Landfill accumulation",
        "landfill_emission": "(d) Landfill emission",
    }

    legend_locs = {
        "stock": "upper right",
        "emission": "upper right",
        "landfill_accu": "upper right",
        "landfill_emission": "upper right",
    }

    for ax, out in zip(axes, output_order):
        st_table = pd.DataFrame(index=param_names, columns=years_to_analyze, dtype=float)

        for yr in years_to_analyze:
            df_plot = sobol_tables[(yr, out)].set_index("parameter")
            st_table[yr] = df_plot["ST"].reindex(param_names)

        st_table["max_ST"] = st_table.max(axis=1)
        top_params = (
            st_table["max_ST"]
            .sort_values(ascending=False)
            .head(top_n_evolution)
            .index
            .tolist()
        )

        st_table = st_table.drop(columns="max_ST")

        for p in top_params:
            ax.plot(
                years_to_analyze,
                st_table.loc[p, years_to_analyze].values,
                marker="o",
                linewidth=1.8,
                label=p,
            )

        ax.set_title(evolution_titles[out], fontsize=14)
        ax.set_xlabel("Year", fontsize=12)
        ax.set_ylabel("Total Sobol index (ST)", fontsize=14)
        ax.tick_params(axis="both", labelsize=12)
        ax.grid(True, alpha=0.3)

        ax.legend(
            frameon=False,
            fontsize=10,
            loc=legend_locs[out],
        )

    plt.tight_layout()

    output_evolution = (
        UNCERTAINTY_RESULTS_DIR
        / "sobol_parameter_importance_evolution.png"
    )

    plt.savefig(output_evolution, dpi=600, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output_evolution}")

    for out in output_order:
        st_table = pd.DataFrame(index=param_names, columns=years_to_analyze, dtype=float)

        for yr in years_to_analyze:
            df_plot = sobol_tables[(yr, out)].set_index("parameter")
            st_table[yr] = df_plot["ST"].reindex(param_names)

        output_csv = UNCERTAINTY_RESULTS_DIR / f"sobol_ST_evolution_{out}.csv"
        st_table.to_csv(output_csv)

        print(f"Saved: {output_csv}")

    print("Sobol analysis finished.")


if __name__ == "__main__":
    main()