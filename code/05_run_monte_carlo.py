"""
05_run_monte_carlo.py

Monte Carlo uncertainty analysis for national-level PFAS estimates.

Outputs are saved to:
results/uncertainty/
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from scipy.stats import norm
import seaborn as sns

# Same global style as the original analysis script (explicit font sizes below override the scale)
sns.set(style="white", font_scale=1.8, font="Arial")

CODE_DIR = Path(__file__).resolve().parent
sys.path.append(str(CODE_DIR))

from config import PROCESSED_NATIONAL_DIR, UNCERTAINTY_RESULTS_DIR
from utils.model_functions import compute_pfas_predict

mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42


UNIFORM_PARAMS = {
    "Loss rate_nonVola_indoor",
    "Loss rate_nonVola_outdoor",
    "HL_vola_indoor",
    "HL_vola_outdoor",
}

OUTPUT_COLS = [
    "in_use_stock_total",
    "in_use_emission_total",
    "landfill_accu_total",
    "landfill_emission_total",
]


def sample_uniform(low, high, rng):
    return rng.uniform(low, high)


def sample_lognormal(low, mean, high, rng):
    z975 = norm.ppf(0.975)
    mu = np.log(mean)
    sigma = (np.log(high) - np.log(low)) / (2 * z975)
    return rng.lognormal(mu, sigma)


def draw_parameters(params_scenarios, uniform_params, rng):
    params = {}

    for p in params_scenarios.index:
        low = float(params_scenarios.loc[p, "low"])
        mean = float(params_scenarios.loc[p, "mean"])
        high = float(params_scenarios.loc[p, "high"])

        lo = min(low, high)
        hi = max(low, high)

        if p in uniform_params:
            params[p] = sample_uniform(lo, hi, rng)
        else:
            params[p] = sample_lognormal(lo, mean, hi, rng)

    return params


def run_monte_carlo_timeseries(
    n_runs,
    params_scenarios,
    uniform_params,
    National_pop,
    National_StockSum,
    National_DemSum,
    seed=42,
):
    rng = np.random.default_rng(seed)
    results = []

    for i in range(n_runs):
        params = draw_parameters(params_scenarios, uniform_params, rng)

        df = compute_pfas_predict(
            params=params,
            params_scenarios=params_scenarios,
            National_pop=National_pop,
            National_StockSum=National_StockSum,
            National_DemSum=National_DemSum,
        )

        df_out = df[["year"] + OUTPUT_COLS].copy()
        df_out["iteration"] = i
        results.append(df_out)

        if (i + 1) % 100 == 0:
            print(f"{i + 1} runs finished")

    mc_results = pd.concat(results, ignore_index=True)
    return mc_results


def summarize_monte_carlo(mc_results):
    summary = (
        mc_results
        .groupby("year")[OUTPUT_COLS]
        .quantile([0.025, 0.5, 0.975])
        .unstack()
    )

    q_map = {
        0.025: "p2_5",
        0.5: "median",
        0.975: "p97_5",
    }

    summary.columns = [f"{col[0]}_{q_map[col[1]]}" for col in summary.columns]
    summary = summary.reset_index()

    return summary


def plot_monte_carlo_summary(summary):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    axes = axes.flatten()

    # (column, y label, title, plotting scale; model outputs are in tonnes)
    plot_info = [
        ("in_use_stock_total", "tonnes", "(a) In-use stock", 1),
        ("in_use_emission_total", "tonnes/year", "(b) In-use emission", 1),
        ("landfill_accu_total", "tonnes", "(c) Landfill accumulation", 1),
        ("landfill_emission_total", "kg/year", "(d) Landfill emission", 1000),
    ]

    for ax, (var, ylabel, title, scale) in zip(axes, plot_info):
        x = summary["year"]
        y_med = summary[f"{var}_median"] * scale
        y_low = summary[f"{var}_p2_5"] * scale
        y_high = summary[f"{var}_p97_5"] * scale

        ax.plot(x, y_med, linewidth=1.8, label="Median")
        ax.fill_between(
            x,
            y_low,
            y_high,
            alpha=0.3,
            label="95% uncertainty interval",
        )

        ax.set_title(title, fontsize=14)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.tick_params(axis="both", labelsize=12)
        ax.grid(True, alpha=0.3)

    axes[2].set_xlabel("Year", fontsize=12)
    axes[3].set_xlabel("Year", fontsize=12)

    axes[0].legend(frameon=False, fontsize=12)

    plt.tight_layout()

    output_png = UNCERTAINTY_RESULTS_DIR / "Monte_Carlo_Analysis.png"
    plt.savefig(output_png, dpi=600, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output_png}")


def main():
    # For quick testing, use n_runs = 20.
    # For final results, use n_runs = 10000.
    n_runs = 10000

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

    print("Running Monte Carlo uncertainty analysis...")

    mc_results = run_monte_carlo_timeseries(
        n_runs=n_runs,
        params_scenarios=params_scenarios,
        uniform_params=UNIFORM_PARAMS,
        National_pop=National_pop,
        National_StockSum=National_StockSum,
        National_DemSum=National_DemSum,
        seed=42,
    )

    mc_results.to_csv(
        UNCERTAINTY_RESULTS_DIR / "monte_carlo_results.csv",
        index=False,
    )

    print("Saved: monte_carlo_results.csv")

    summary = summarize_monte_carlo(mc_results)

    summary.to_csv(
        UNCERTAINTY_RESULTS_DIR / "monte_carlo_summary.csv",
        index=False,
    )

    print("Saved: monte_carlo_summary.csv")

    plot_monte_carlo_summary(summary)

    print("Monte Carlo analysis finished.")


if __name__ == "__main__":
    main()