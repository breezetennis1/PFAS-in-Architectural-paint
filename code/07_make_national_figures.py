"""
07_make_national_figures.py

Generate national-level figures using the same plotting style as the original code.

Inputs:
- results/national/PFAS_predict_national_low.csv
- results/national/PFAS_predict_national_mean.csv
- results/national/PFAS_predict_national_high.csv

Outputs:
- results/figures/national/National_estimation_total.png
- results/figures/national/Stacked_national_total_mean.png
- results/figures/national/Stacked_national_total_low.png
- results/figures/national/Stacked_national_total_high.png
"""

import sys
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import ScalarFormatter, MaxNLocator
import matplotlib as mpl
import seaborn as sns

# Same global style as the original analysis script (tick labels at 1.8x the default size)
sns.set(style="white", font_scale=1.8, font="Arial")

CODE_DIR = Path(__file__).resolve().parent
sys.path.append(str(CODE_DIR))

from config import NATIONAL_RESULTS_DIR, NATIONAL_FIGURE_DIR


def format_axis(ax):
    fmt = ScalarFormatter(useMathText=True)
    fmt.set_scientific(True)
    fmt.set_powerlimits((-2, 2))
    ax.yaxis.set_major_formatter(fmt)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.yaxis.get_offset_text().set_fontsize(14)

    ax.set_xlim(2000, 2060)
    ax.set_ylim(bottom=0)
    ax.set_xticks(range(2000, 2061, 10))
    ax.tick_params(axis="x", labelrotation=90)

    try:
        ax.set_box_aspect(0.75)
    except Exception:
        pass


def plot_low_central_high(pfas_low, pfas_mean, pfas_high):
    colors = ["#E64B35", "#4DBBD5", "#00A087"]

    columns = [
        "in_use_stock_total",
        "in_use_emission_total",
        "landfill_accu_total",
        "landfill_emission_total",
    ]

    y_titles = [
        "In-use Stock\n(tonnes)",
        "In-use Emission\n(tonnes/year)",
        "Landfill Accumulation\n(tonnes)",
        "Landfill Emission\n(kg/year)",
    ]

    # plotting scale per panel (model outputs are in tonnes)
    scales = [1, 1, 1, 1000]

    labels = ["(a)", "(b)", "(c)", "(d)"]

    fig, axs = plt.subplots(
        1,
        4,
        figsize=(20, 5),
        sharex=True,
        constrained_layout=True,
    )

    for i, ax in enumerate(axs.flat):
        ax.plot(
            pfas_low["year"],
            pfas_low[columns[i]] * scales[i],
            color=colors[0],
            linestyle="-",
            linewidth=2.5,
            label="Low",
        )

        ax.plot(
            pfas_mean["year"],
            pfas_mean[columns[i]] * scales[i],
            color=colors[1],
            linestyle="-",
            linewidth=2.5,
            label="Central",
        )

        ax.plot(
            pfas_high["year"],
            pfas_high[columns[i]] * scales[i],
            color=colors[2],
            linestyle="-",
            linewidth=3,
            label="High",
        )

        ax.set_ylabel(y_titles[i], fontsize=18)
        ax.text(
            0.02,
            0.98,
            labels[i],
            fontsize=28,
            transform=ax.transAxes,
            fontweight="bold",
            va="top",
            ha="left",
        )

        format_axis(ax)

    handles, labels_ = axs[0].get_legend_handles_labels()

    fig.legend(
        handles,
        labels_,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.05),
        ncol=3,
        frameon=False,
        fontsize=16,
    )

    output = NATIONAL_FIGURE_DIR / "National_estimation_total.png"
    plt.savefig(output, dpi=600, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output}")


def plot_stacked(df, scenario_name, panel_labels):
    colors = [
        "#E64B35",
        (230 / 255, 75 / 255, 53 / 255, 0.5),
        "#00A087",
        (0 / 255, 160 / 255, 135 / 255, 0.5),
    ]

    plots = [
        {
            "stack_cols": [
                "s_vola_indoor",
                "s_nonVola_indoor",
                "s_vola_outdoor",
                "s_nonVola_outdoor",
            ],
            "stack_labels": [
                "Volatile indoor",
                "Nonvolatile indoor",
                "Volatile outdoor",
                "Nonvolatile outdoor",
            ],
            "ylabel": "In-use Stock\n(tonnes)",
        },
        {
            "stack_cols": [
                "F6_vola_indoor",
                "F6_nonVola_indoor",
                "F5_vola_outdoor",
                "F5_nonVola_outdoor",
            ],
            "stack_labels": [
                "Volatile indoor",
                "Nonvolatile indoor",
                "Volatile outdoor",
                "Nonvolatile outdoor",
            ],
            "ylabel": "In-use Emission\n(tonnes/year)",
        },
        {
            "stack_cols": [
                "accu_LF_vola",
                "accu_LF_nonVola",
            ],
            "stack_labels": [
                "Volatile",
                "Nonvolatile",
            ],
            "ylabel": "Landfill Accumulation\n(tonnes)",
        },
        {
            "stack_cols": [
                "F8_vola_LFG",
                "F9_nonVola_leachate",
            ],
            "stack_labels": [
                "Volatile (LFG)",
                "Nonvolatile (Leachate)",
            ],
            "ylabel": "Landfill Emission\n(kg/year)",
            "scale": 1000,
        },
    ]

    years = df["year"]

    fig, axs = plt.subplots(
        1,
        4,
        figsize=(20, 5),
        sharex=True,
        constrained_layout=True,
    )

    for i, ax in enumerate(axs):
        stack_cols = plots[i]["stack_cols"]
        stack_labels = plots[i]["stack_labels"]
        scale = plots[i].get("scale", 1)

        y = df[stack_cols].to_numpy().T * scale

        ax.stackplot(
            years,
            y,
            labels=stack_labels,
            colors=colors[: len(stack_cols)],
        )

        total = df[stack_cols].sum(axis=1) * scale
        ax.plot(
            years,
            total,
            color="k",
            lw=1.3,
            alpha=0.9,
        )

        ax.set_ylabel(plots[i]["ylabel"], fontsize=18)
        ax.margins(x=0)
        ax.tick_params(direction="out", length=5, width=1)

        ax.text(
            0.02,
            0.98,
            panel_labels[i],
            transform=ax.transAxes,
            va="top",
            ha="left",
            fontsize=28,
            fontweight="bold",
        )

        format_axis(ax)

    output = NATIONAL_FIGURE_DIR / f"Stacked_national_total_{scenario_name}.png"
    plt.savefig(output, dpi=600, bbox_inches="tight")
    plt.close()

    print(f"Saved: {output}")


def main():
    pfas_low = pd.read_csv(NATIONAL_RESULTS_DIR / "PFAS_predict_national_low.csv")
    pfas_mean = pd.read_csv(NATIONAL_RESULTS_DIR / "PFAS_predict_national_mean.csv")
    pfas_high = pd.read_csv(NATIONAL_RESULTS_DIR / "PFAS_predict_national_high.csv")

    plot_low_central_high(pfas_low, pfas_mean, pfas_high)

    plot_stacked(
        pfas_mean,
        scenario_name="mean",
        panel_labels=["(e)", "(f)", "(g)", "(h)"],
    )

    plot_stacked(
        pfas_high,
        scenario_name="high",
        panel_labels=["(a)", "(b)", "(c)", "(d)"],
    )

    plot_stacked(
        pfas_low,
        scenario_name="low",
        panel_labels=["(e)", "(f)", "(g)", "(h)"],
    )

    print("National figures generated.")


if __name__ == "__main__":
    main()