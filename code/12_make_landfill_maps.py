"""
12_make_landfill_maps.py

Generate combined landfill-level Figure 4 style visualization.

Panels:
(a) 2020 landfill PFAS accumulation map
(b) landfill PFAS accumulation trajectories, 2000–2060
(c) 2020 landfill PFAS emission map
(d) landfill PFAS emission trajectories, 2000–2060

Inputs:
- results/landfill/landfill_pfas_assignment_final.csv
- results/landfill/landfill_emission_final.csv

Output:
- results/figures/landfill_maps/Figure_4_landfill_combined.png
"""

import html
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.lines import Line2D

CODE_DIR = Path(__file__).resolve().parent
sys.path.append(str(CODE_DIR))

from config import LANDFILL_RESULTS_DIR, LANDFILL_MAP_DIR, SHAPEFILE_DIR


# =========================================================
# Global plot settings
# =========================================================

mpl.rcParams["font.family"] = "Arial"
mpl.rcParams["pdf.fonttype"] = 42
mpl.rcParams["ps.fonttype"] = 42


YEARS = list(range(2000, 2061))
YEAR_COLS = [str(y) for y in YEARS]


TYPE_COLORS = {
    "MSW landfill": "#c44e52",
    "C&D landfill": "#4c72b0",
}


# colors for the top-ranked landfills in HIGHLIGHT_YEAR (rank 1, 2, 3)
HIGHLIGHT_YEAR = "2060"
HIGHLIGHT_COLORS = ["#c44e52", "#4c72b0", "#55a868"]
N_HIGHLIGHT = len(HIGHLIGHT_COLORS)

# fraction of the map width by which the maps are shifted right,
# leaving room for the legends at the lower left
MAP_X_SHIFT = 0.14

HIGHLIGHT_FONTSIZE = 13
HIGHLIGHT_LABEL_WIDTH = 30

# optional short display names for long facility names (labels only;
# ranking is unaffected). Names not listed here use the Company column.
DISPLAY_NAME_OVERRIDES = {
    "Charles M Hinton Jr Regional Landfill and Wood Recycling Facility":
        "Hinton Regional Landfill",
}


STATE_FIPS_TO_ABBR = {
    1: "AL", 2: "AK", 4: "AZ", 5: "AR", 6: "CA", 8: "CO", 9: "CT",
    10: "DE", 11: "DC", 12: "FL", 13: "GA", 15: "HI", 16: "ID", 17: "IL",
    18: "IN", 19: "IA", 20: "KS", 21: "KY", 22: "LA", 23: "ME", 24: "MD",
    25: "MA", 26: "MI", 27: "MN", 28: "MS", 29: "MO", 30: "MT", 31: "NE",
    32: "NV", 33: "NH", 34: "NJ", 35: "NM", 36: "NY", 37: "NC", 38: "ND",
    39: "OH", 40: "OK", 41: "OR", 42: "PA", 44: "RI", 45: "SC", 46: "SD",
    47: "TN", 48: "TX", 49: "UT", 50: "VT", 51: "VA", 53: "WA", 54: "WV",
    55: "WI", 56: "WY", 72: "PR",
}


# =========================================================
# Data loading
# =========================================================

def find_state_boundaries():
    """
    Load U.S. state boundaries.

    Preferred:
    - data/input/shapefiles/tl_2020_us_state/tl_2020_us_state.shp

    Fallback:
    - data/input/shapefiles/tl_2018_us_state/tl_2018_us_state.shp
    - dissolve county boundaries to state-level polygons
    """

    candidates = [
        SHAPEFILE_DIR / "tl_2020_us_state" / "tl_2020_us_state.shp",
        SHAPEFILE_DIR / "tl_2018_us_state" / "tl_2018_us_state.shp",
        SHAPEFILE_DIR / "tl_2020_us_state.shp",
    ]

    for p in candidates:
        if p.exists():
            states = gpd.read_file(p)
            states = states[["NAME", "STATEFP", "geometry"]].copy()
            # keep contiguous U.S. only (drop AK, HI and territories)
            states = states[
                ~states["STATEFP"].isin(
                    ["02", "15", "72", "78", "60", "66", "69"]
                )
            ].copy()
            return states.to_crs("EPSG:5070")

    county_candidates = [
        SHAPEFILE_DIR / "tl_2018_us_county" / "tl_2018_us_county.shp",
        SHAPEFILE_DIR / "tl_2020_us_county" / "tl_2020_us_county.shp",
    ]

    for p in county_candidates:
        if p.exists():
            counties = gpd.read_file(p)
            counties = counties[
                ~counties["STATEFP"].isin(
                    ["02", "15", "72", "78", "60", "66", "69"]
                )
            ].copy()

            states = counties.dissolve(by="STATEFP").reset_index()
            states["NAME"] = states["STATEFP"]

            return states[["NAME", "STATEFP", "geometry"]].to_crs("EPSG:5070")

    raise FileNotFoundError(
        "State or county shapefile not found under data/input/shapefiles/."
    )


def load_landfill_results(filename):
    """
    Load landfill-level results and convert to GeoDataFrame.

    Required columns:
    - facility_x or Longitude
    - facility_y or Latitude
    - 2000–2060
    - LF-MSW, optional
    """

    df = pd.read_csv(LANDFILL_RESULTS_DIR / filename)

    for col in YEAR_COLS:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    lon_col = "facility_x" if "facility_x" in df.columns else "Longitude"
    lat_col = "facility_y" if "facility_y" in df.columns else "Latitude"

    df[lon_col] = pd.to_numeric(df[lon_col], errors="coerce")
    df[lat_col] = pd.to_numeric(df[lat_col], errors="coerce")

    df = df.dropna(subset=[lon_col, lat_col]).copy()

    gdf = gpd.GeoDataFrame(
        df,
        geometry=gpd.points_from_xy(
            df[lon_col],
            df[lat_col],
        ),
        crs="EPSG:4326",
    )

    if "LF-MSW" in gdf.columns:
        gdf["landfill_type"] = np.where(
            gdf["LF-MSW"]
            .fillna("No")
            .astype(str)
            .str.strip()
            .eq("Yes"),
            "MSW landfill",
            "C&D landfill",
        )
    else:
        gdf["landfill_type"] = "C&D landfill"

    return gdf.to_crs("EPSG:5070")


def make_landfill_label(row):
    """
    Build a display label such as "Keegan Landfill, NJ".
    """

    name = html.unescape(str(row.get("Company", ""))).strip()
    name = DISPLAY_NAME_OVERRIDES.get(name, name)

    state = pd.to_numeric(row.get("State"), errors="coerce")
    abbr = STATE_FIPS_TO_ABBR.get(int(state)) if pd.notna(state) else None

    label = f"{name}, {abbr}" if abbr else name

    return textwrap.fill(label, width=HIGHLIGHT_LABEL_WIDTH)


def find_highlight_landfills(gdf):
    """
    Identify the top N_HIGHLIGHT landfills by value in HIGHLIGHT_YEAR.

    Returns a dict {index: label} ordered by rank (highest first).
    """

    top_idx = (
        gdf[HIGHLIGHT_YEAR]
        .astype(float)
        .dropna()
        .sort_values(ascending=False)
        .head(N_HIGHLIGHT)
        .index
    )

    highlighted = {
        idx: make_landfill_label(gdf.loc[idx])
        for idx in top_idx
    }

    print(f"Top {N_HIGHLIGHT} landfills in {HIGHLIGHT_YEAR}:")
    for rank, (idx, label) in enumerate(highlighted.items(), start=1):
        value = float(gdf.loc[idx, HIGHLIGHT_YEAR])
        print(f"  {rank}. {label.replace(chr(10), ' ')}: {value:.4g}")

    return highlighted


# =========================================================
# Map legends
# =========================================================

def add_landfill_type_legend(ax):
    x0 = 0.03
    y0 = 0.03

    ax.text(
        x0, y0 + 0.08,
        "Landfill type",
        transform=ax.transAxes,
        fontsize=8,
        ha="left",
        va="bottom",
    )

    ax.scatter(
        x0,
        y0 + 0.04,
        s=35,
        color=TYPE_COLORS["MSW landfill"],
        transform=ax.transAxes,
        clip_on=False,
    )

    ax.text(
        x0 + 0.03,
        y0 + 0.04,
        "MSW landfill",
        transform=ax.transAxes,
        fontsize=8,
        ha="left",
        va="center",
    )

    ax.scatter(
        x0,
        y0,
        s=35,
        color=TYPE_COLORS["C&D landfill"],
        transform=ax.transAxes,
        clip_on=False,
    )

    ax.text(
        x0 + 0.03,
        y0,
        "C&D landfill",
        transform=ax.transAxes,
        fontsize=8,
        ha="left",
        va="center",
    )


def add_bubble_size_legend(
    ax,
    values,
    size_factor,
    title,
    unit,
):
    positive = values[values > 0]

    if positive.empty:
        return

    if unit == "kg":
        legend_vals = [5, 50, 541]
    else:
        legend_vals = [10, 100, 1626]

    x0 = 0.27
    y0 = -0.03

    ax.text(
        x0,
        y0 + 0.21,
        f"{title} ({unit})",
        transform=ax.transAxes,
        fontsize=8,
        ha="left",
        va="bottom",
    )

    for i, v in enumerate(legend_vals):
        y = y0 + 0.15 - i * 0.06
        s = max(v * size_factor, 8)

        ax.scatter(
            x0,
            y,
            s=s,
            facecolor="lightgrey",
            edgecolor="grey",
            linewidth=0.5,
            alpha=0.8,
            transform=ax.transAxes,
            clip_on=False,
        )

        ax.text(
            x0 + 0.05,
            y,
            f"{v:g}",
            transform=ax.transAxes,
            fontsize=8,
            ha="left",
            va="center",
        )


# =========================================================
# Plotting functions
# =========================================================

def get_map_extent(states, *gdfs, margin=0.05):
    """
    Common map extent: union of state boundaries and all landfill points,
    padded like matplotlib's default autoscale margins.
    """

    bounds = np.vstack(
        [states.total_bounds] + [g.total_bounds for g in gdfs]
    )

    minx, miny = bounds[:, 0].min(), bounds[:, 1].min()
    maxx, maxy = bounds[:, 2].max(), bounds[:, 3].max()

    dx = margin * (maxx - minx)
    dy = margin * (maxy - miny)

    return minx - dx, miny - dy, maxx + dx, maxy + dy


def plot_map_panel(
    ax,
    states,
    gdf,
    size_values,
    size_factor,
    size_title,
    size_unit,
    extent,
):
    """
    Plot landfill bubble map.

    extent: (minx, miny, maxx, maxy) shared by all map panels.
    """

    states.plot(
        ax=ax,
        color="white",
        edgecolor="lightgrey",
        linewidth=0.35,
    )

    for landfill_type, sub in gdf.groupby("landfill_type"):
        color = TYPE_COLORS.get(landfill_type, "grey")

        sizes = np.maximum(
            size_values.loc[sub.index] * size_factor,
            8,
        )

        sub.plot(
            ax=ax,
            markersize=sizes,
            color=color,
            alpha=0.70,
            edgecolor="none",
        )

    states.boundary.plot(
        ax=ax,
        color="lightgrey",
        linewidth=0.25,
    )

    # use a shared extent so all map panels align; shift the map right
    # (legends are in axes coordinates and stay in place)
    minx, miny, maxx, maxy = extent
    shift = MAP_X_SHIFT * (maxx - minx)
    ax.set_xlim(minx - shift, maxx - shift)
    ax.set_ylim(miny, maxy)

    add_landfill_type_legend(ax)
    add_bubble_size_legend(
        ax=ax,
        values=size_values,
        size_factor=size_factor,
        title=size_title,
        unit=size_unit,
    )

    ax.set_axis_off()


def plot_timeseries_panel(
    ax,
    df,
    ylabel,
    highlighted,
):
    """
    Plot all landfill trajectories and highlight the top-ranked facilities.

    highlighted: dict {index: label} ordered by rank (highest first).
    """

    data = df[YEAR_COLS].astype(float)

    for idx, row in data.iterrows():
        if idx in highlighted:
            continue

        ax.plot(
            YEARS,
            row.values,
            color="lightgrey",
            linewidth=0.25,
            alpha=0.45,
            zorder=1,
        )

    for rank, idx in enumerate(highlighted):
        ax.plot(
            YEARS,
            data.loc[idx].values,
            linewidth=2.4,
            color=HIGHLIGHT_COLORS[rank],
            zorder=3,
        )

    ax.set_xlim([2000, 2060])

    # stack labels downward in rank order so they never overlap
    y_min, y_max = ax.get_ylim()
    ax_height_in = ax.get_position().height * ax.figure.get_figheight()
    line_height = (
        HIGHLIGHT_FONTSIZE * 1.25 / 72 / ax_height_in * (y_max - y_min)
    )
    gap = 0.3 * line_height

    prev_bottom = None

    for rank, (idx, label) in enumerate(highlighted.items()):
        y_end = data.loc[idx, YEAR_COLS[-1]]
        n_lines = label.count("\n") + 1

        if prev_bottom is None:
            y_text = y_end
        else:
            y_text = min(y_end, prev_bottom - gap - n_lines * line_height)

        ax.annotate(
            label,
            xy=(YEARS[-1], y_end),
            xytext=(2041, y_text),
            fontsize=HIGHLIGHT_FONTSIZE,
            color=HIGHLIGHT_COLORS[rank],
            va="bottom",
            linespacing=1.0,
        )

        prev_bottom = y_text

    ax.set_facecolor("white")

    for spine in ax.spines.values():
        spine.set_color("black")
        spine.set_linewidth(1)

    ax.spines["right"].set_visible(False)
    ax.spines["top"].set_visible(False)

    ax.tick_params(
        axis="x",
        colors="black",
        direction="out",
        length=5,
        width=1,
        labelsize=11,
    )

    ax.tick_params(
        axis="y",
        colors="black",
        direction="out",
        length=5,
        width=1,
        labelsize=11,
    )

    ax.set_ylabel(ylabel, fontsize=13, labelpad=6)


def add_panel_label(
    ax,
    label,
    x,
    y,
):
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=24,
        fontweight="bold",
    )


# =========================================================
# Main combined figure
# =========================================================

def make_combined_landfill_figure():
    states = find_state_boundaries()

    gdf_accu = load_landfill_results(
        "landfill_pfas_assignment_final.csv"
    )

    gdf_emit = load_landfill_results(
        "landfill_emission_final.csv"
    )

    # emission data are g/year; plot in mg/year
    emit_year_cols = [c for c in gdf_emit.columns if str(c).isdigit()]
    gdf_emit[emit_year_cols] = gdf_emit[emit_year_cols].astype(float) * 1000

    highlighted_accu = find_highlight_landfills(gdf_accu)
    highlighted_emit = find_highlight_landfills(gdf_emit)

    map_extent = get_map_extent(states, gdf_accu, gdf_emit)

    fig = plt.figure(figsize=(18, 10))

    gs = gridspec.GridSpec(
        2,
        2,
        width_ratios=[2.8, 1.2],
        height_ratios=[1, 1],
        wspace=0.14,
        hspace=0.08,
    )

    # =====================================================
    # (a) Accumulation map
    # =====================================================

    ax_a = plt.subplot(gs[0, 0])

    # accumulation data are tonnes; map legend uses kg
    map_size_values_accu = gdf_accu["2020"].astype(float) * 1000

    plot_map_panel(
        ax=ax_a,
        states=states,
        gdf=gdf_accu,
        size_values=map_size_values_accu,
        size_factor=0.8,
        size_title="PFAS accumulation",
        size_unit="kg",
        extent=map_extent,
    )

    for idx in highlighted_accu.keys():
        if idx in gdf_accu.index:
            gdf_accu.loc[[idx]].plot(
                ax=ax_a,
                markersize=max(
                    map_size_values_accu.loc[idx] * 0.8 * 1.15,
                    120,
                ),
                facecolor="none",
                edgecolor="black",
                linewidth=1.0,
            )

    add_panel_label(
        ax_a,
        "(a)",
        x=0.90,
        y=0.96,
    )

    # =====================================================
    # (b) Accumulation time series
    # =====================================================

    ax_b = plt.subplot(gs[0, 1])

    plot_timeseries_panel(
        ax=ax_b,
        df=gdf_accu,
        ylabel="PFAS accumulation in landfills (tonnes)",
        highlighted=highlighted_accu,
    )

    add_panel_label(
        ax_b,
        "(b)",
        x=0.04,
        y=0.96,
    )

    # =====================================================
    # (c) Emission map
    # =====================================================

    ax_c = plt.subplot(gs[1, 0])

    map_size_values_emit = gdf_emit["2020"].astype(float)

    plot_map_panel(
        ax=ax_c,
        states=states,
        gdf=gdf_emit,
        size_values=map_size_values_emit,
        size_factor=0.25,
        size_title="PFAS emission",
        size_unit="mg/year",
        extent=map_extent,
    )

    for idx in highlighted_emit.keys():
        if idx in gdf_emit.index:
            gdf_emit.loc[[idx]].plot(
                ax=ax_c,
                markersize=max(
                    map_size_values_emit.loc[idx] * 0.25 * 1.15,
                    120,
                ),
                facecolor="none",
                edgecolor="black",
                linewidth=1.0,
            )

    add_panel_label(
        ax_c,
        "(c)",
        x=0.90,
        y=0.96,
    )

    # =====================================================
    # (d) Emission time series
    # =====================================================

    ax_d = plt.subplot(gs[1, 1])

    # time series in g/year (map legend in panel c stays in mg/year)
    gdf_emit_g = gdf_emit.copy()
    gdf_emit_g[emit_year_cols] = gdf_emit_g[emit_year_cols] / 1000

    plot_timeseries_panel(
        ax=ax_d,
        df=gdf_emit_g,
        ylabel="PFAS emission through landfill\nleachate & gas (g/year)",
        highlighted=highlighted_emit,
    )

    add_panel_label(
        ax_d,
        "(d)",
        x=0.04,
        y=0.96,
    )

    output_path = (
        LANDFILL_MAP_DIR
        / "Figure_4_landfill_combined.png"
    )

    plt.savefig(
        output_path,
        dpi=600,
        bbox_inches="tight",
    )

    plt.close()

    print(f"Saved: {output_path}")


def main():
    LANDFILL_MAP_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    make_combined_landfill_figure()

    print("Combined landfill figure generated.")


if __name__ == "__main__":
    main()