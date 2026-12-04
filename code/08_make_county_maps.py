"""
08_make_county_maps.py

Generate county-level maps using the same style as the original mapping code:
- Quantile-based map classification
- YlOrRd colormap
- Thin white county borders
- Short gradient colorbar
- Maps for 2020, 2040, and 2060

Inputs:
- results/county/in_use_stock_county.csv
- results/county/in_use_emission_county.csv
- results/county/landfill_ac
cu_county.csv
- results/county/landfill_emission_county.csv
- results/county/pc_in_use_stock_county.csv
- results/county/pc_in_use_emission_county.csv
- data/input/shapefiles/tl_2018_us_county/tl_2018_us_county.shp

Outputs:
- results/figures/county_maps/*.png
"""

import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib as mpl
import matplotlib.pyplot as plt
import mapclassify as mc
from matplotlib.ticker import FuncFormatter

mpl.rcParams["font.family"] = "Arial"

CODE_DIR = Path(__file__).resolve().parent
sys.path.append(str(CODE_DIR))

from config import COUNTY_RESULTS_DIR, COUNTY_MAP_DIR, SHAPEFILE_DIR


YEARS = [2020, 2040, 2060]


def safe_name(title: str) -> str:
    """Make a safe filename from a plot title."""
    s = re.sub(r"[^\w\-]+", "_", title).strip("_")
    return s[:150]


def load_county_boundaries():
    """
    Load contiguous U.S. county boundaries from local shapefile.
    """
    shp_path = SHAPEFILE_DIR / "tl_2018_us_county" / "tl_2018_us_county.shp"

    if not shp_path.exists():
        raise FileNotFoundError(
            f"County shapefile not found: {shp_path}\n"
            "Please place the complete Census county shapefile folder under:\n"
            "data/input/shapefiles/tl_2018_us_county/"
        )

    gdf = gpd.read_file(shp_path)

    counties = gdf[["GEOID", "STATEFP", "NAME", "geometry"]].copy()

    # Remove Alaska, Hawaii, Puerto Rico, and territories
    counties = counties[
        ~counties["STATEFP"].isin(["02", "15", "72", "78", "60", "66", "69"])
    ].copy()

    counties = counties.to_crs("EPSG:5070")

    return counties


def year_col(df, year):
    """Return the column name matching the requested year."""
    y = str(year)
    if y in df.columns:
        return y

    for c in df.columns:
        if str(c) == y:
            return c

    raise KeyError(f"Year column '{year}' not found.")


def plot_county_map_quantiles(
    df,
    year,
    counties,
    title,
    unit="tonnes",
    k=7,
    cmap_name="YlOrRd",
    short_bar=0.5,
    bar_fraction=0.04,
    geoid_col="GeoID",
    save_dir=None,
    dpi=600,
):
    """
    Draw one county-level map using quantile bins on the map and a gradient legend.
    """

    col = year_col(df, year)

    tmp = df[[geoid_col, col]].copy()
    tmp["GEOID"] = (
        tmp[geoid_col]
        .astype(float)
        .astype(int)
        .astype(str)
        .str.zfill(5)
    )

    valcol = f"value_{year}"
    tmp = tmp.rename(columns={col: valcol})
    tmp[valcol] = pd.to_numeric(tmp[valcol], errors="coerce")

    g = counties.merge(tmp[["GEOID", valcol]], on="GEOID", how="left").to_crs("EPSG:5070")

    fig, ax = plt.subplots(figsize=(11, 6), constrained_layout=True)

    vals = g[valcol].astype(float).dropna()

    if vals.empty:
        ax.text(
            0.5,
            0.5,
            "No data",
            ha="center",
            va="center",
            transform=ax.transAxes,
        )
        ax.set_title(title)
        ax.set_axis_off()

        if save_dir:
            os.makedirs(save_dir, exist_ok=True)
            outfile = os.path.join(save_dir, safe_name(title) + ".png")
            fig.savefig(outfile, dpi=dpi, bbox_inches="tight")

        plt.close()
        return

    vmin = float(vals.min())
    vmax = float(vals.max())

    base_cmap = mpl.colormaps.get_cmap(cmap_name)
    discrete_cmap = mpl.colors.ListedColormap(base_cmap(np.linspace(0, 1, k)))

    classifier = mc.Quantiles(vals, k=k)
    boundaries = np.r_[vmin, classifier.bins]
    map_norm = mpl.colors.BoundaryNorm(
        boundaries,
        ncolors=discrete_cmap.N,
        clip=True,
    )

    g.plot(
        ax=ax,
        column=valcol,
        cmap=discrete_cmap,
        norm=map_norm,
        linewidth=0.05,
        edgecolor="white",
        missing_kwds={
            "color": "lightgrey",
            "label": "No data",
        },
    )

    ax.set_axis_off()

    for spine in ax.spines.values():
        spine.set_visible(False)

    # Gradient colorbar with min/max only
    grad_norm = mpl.colors.Normalize(vmin=vmin, vmax=vmax)
    mappable = mpl.cm.ScalarMappable(norm=grad_norm, cmap=base_cmap)
    mappable.set_array([])

    cbar = fig.colorbar(
        mappable,
        ax=ax,
        location="right",
        fraction=bar_fraction,
        pad=0.02,
        shrink=short_bar,
        anchor=(0.5, 0.5),
    )

    cbar.ax.set_frame_on(False)
    cbar.set_ticks([vmin, vmax])

    fmt = FuncFormatter(lambda x, pos: f"{x:,.2f}")
    cbar.ax.yaxis.set_major_formatter(fmt)
    cbar.ax.yaxis.set_label_position("right")
    cbar.ax.yaxis.tick_right()
    cbar.set_label(unit, rotation=90, labelpad=12)

    ax.set_title(title, fontsize=16)

    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        outfile = os.path.join(save_dir, safe_name(title) + ".png")
        fig.savefig(outfile, dpi=dpi, bbox_inches="tight")

    plt.close()

    print(f"Saved: {outfile}")


def plot_all_county_maps(
    counties,
    df_list,
    names,
    years,
    units_per_df,
    cmap_name="YlOrRd",
    k=7,
    short_bar=0.5,
    bar_fraction=0.04,
    save_dir=None,
    dpi=600,
):
    """
    Generate one map for each dataset-year combination.
    """
    for df, name, unit in zip(df_list, names, units_per_df):
        for yr in years:
            title = f"{name} ({yr})"
            plot_county_map_quantiles(
                df=df,
                year=yr,
                counties=counties,
                title=title,
                unit=unit,
                k=k,
                cmap_name=cmap_name,
                short_bar=short_bar,
                bar_fraction=bar_fraction,
                save_dir=save_dir,
                dpi=dpi,
            )


def main():
    counties = load_county_boundaries()

    in_use_stock_county = pd.read_csv(COUNTY_RESULTS_DIR / "in_use_stock_county.csv")
    in_use_emission_county = pd.read_csv(COUNTY_RESULTS_DIR / "in_use_emission_county.csv")
    landfill_accu_county = pd.read_csv(COUNTY_RESULTS_DIR / "landfill_accu_county.csv")
    landfill_emission_county = pd.read_csv(COUNTY_RESULTS_DIR / "landfill_emission_county.csv")
    pc_in_use_stock_county = pd.read_csv(COUNTY_RESULTS_DIR / "pc_in_use_stock_county.csv")
    pc_in_use_emission_county = pd.read_csv(COUNTY_RESULTS_DIR / "pc_in_use_emission_county.csv")

    # Avoid negative stock values caused by numerical artifacts
    year_columns = [str(y) for y in range(2000, 2061)]
    existing_year_columns = [c for c in year_columns if c in in_use_stock_county.columns]
    in_use_stock_county[existing_year_columns] = (
        in_use_stock_county[existing_year_columns]
        .apply(pd.to_numeric, errors="coerce")
        .clip(lower=0)
    )

    # Landfill emissions are mapped in kg/year (model outputs are in tonnes)
    emission_year_columns = [c for c in year_columns if c in landfill_emission_county.columns]
    landfill_emission_county[emission_year_columns] = (
        landfill_emission_county[emission_year_columns]
        .apply(pd.to_numeric, errors="coerce")
        * 1000
    )

    df_list = [
        in_use_stock_county,
        in_use_emission_county,
        landfill_accu_county,
        landfill_emission_county,
        pc_in_use_stock_county,
        pc_in_use_emission_county,
    ]

    names = [
        "In-use stock",
        "In-use emission",
        "Landfill accumulation",
        "Landfill emission",
        "Per capita in-use stock",
        "Per capita in-use emission",
    ]

    units = [
        "tonnes",
        "tonnes/year",
        "tonnes",
        "kg/year",
        "g/cap",
        "mg/cap/year",
    ]

    plot_all_county_maps(
        counties=counties,
        df_list=df_list,
        names=names,
        years=YEARS,
        units_per_df=units,
        save_dir=COUNTY_MAP_DIR,
        dpi=600,
        short_bar=0.5,
        bar_fraction=0.04,
        cmap_name="YlOrRd",
        k=7,
    )

    print("County maps generated.")


if __name__ == "__main__":
    main()