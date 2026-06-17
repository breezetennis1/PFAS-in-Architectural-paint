"""
10_transportation_allocation.py

Travel-time-based census tract to landfill assignment.

This script assigns census-tract-level architectural paint PFAS accumulation
and discarded paint mass to C&D/MSW landfills using road-network travel time.

Inputs:
- results/census_tract/annual_landfill_pfas_accumulation/
- results/census_tract/annual_discarded_paint_mass/
- data/processed/landfill/cd_landfills_filtered.csv
- data/input/transportation/tiger_tracts_2020.geojson
- data/input/transportation/cbg_geoid_mapping.csv
- data/input/transportation/tab20_tract20_tract10_natl.txt
- data/input/transportation/road_nx/road_network.gpickle
- data/input/transportation/road_nx/node_coords.csv
- data/input/transportation/WTS_FINAL.csv

Outputs:
- results/landfill/transportation_assignment/landfills_pfas_assignment_v2.csv
- results/landfill/transportation_assignment/landfills_paint_assignment_v2.csv
"""

import glob
import os
import pickle
import sys
import warnings
from pathlib import Path

import geopandas as gpd
import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

warnings.filterwarnings("ignore")


# =============================================================================
# Paths and configuration
# =============================================================================

CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent

DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"

CENSUS_TRACT_RESULTS_DIR = RESULTS_DIR / "census_tract"
PFAS_CT_DIR = CENSUS_TRACT_RESULTS_DIR / "annual_landfill_pfas_accumulation"
PAINT_CT_DIR = CENSUS_TRACT_RESULTS_DIR / "annual_discarded_paint_mass"

PROCESSED_LANDFILL_DIR = DATA_DIR / "processed" / "landfill"
CD_LANDFILL_FILE = PROCESSED_LANDFILL_DIR / "cd_landfills_filtered.csv"

TRANSPORT_INPUT_DIR = DATA_DIR / "input" / "transportation"
TIGER = TRANSPORT_INPUT_DIR / "tiger_tracts_2020.geojson"
CBG_MAP = TRANSPORT_INPUT_DIR / "cbg_geoid_mapping.csv"
CENSUS_REL = TRANSPORT_INPUT_DIR / "tab20_tract20_tract10_natl.txt"
NETWORK_FOLDER = TRANSPORT_INPUT_DIR / "road_nx"
TRANSFER_FILE = TRANSPORT_INPUT_DIR / "WTS_FINAL.csv"

LANDFILL_RESULTS_DIR = RESULTS_DIR / "landfill"
OUT_DIR = LANDFILL_RESULTS_DIR / "transportation_assignment"

K_CANDIDATES = 2
YEARS = list(range(2000, 2061))
YEAR_COLS = [str(y) for y in YEARS]


# =============================================================================
# Utility functions
# =============================================================================

def read_gpickle_compatible(graph_path):
    """
    Read NetworkX gpickle graph with compatibility for different NetworkX versions.
    """
    if hasattr(nx, "read_gpickle"):
        return nx.read_gpickle(graph_path)

    with open(graph_path, "rb") as f:
        return pickle.load(f)


def load_road_network(network_folder):
    """
    Load preprocessed road network and node coordinate table.
    """
    graph_path = network_folder / "road_network.gpickle"
    nodes_path = network_folder / "node_coords.csv"

    if not graph_path.exists():
        raise FileNotFoundError(f"Missing road network graph: {graph_path}")

    if not nodes_path.exists():
        raise FileNotFoundError(f"Missing node coordinate table: {nodes_path}")

    G = read_gpickle_compatible(graph_path)

    node_coords = pd.read_csv(nodes_path)

    required_cols = {"node_id", "x", "y"}
    missing = required_cols - set(node_coords.columns)

    if missing:
        raise ValueError(
            f"node_coords.csv is missing columns: {missing}. "
            "Required columns are node_id, x, and y."
        )

    node_tree = cKDTree(node_coords[["x", "y"]].values)

    return G, node_coords, node_tree


def snap_to_network(x, y, node_tree, node_coords):
    """
    Snap a longitude/latitude point to the nearest road network node.
    """
    _, idx = node_tree.query([x, y], k=1)
    return node_coords.iloc[idx]["node_id"]


def compute_travel_time(G, origin_node, dest_node):
    """
    Compute shortest travel time between two road-network nodes.

    Returns np.inf if no path exists.
    """
    try:
        return nx.dijkstra_path_length(
            G,
            origin_node,
            dest_node,
            weight="travel_time",
        )
    except (nx.NetworkXNoPath, nx.NodeNotFound):
        return np.inf


# =============================================================================
# Facility loading
# =============================================================================

def load_facilities():
    """
    Load landfill and transfer station datasets.

    Landfills are read from:
    data/processed/landfill/cd_landfills_filtered.csv

    Because cd_landfills_filtered.csv does not contain opening/closure years,
    all landfills are assumed active throughout 2000–2060.
    """
    print("Loading landfill facilities...")

    if not CD_LANDFILL_FILE.exists():
        raise FileNotFoundError(
            f"Missing processed landfill file:\n{CD_LANDFILL_FILE}\n\n"
            "Please run 09_prepare_landfill_inputs.py first."
        )

    lf = pd.read_csv(CD_LANDFILL_FILE)

    if "DDRT_ID" not in lf.columns:
        raise ValueError("cd_landfills_filtered.csv must contain DDRT_ID column.")

    if "Longitude" not in lf.columns or "Latitude" not in lf.columns:
        raise ValueError(
            "cd_landfills_filtered.csv must contain Longitude and Latitude columns."
        )

    lf["facility_id"] = lf["DDRT_ID"].astype(str).str.strip("{}")
    lf["facility_x"] = pd.to_numeric(lf["Longitude"], errors="coerce")
    lf["facility_y"] = pd.to_numeric(lf["Latitude"], errors="coerce")

    # No opening/closure year available.
    # Assume all facilities are active throughout 2000–2060.
    lf["year_opened"] = 0.0
    lf["year_closed"] = 9999.0
    lf["is_transfer"] = False

    print(f"  Main landfills loaded: {len(lf)}")

    # Landfill name map
    if "Company" in lf.columns:
        name_col = "Company"
    elif "Landfill Name" in lf.columns:
        name_col = "Landfill Name"
    else:
        name_col = "DDRT_ID"

    lf_name_map = lf.set_index("facility_id")[name_col].to_dict()

    facilities_list = [
        lf[
            [
                "facility_id",
                "facility_x",
                "facility_y",
                "year_opened",
                "year_closed",
                "is_transfer",
            ]
        ]
    ]

    # Optional transfer stations
    if TRANSFER_FILE.exists():
        print("Loading transfer stations...")

        ts = pd.read_csv(TRANSFER_FILE)

        if "DDRT_ID" not in ts.columns:
            raise ValueError("WTS_FINAL.csv must contain DDRT_ID column.")

        if "Longitude" not in ts.columns or "Latitude" not in ts.columns:
            raise ValueError("WTS_FINAL.csv must contain Longitude and Latitude columns.")

        ts["facility_id"] = ts["DDRT_ID"].astype(str).str.strip("{}")
        ts["facility_x"] = pd.to_numeric(ts["Longitude"], errors="coerce")
        ts["facility_y"] = pd.to_numeric(ts["Latitude"], errors="coerce")
        ts["year_opened"] = 0.0
        ts["year_closed"] = 9999.0
        ts["is_transfer"] = True

        facilities_list.append(
            ts[
                [
                    "facility_id",
                    "facility_x",
                    "facility_y",
                    "year_opened",
                    "year_closed",
                    "is_transfer",
                ]
            ]
        )

        print(f"  Transfer stations loaded: {len(ts)}")

    else:
        print(f"  Transfer station file not found, skipped: {TRANSFER_FILE}")

    facilities = pd.concat(facilities_list, ignore_index=True)

    facilities = facilities.dropna(
        subset=["facility_x", "facility_y"]
    ).reset_index(drop=True)

    n_main = (~facilities["is_transfer"]).sum()
    n_ts = facilities["is_transfer"].sum()

    print(f"  Total facilities used: {len(facilities)}")
    print(f"  Main landfills: {n_main}")
    print(f"  Transfer stations: {n_ts}")

    return facilities, lf_name_map


# =============================================================================
# Census tract remapping
# =============================================================================

def build_crosswalks():
    """
    Build crosswalks for remapping pre-2020 census tract GEOIDs to 2020 TIGER GEOIDs.
    """
    print("Building census tract crosswalks...")

    if not TIGER.exists():
        raise FileNotFoundError(f"Missing TIGER 2020 tract file: {TIGER}")

    tiger = gpd.read_file(TIGER)[["GEOID", "geometry"]].copy()
    tiger["GEOID"] = tiger["GEOID"].astype(str)
    tiger_geos = set(tiger["GEOID"])

    split_weights = {}
    split_weights_census = {}

    # CBG mapping is optional for this reproducible package.
    # It is only needed if pre-2020 tract IDs do not match 2020 TIGER.
    if CBG_MAP.exists():
        cbg = pd.read_csv(CBG_MAP, dtype=str)

        required_cols = {"GEOID_2019", "GEOID_2020"}
        missing = required_cols - set(cbg.columns)

        if missing:
            raise ValueError(
                f"cbg_geoid_mapping.csv is missing columns: {missing}"
            )

        cbg["CT_2019"] = cbg["GEOID_2019"].str[:-1]
        cbg["CT_2020"] = cbg["GEOID_2020"].str[:-1]

        ct_xwalk = cbg[["CT_2019", "CT_2020"]].drop_duplicates()

        pop_2020_file = PFAS_CT_DIR / "landfill_accu_PFAS_2020.csv"

        if not pop_2020_file.exists():
            raise FileNotFoundError(f"Missing 2020 PFAS tract file: {pop_2020_file}")

        pop_df = pd.read_csv(pop_2020_file, dtype={"GEO_ID": str})
        pop_df["GEOID"] = pop_df["GEO_ID"].str[9:]

        if "pop_2020" in pop_df.columns:
            pop_col = "pop_2020"
        elif "2020" in pop_df.columns:
            pop_col = "2020"
        else:
            raise ValueError(
                "Cannot find pop_2020 or 2020 column in landfill_accu_PFAS_2020.csv."
            )

        pop_2020 = pop_df.set_index("GEOID")[pop_col].to_dict()

        for ct19, grp in ct_xwalk.groupby("CT_2019"):
            targets = grp["CT_2020"].values
            pops = np.array([pop_2020.get(t, 0) for t in targets], dtype=float)

            total = pops.sum()

            if total > 0:
                weights = pops / total
            else:
                weights = np.ones(len(targets)) / len(targets)

            split_weights[ct19] = list(zip(targets, weights))

        print(f"  CBG crosswalk loaded: {len(split_weights)} tracts")

    else:
        print(f"  CBG crosswalk not found, skipped: {CBG_MAP}")

    # Census relationship file is optional fallback.
    if CENSUS_REL.exists():
        rel = pd.read_csv(CENSUS_REL, sep="|", dtype=str)

        required_cols = {
            "GEOID_TRACT_20",
            "GEOID_TRACT_10",
            "AREALAND_PART",
        }

        missing = required_cols - set(rel.columns)

        if missing:
            raise ValueError(
                f"tab20_tract20_tract10_natl.txt is missing columns: {missing}"
            )

        rel["AREALAND_PART"] = pd.to_numeric(
            rel["AREALAND_PART"],
            errors="coerce",
        )

        rel = rel[rel["AREALAND_PART"] > 0]

        rel_pairs = rel[
            ["GEOID_TRACT_20", "GEOID_TRACT_10", "AREALAND_PART"]
        ].copy()

        rel_pairs = rel_pairs[rel_pairs["GEOID_TRACT_20"].isin(tiger_geos)]

        # Use area weights as fallback
        for ct10, grp in rel_pairs.groupby("GEOID_TRACT_10"):
            if ct10 in split_weights or ct10 in tiger_geos:
                continue

            targets = grp["GEOID_TRACT_20"].values
            areas = grp["AREALAND_PART"].values.astype(float)
            total_area = areas.sum()

            if total_area > 0:
                weights = areas / total_area
            else:
                weights = np.ones(len(targets)) / len(targets)

            split_weights_census[ct10] = list(zip(targets, weights))

        print(f"  Census fallback crosswalk loaded: {len(split_weights_census)} tracts")

    else:
        print(f"  Census relationship file not found, skipped: {CENSUS_REL}")

    return tiger, tiger_geos, split_weights, split_weights_census


def remap_to_2020(
    df_year,
    val_col,
    tiger_geos,
    split_weights,
    split_weights_census,
):
    """
    Remap pre-2020 tract-level values to 2020 TIGER GEOIDs.
    """
    df = df_year.copy()
    df["GEOID"] = df["GEO_ID"].str[9:]

    direct = df[df["GEOID"].isin(tiger_geos)].copy()
    needs_remap = df[~df["GEOID"].isin(tiger_geos)].copy()

    rows = []
    lost_mass = 0.0

    for _, row in needs_remap.iterrows():
        old_ct = row["GEOID"]
        mass = row[val_col]

        if old_ct in split_weights:
            for new_ct, weight in split_weights[old_ct]:
                if new_ct in tiger_geos:
                    rows.append(
                        {
                            "GEOID": new_ct,
                            val_col: mass * weight,
                        }
                    )
                else:
                    lost_mass += mass * weight

        elif old_ct in split_weights_census:
            for new_ct, weight in split_weights_census[old_ct]:
                rows.append(
                    {
                        "GEOID": new_ct,
                        val_col: mass * weight,
                    }
                )

        else:
            lost_mass += mass

    result = direct[["GEOID", val_col]].copy()

    if rows:
        result = pd.concat([result, pd.DataFrame(rows)], ignore_index=True)

    result = result.groupby("GEOID", as_index=False)[val_col].sum()

    return result, lost_mass


def build_wide_df(
    folder,
    prefix,
    tiger_geos,
    split_weights,
    split_weights_census,
):
    """
    Load yearly census-tract CSV files and return a wide table:
    GEOID | 2000 | 2001 | ... | 2060
    """
    files = sorted(glob.glob(str(folder / f"{prefix}_*.csv")))

    if not files:
        raise FileNotFoundError(
            f"No yearly files found in:\n{folder}\nwith prefix: {prefix}"
        )

    print(f"\nProcessing {len(files)} files from {folder.name}...")

    wide = None
    total_lost = 0.0
    total_source = 0.0

    for f in files:
        fname = os.path.basename(f)
        year = fname.replace(f"{prefix}_", "").replace(".csv", "")
        yr = int(year)

        if yr not in YEARS:
            continue

        df = pd.read_csv(f, dtype={"GEO_ID": str})

        if "GEO_ID" not in df.columns:
            raise ValueError(f"{f} must contain GEO_ID column.")

        val_col = year

        if val_col not in df.columns:
            raise ValueError(f"{f} must contain year column {val_col}.")

        df[val_col] = pd.to_numeric(df[val_col], errors="coerce").fillna(0)

        source_mass = df[val_col].sum()
        total_source += source_mass

        if yr >= 2020:
            df["GEOID"] = df["GEO_ID"].str[9:]

            remapped = df[df["GEOID"].isin(tiger_geos)][
                ["GEOID", val_col]
            ].copy()

            remapped = remapped.groupby("GEOID", as_index=False)[val_col].sum()

            lost = source_mass - remapped[val_col].sum()

        else:
            remapped, lost = remap_to_2020(
                df_year=df,
                val_col=val_col,
                tiger_geos=tiger_geos,
                split_weights=split_weights,
                split_weights_census=split_weights_census,
            )

        total_lost += lost
        remapped = remapped.rename(columns={val_col: year})

        if wide is None:
            wide = remapped
        else:
            wide = wide.merge(remapped, on="GEOID", how="outer")

    wide = wide.fillna(0)

    loss_rate = total_lost / total_source * 100 if total_source > 0 else 0

    print(f"  Wide table shape: {wide.shape}")
    print(f"  Remapping loss rate: {loss_rate:.4f}%")

    return wide


# =============================================================================
# Assignment
# =============================================================================

def assign_with_road_network(
    wide_df,
    facilities,
    tiger,
    G,
    node_coords,
    node_tree,
    label="",
):
    """
    Assign tract-level values to main landfills using road-network travel time.

    Stage 1:
    Census tract centroid -> nearest active facility by travel time.

    Stage 2:
    If selected facility is a transfer station, redirect to nearest main landfill.

    Output format:
    DDRT_ID | facility_x | facility_y | 2000 | ... | 2060
    """
    year_cols = [
        c for c in wide_df.columns
        if c.isdigit() and int(c) in YEARS
    ]

    year_cols = sorted(year_cols, key=int)

    if not year_cols:
        raise ValueError("No valid year columns found in wide_df.")

    print("\n" + "=" * 70)
    print(f"{label} assignment")
    print(f"Years: {year_cols[0]}–{year_cols[-1]} ({len(year_cols)} years)")
    print("=" * 70)

    gdf = wide_df.merge(tiger[["GEOID", "geometry"]], on="GEOID", how="inner")
    gdf = gpd.GeoDataFrame(gdf, geometry="geometry", crs="EPSG:4269")

    # Use geographic centroid coordinates as in collaborator workflow.
    gdf["ct_x"] = gdf.geometry.centroid.x
    gdf["ct_y"] = gdf.geometry.centroid.y
    gdf = gdf.dropna(subset=["ct_x", "ct_y"]).reset_index(drop=True)

    print("Snapping census tract centroids to road network...")
    gdf["network_node"] = gdf.apply(
        lambda row: snap_to_network(
            row["ct_x"],
            row["ct_y"],
            node_tree,
            node_coords,
        ),
        axis=1,
    )

    print("Snapping facilities to road network...")
    facilities = facilities.copy()
    facilities["network_node"] = facilities.apply(
        lambda row: snap_to_network(
            row["facility_x"],
            row["facility_y"],
            node_tree,
            node_coords,
        ),
        axis=1,
    )

    main_lf = facilities[~facilities["is_transfer"]].copy().reset_index(drop=True)

    result = main_lf[["facility_id", "facility_x", "facility_y"]].copy()
    result = result.rename(columns={"facility_id": "DDRT_ID"})

    for y in year_cols:
        result[y] = 0.0

    total_source = 0.0
    total_assigned = 0.0

    for y in year_cols:
        yr = int(y)

        active_mask = (
            (facilities["year_opened"] <= yr)
            & (facilities["year_closed"] >= yr)
        )

        active_fac = facilities[active_mask].reset_index(drop=True)
        active_main = active_fac[~active_fac["is_transfer"]].reset_index(drop=True)

        if len(active_fac) == 0:
            print(f"Year {yr}: no active facilities; skipped")
            continue

        active_coords = active_fac[["facility_x", "facility_y"]].values
        tree = cKDTree(active_coords)

        ct_coords = gdf[["ct_x", "ct_y"]].values
        k = min(K_CANDIDATES, len(active_fac))

        _, candidate_indices = tree.query(ct_coords, k=k)

        if k == 1:
            candidate_indices = candidate_indices.reshape(-1, 1)

        landfill_sums = {}

        for ci in range(len(gdf)):
            mass = gdf.iloc[ci][y]

            if mass == 0:
                continue

            origin_node = gdf.iloc[ci]["network_node"]

            best_fid = None
            best_time = np.inf

            for j in range(k):
                fac_row = active_fac.iloc[candidate_indices[ci, j]]
                dest_node = fac_row["network_node"]

                travel_time = compute_travel_time(
                    G,
                    origin_node,
                    dest_node,
                )

                if travel_time < best_time:
                    best_time = travel_time
                    best_fid = fac_row["facility_id"]

            if best_fid is None:
                continue

            fac_is_ts = active_fac.loc[
                active_fac["facility_id"] == best_fid,
                "is_transfer",
            ].values[0]

            if fac_is_ts:
                ts_node = active_fac.loc[
                    active_fac["facility_id"] == best_fid,
                    "network_node",
                ].values[0]

                if len(active_main) == 0:
                    continue

                main_coords = active_main[["facility_x", "facility_y"]].values
                ts_coord = active_fac.loc[
                    active_fac["facility_id"] == best_fid,
                    ["facility_x", "facility_y"],
                ].values

                tree_main = cKDTree(main_coords)
                k_main = min(K_CANDIDATES, len(active_main))

                _, main_cand_idx = tree_main.query(ts_coord[0], k=k_main)

                if k_main == 1:
                    main_cand_idx = [main_cand_idx]

                best_main_fid = None
                best_main_time = np.inf

                for mi in main_cand_idx:
                    main_row = active_main.iloc[mi]

                    travel_time = compute_travel_time(
                        G,
                        ts_node,
                        main_row["network_node"],
                    )

                    if travel_time < best_main_time:
                        best_main_time = travel_time
                        best_main_fid = main_row["facility_id"]

                if best_main_fid is None:
                    continue

                best_fid = best_main_fid

            landfill_sums[best_fid] = landfill_sums.get(best_fid, 0.0) + mass

        src = gdf[y].sum()
        assigned = sum(landfill_sums.values())

        total_source += src
        total_assigned += assigned

        for fid, val in landfill_sums.items():
            mask = result["DDRT_ID"] == fid

            if mask.any():
                result.loc[mask, y] = val

        if yr % 10 == 0:
            loss_pct = (src - assigned) / src * 100 if src > 0 else 0
            print(
                f"Year {yr}: {len(active_fac)} active facilities; "
                f"source={src:.2f}; assigned={assigned:.2f}; "
                f"loss={loss_pct:.4f}%"
            )

    diff = total_source - total_assigned
    pct = diff / total_source * 100 if total_source > 0 else 0

    print("\nAssignment summary:")
    print(f"  Total source: {total_source:.2f}")
    print(f"  Total assigned: {total_assigned:.2f}")
    print(f"  Unassigned: {diff:.2f} ({pct:.4f}%)")

    return result


# =============================================================================
# Main
# =============================================================================

def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading road network...")
    G, node_coords, node_tree = load_road_network(NETWORK_FOLDER)
    print(f"  Nodes: {len(node_coords)}")
    print(f"  Edges: {G.number_of_edges()}")

    facilities, _ = load_facilities()

    tiger, tiger_geos, split_weights, split_weights_census = build_crosswalks()

    print("\nBuilding PFAS accumulation wide table...")
    pfas_wide = build_wide_df(
        folder=PFAS_CT_DIR,
        prefix="landfill_accu_PFAS",
        tiger_geos=tiger_geos,
        split_weights=split_weights,
        split_weights_census=split_weights_census,
    )

    print("\nBuilding discarded paint mass wide table...")
    paint_wide = build_wide_df(
        folder=PAINT_CT_DIR,
        prefix="landfill_accu_PaintMass",
        tiger_geos=tiger_geos,
        split_weights=split_weights,
        split_weights_census=split_weights_census,
    )

    pfas_result = assign_with_road_network(
        wide_df=pfas_wide,
        facilities=facilities,
        tiger=tiger,
        G=G,
        node_coords=node_coords,
        node_tree=node_tree,
        label="PFAS accumulation",
    )

    paint_result = assign_with_road_network(
        wide_df=paint_wide,
        facilities=facilities,
        tiger=tiger,
        G=G,
        node_coords=node_coords,
        node_tree=node_tree,
        label="Discarded paint mass",
    )

    col_order = ["DDRT_ID", "facility_x", "facility_y"] + YEAR_COLS

    pfas_result = pfas_result[[c for c in col_order if c in pfas_result.columns]]
    paint_result = paint_result[[c for c in col_order if c in paint_result.columns]]

    pfas_out = OUT_DIR / "landfills_pfas_assignment_v2.csv"
    paint_out = OUT_DIR / "landfills_paint_assignment_v2.csv"

    pfas_result.to_csv(pfas_out, index=False)
    paint_result.to_csv(paint_out, index=False)

    print(f"\nSaved: {pfas_out}")
    print(f"Saved: {paint_out}")
    print("\nTransportation allocation finished.")


if __name__ == "__main__":
    main()