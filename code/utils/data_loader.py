import pandas as pd
from pathlib import Path


def load_hist_2000_2019(path: Path, filename: str, drop_codes: list[int]) -> pd.DataFrame:
    df = pd.read_csv(path / filename)
    df.columns = df.columns.astype(str)
    df = df.drop(columns=["2020"], errors="ignore")
    df = df[~df["GeoID"].isin(drop_codes)].reset_index(drop=True)
    return df


def load_and_merge_full(hist_df: pd.DataFrame, path: Path, filename: str) -> pd.DataFrame:
    df = pd.read_csv(path / filename)
    df.columns = df.columns.astype(str)
    return pd.merge(hist_df, df, on="GeoID", how="inner")


def build_national(df_sf: pd.DataFrame, df_mf: pd.DataFrame, df_mh: pd.DataFrame) -> pd.DataFrame:
    df_nat = df_sf.copy()
    df_nat.iloc[:, 1:] = df_sf.iloc[:, 1:] + df_mf.iloc[:, 1:] + df_mh.iloc[:, 1:]
    return df_nat


def year_columns(df: pd.DataFrame, start_year=2000, end_year=2060) -> list[str]:
    return [str(y) for y in range(start_year, end_year + 1) if str(y) in df.columns]