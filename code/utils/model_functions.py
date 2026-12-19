import numpy as np
import pandas as pd
from scipy.linalg import toeplitz

from config import LANDFILL_SA


def calibrate_fast_from_3h(f_fast=0.40, coverage=0.99):
    t3h_years = 3.0/(24*365.0)
    tau_fast_star = t3h_years/(-np.log(1.0-coverage))  # years
    return f_fast, tau_fast_star


def tau_from_half_life(t_half_years):
    return t_half_years/np.log(2.0)


def yearly_bins(f_fast, tau_fast_star, tau_slow, H=20):
    k = np.arange(H, dtype=float)
    comp = lambda tau: np.exp(-k/tau) - np.exp(-(k+1)/tau)
    return f_fast*comp(tau_fast_star) + (1.0-f_fast)*comp(tau_slow)


def repaint_residual_matrix_vola(f_fast, tau_fast, tau_slow, start=1999, end=2060, repaint_every=5, first_col=2000):
    """
    Two-phase residual fraction:
        S(t)=f_fast*exp(-t/tau_fast)+(1-f_fast)*exp(-t/tau_slow)
    Returns a DataFram with rows = repaint cohorts, cols = calendar years.
    :param f_fast:
    :param tau_fast:
    :param tau_slow:
    :param start:
    :param end:
    :param repaint_every:
    :param first_col:
    :return:
    """
    rows = np.arange(start, end+1, repaint_every, dtype=int)  # 2000,2005,......, 2060
    cols = np.arange(first_col, end+1, dtype=int)  # 2020......2060

    age = cols[None,:]-rows[:, None]  # age matrix (years)
    M = np.full((rows.size, cols.size), np.nan, float)  # NaN where not yet painted

    mask = age>0
    a = age[mask].astype(float)
    # residual fraction at age a (two phase)
    S = f_fast*np.exp(-a/tau_fast)+(1.0-f_fast)*np.exp(-a/tau_slow)
    M[mask]=S

    df = pd.DataFrame(M, index=rows, columns=cols)
    df.index.name = "repaint_year"
    df.columns.name = "calendar_year"
    return df


def repaint_residual_matrix_nonvola(omega=0.005,
                                    start=1999,
                                    end=2060,
                                    repaint_every=5,
                                    first_col=2000):
    """
    Non-volatile PFAS residual fraction (discrete, yearly):
        S(t) = (1-omega)**t
    Returns a Dataframe with rows = repaint cohorts, cols = calendar years.
    Only future years are filled (age>0); pre-application and same-year cells are NaN
    :param omega:
    :param start:
    :param end:
    :param repaint_every:
    :param first_col:
    :return:
    """
    rows = np.arange(start, end + 1, repaint_every, dtype=int)  # 2000,2005,......, 2060
    cols = np.arange(first_col, end + 1, dtype=int)  # 2020......2060

    age = cols[None, :] - rows[:, None]  # age matrix (years)
    M = np.full((rows.size, cols.size), np.nan, float)  # NaN where not yet painted

    mask = age > 0
    a = age[mask].astype(float)
    S = (1.0 - omega)**a
    M[mask] = S

    df = pd.DataFrame(M, index=rows, columns=cols)
    df.index.name = "repaint_year"
    df.columns.name = "calendar_year"
    return df


def demo_residual_matrix_PaintMass(r=0.6,  # solids content by mass: paint mass in demolition waste is dry mass
                                   start=1999,
                                   end=2060,
                                   repaint_every=5,
                                   first_col=2000):
    """
    Dry-mass fraction of the applied (liquid) paint in demolition waste, by repaint cohort and calendar year.
    r is the solids content of paint by mass (0.6): water evaporates after application, so the paint mass sent
    to landfills with demolished walls (demo_paintMass_*) is dry mass. PFAS flows (F7) are unaffected; they use
    the applied paint mass with PFAS concentrations measured in liquid paint.
    Returns a DataFrame with rows = repaint cohorts, cols = calendar years; only years after application are
    filled (earlier cells are NaN).
    :param r: solids content of paint by mass
    :param start: first repaint year
    :param end: last year
    :param repaint_every: repaint interval (years)
    :param first_col: first calendar year
    :return: DataFrame
    """
    rows = np.arange(start, end + 1, repaint_every, dtype=int)  # 2000,2005,......, 2060
    cols = np.arange(first_col, end + 1, dtype=int)  # 2020......2060

    age = cols[None, :] - rows[:, None]  # age matrix (years)
    M = np.full((rows.size, cols.size), np.nan, float)  # NaN where not yet painted

    mask = age > 0
    a = age[mask].astype(float)
    S = 1.0*r
    M[mask] = S

    df = pd.DataFrame(M, index=rows, columns=cols)
    df.index.name = "repaint_year"
    df.columns.name = "calendar_year"
    return df


def compute_pfas_predict(
    scenario="mean",
    *,
    params=None,
    params_scenarios=None,
    National_pop=None,
    National_StockSum=None,
    National_DemSum=None,
    repaint_every_indoor=5,
    repaint_every_outdoor=8,
    waterborne_ratio=0.85,
    residential_ratio=0.7,
    ratio_indoor=0.67,
    ratio_outdoor=0.33,
    height=2.85,
    paint_UsingDensity=37.1612,
    SA=LANDFILL_SA,
    LG=2*(76/47),
    start_year=2000,
    end_year=2060
):
    if params is None:
        assert scenario in {"low", "mean", "high"}
        p = lambda k: params_scenarios.loc[k, scenario]
    else:
        p = lambda k: params[k]

    years = np.arange(start_year, end_year + 1, dtype=int)
    H = years.size

    # --- Sales & basic frames (2020..2060) ---
    sales_predict = pd.DataFrame({
        "year": years,
        "sales": National_pop['national_pop'].reindex(years).to_numpy() * p('Per capital sales') / 1000000  # million gal
    })
    PFAS_predict = sales_predict.copy()
    PFAS_predict['stock_ResBuilding'] = National_StockSum['stock_million_m2'].reindex(years).to_numpy()
    PFAS_predict['demo_ResBuilding'] = National_DemSum['dem_million_m2'].reindex(years).to_numpy()
    # Per-capita stock for backcasting 2019
    per_cap_stock = (National_StockSum['stock_million_m2'].reindex(years) * 1000000
                     / National_pop['national_pop'].reindex(years))
    df_tmp = pd.DataFrame({"year": years, "per_cap_stock": per_cap_stock.to_numpy()})
    # per_cap_stock_2019, _, _ = backcast_2019(df_tmp[['year', 'per_cap_stock']],
    #                                          col='per_cap_stock', t0=start_year, fit_end=min(2030, end_year))
    # NationalStock_2019 = per_cap_stock_2019 * pop_2019 / 1000000  # million m2

    # --- Paint mass & immediate application flows (F3) ---
    PFAS_predict['paint_mass'] = PFAS_predict['sales'] * p('Paint density')  # million kg
    PFAS_predict['F3_vola_indoor'] = (PFAS_predict['paint_mass'] * waterborne_ratio * residential_ratio *
                                      ratio_indoor * p('Con_vola_indoor') / 1000)
    PFAS_predict['F3_nonVola_indoor'] = (PFAS_predict['paint_mass'] * waterborne_ratio * residential_ratio *
                                         ratio_indoor * p('Con_nonVola_indoor') / 1000)
    PFAS_predict['F3_vola_outdoor'] = (PFAS_predict['paint_mass'] * waterborne_ratio * residential_ratio *
                                       ratio_outdoor * p('Con_vola_outdoor') / 1000)
    PFAS_predict['F3_nonVola_outdoor'] = (PFAS_predict['paint_mass'] * waterborne_ratio * residential_ratio *
                                          ratio_outdoor * p('Con_nonVola_outdoor') / 1000)  # (tonnes)
    # --- Volatile emissions over lifetime (F6 indoor, F5 outdoor) via two-phase kernel ---
    f_fast, tau_fast = calibrate_fast_from_3h()
    tau_slow_indoor = tau_from_half_life(p('HL_vola_indoor'))
    tau_slow_outdoor = tau_from_half_life(p('HL_vola_outdoor'))

    r_in = yearly_bins(f_fast, tau_fast, tau_slow_indoor, H).ravel()
    r_out = yearly_bins(f_fast, tau_fast, tau_slow_outdoor, H).ravel()
    first_row_in = np.r_[r_in, np.zeros(H - r_in.size)]
    first_col_in = np.r_[r_in[0], np.zeros(H - 1)]
    R_in = toeplitz(first_col_in, first_row_in)

    first_row_out = np.r_[r_out, np.zeros(H - r_out.size)]
    first_col_out = np.r_[r_out[0], np.zeros(H - 1)]
    R_out = toeplitz(first_col_out, first_row_out)

    pf_idx = PFAS_predict.set_index('year')

    inflow_in = pf_idx.loc[years, 'F3_vola_indoor'].astype(float).to_numpy()
    inflow_out = pf_idx.loc[years, 'F3_vola_outdoor'].astype(float).to_numpy()

    U_in = inflow_in[:, None] * R_in
    U_out = inflow_out[:, None] * R_out

    emit_tri_vola_indoor = pd.DataFrame(U_in, index=years, columns=years)
    emit_tri_vola_outdoor = pd.DataFrame(U_out, index=years, columns=years)

    PFAS_predict = PFAS_predict.merge(emit_tri_vola_indoor.sum(axis=0).rename('F6_vola_indoor'),
                                      left_on='year', right_index=True, how='left')
    PFAS_predict = PFAS_predict.merge(emit_tri_vola_outdoor.sum(axis=0).rename('F5_vola_outdoor'),
                                      left_on='year', right_index=True, how='left')

    # --- Nonvolatile losses during use (F6_nonVola_indoor, F5_nonVola_outdoor) ---
    r_nonVola_indoor = p('Loss rate_nonVola_indoor') * (1 - p('Loss rate_nonVola_indoor')) ** np.arange(H)
    R_nonVola_indoor = toeplitz(np.r_[r_nonVola_indoor[0], np.zeros(H - 1)], r_nonVola_indoor)

    r_nonVola_outdoor = p('Loss rate_nonVola_outdoor') * (1 - p('Loss rate_nonVola_outdoor')) ** np.arange(H)
    R_nonVola_outdoor = toeplitz(np.r_[r_nonVola_outdoor[0], np.zeros(H - 1)], r_nonVola_outdoor)

    inflow_nv_in = pf_idx.loc[years, 'F3_nonVola_indoor'].astype(float).to_numpy()
    inflow_nv_out = pf_idx.loc[years, 'F3_nonVola_outdoor'].astype(float).to_numpy()

    U_nv_in = inflow_nv_in[:, None] * R_nonVola_indoor
    U_nv_out = inflow_nv_out[:, None] * R_nonVola_outdoor

    emit_tri_nonVola_indoor = pd.DataFrame(U_nv_in, index=years, columns=years)
    emit_tri_nonVola_outdoor = pd.DataFrame(U_nv_out, index=years, columns=years)

    PFAS_predict = PFAS_predict.merge(emit_tri_nonVola_indoor.sum(axis=0).rename('F6_nonVola_indoor'),
                                      left_on='year', right_index=True, how='left')
    PFAS_predict = PFAS_predict.merge(emit_tri_nonVola_outdoor.sum(axis=0).rename('F5_nonVola_outdoor'),
                                      left_on='year', right_index=True, how='left')

    # --- Demolition paint areas & repaint masses (per year) ---
    PFAS_predict['demo_ExteriorWall'] = PFAS_predict['demo_ResBuilding'] * p('Exterior wall density')  # million m2
    PFAS_predict['demo_InteriorWall'] = (2 * p('Partition line density') * height * PFAS_predict['demo_ResBuilding']
                                         + PFAS_predict['demo_ExteriorWall'])  # million m2

    PFAS_predict['demo_InteriorWall_RepaintMass'] = (PFAS_predict['demo_InteriorWall'] * 2 *
                                                     p('Paint density') / paint_UsingDensity)  # million kg
    PFAS_predict['demo_ExteriorWall_RepaintMass'] = (PFAS_predict['demo_ExteriorWall'] * 2 *
                                                     p('Paint density') / paint_UsingDensity)

    # --- Repaint residual matrices (vola/nonvola) for demolition flows (F7) ---
    resid_ratio_mat_vola_indoor = repaint_residual_matrix_vola(f_fast=f_fast,
                                                               tau_fast=tau_fast,
                                                               tau_slow=tau_slow_indoor,
                                                               start=1999,
                                                               end=end_year,
                                                               repaint_every=repaint_every_indoor,
                                                               first_col=start_year)
    resid_ratio_mat_vola_outdoor = repaint_residual_matrix_vola(f_fast=f_fast,
                                                                tau_fast=tau_fast,
                                                                tau_slow=tau_slow_outdoor,
                                                                start=1999,
                                                                end=end_year,
                                                                repaint_every=repaint_every_outdoor,
                                                                first_col=start_year)
    resid_ratio_mat_nonVola_indoor = repaint_residual_matrix_nonvola(omega=p('Loss rate_nonVola_indoor'),
                                                                     start=1999,
                                                                     end=end_year,
                                                                     repaint_every=repaint_every_indoor,
                                                                     first_col=start_year)
    resid_ratio_mat_nonVola_outdoor = repaint_residual_matrix_nonvola(omega=p('Loss rate_nonVola_outdoor'),
                                                                      start=1999,
                                                                      end=end_year,
                                                                      repaint_every=repaint_every_outdoor,
                                                                      first_col=start_year)

    demo_residual_total_vola_indoor = (resid_ratio_mat_vola_indoor.sum(axis=0, skipna=True).
                                       reindex(years,fill_value=0.0))
    demo_residual_total_vola_outdoor = (resid_ratio_mat_vola_outdoor.sum(axis=0, skipna=True).
                                        reindex(years,fill_value=0.0))
    demo_residual_total_nonvola_indoor = (resid_ratio_mat_nonVola_indoor.sum(axis=0, skipna=True).
                                          reindex(years,fill_value=0.0))
    demo_residual_total_nonvola_outdoor = (resid_ratio_mat_nonVola_outdoor.sum(axis=0, skipna=True).
                                           reindex(years,fill_value=0.0))
    PFAS_predict['F7_vola_indoor'] = (PFAS_predict['demo_InteriorWall_RepaintMass'].astype(float)
                                      * demo_residual_total_vola_indoor.reindex(PFAS_predict['year']).to_numpy()
                                      * (p('Con_vola_indoor') / 1000.0))  # tonnes
    PFAS_predict['F7_vola_outdoor'] = (PFAS_predict['demo_ExteriorWall_RepaintMass'].astype(float)
                                       * demo_residual_total_vola_outdoor.reindex(PFAS_predict['year']).to_numpy()
                                       * (p('Con_vola_outdoor') / 1000.0))
    PFAS_predict['F7_nonVola_indoor'] = (PFAS_predict['demo_InteriorWall_RepaintMass'].astype(float)
                                         * demo_residual_total_nonvola_indoor.reindex(PFAS_predict['year']).to_numpy()
                                         * (p('Con_nonVola_indoor') / 1000.0))
    PFAS_predict['F7_nonVola_outdoor'] = (PFAS_predict['demo_ExteriorWall_RepaintMass'].astype(float)
                                          * demo_residual_total_nonvola_outdoor.reindex(PFAS_predict['year']).to_numpy()
                                          * (p('Con_nonVola_outdoor') / 1000.0))

    # --- Time-ordered index ---
    PFAS_predict = PFAS_predict.sort_values('year').reset_index(drop=True)

    # --- In-use stocks (s_*) ---
    delta = (PFAS_predict['F3_vola_indoor'].astype(float)
             - PFAS_predict['F6_vola_indoor'].astype(float)
             - PFAS_predict['F7_vola_indoor'].astype(float)).fillna(0.0)
    # s0 = float(np.asarray(s0_vola_indoor_2019).ravel()[0])
    PFAS_predict['s_vola_indoor'] = delta.cumsum()

    delta = (PFAS_predict['F3_nonVola_indoor'].astype(float)
             - PFAS_predict['F6_nonVola_indoor'].astype(float)
             - PFAS_predict['F7_nonVola_indoor'].astype(float)).fillna(0.0)
    # s0 = float(np.asarray(s0_nonVola_indoor_2019).ravel()[0])
    PFAS_predict['s_nonVola_indoor'] = delta.cumsum()

    delta = (PFAS_predict['F3_vola_outdoor'].astype(float)
             - PFAS_predict['F5_vola_outdoor'].astype(float)
             - PFAS_predict['F7_vola_outdoor'].astype(float)).fillna(0.0)
    # s0 = float(np.asarray(s0_vola_outdoor_2019).ravel()[0])
    PFAS_predict['s_vola_outdoor'] = delta.cumsum()

    delta = (PFAS_predict['F3_nonVola_outdoor'].astype(float)
             - PFAS_predict['F5_nonVola_outdoor'].astype(float)
             - PFAS_predict['F7_nonVola_outdoor'].astype(float)).fillna(0.0)
    # s0 = float(np.asarray(s0_nonVola_outdoor_2019).ravel()[0])
    PFAS_predict['s_nonVola_outdoor'] = delta.cumsum()

    # --- Demolition → landfill accumulation & LF emissions (F8, F9, accu_*) ---
    # demo paint mass accumulation
    demo_residual_matrix_paintMass_indoor = demo_residual_matrix_PaintMass(r=0.6,
                                                                           start=1999,
                                                                           end=end_year,
                                                                           repaint_every=repaint_every_indoor,
                                                                           first_col=start_year)
    demo_residual_matrix_paintMass_outdoor = demo_residual_matrix_PaintMass(r=0.6,
                                                                            start=1999,
                                                                            end=end_year,
                                                                            repaint_every=repaint_every_outdoor,
                                                                            first_col=start_year)

    demo_residual_total_paintMass_indoor = (demo_residual_matrix_paintMass_indoor.sum(axis=0, skipna=True).
                                            reindex(years, fill_value=0.0))
    demo_residual_total_paintMass_outdoor = (demo_residual_matrix_paintMass_outdoor.sum(axis=0, skipna=True).
                                             reindex(years, fill_value=0.0))

    PFAS_predict['demo_paintMass_indoor'] = (PFAS_predict['demo_InteriorWall_RepaintMass'].astype(float) *
                                             demo_residual_total_paintMass_indoor.reindex(PFAS_predict['year']).
                                             to_numpy())  # in the unit of million kg
    PFAS_predict['demo_paintMass_outdoor'] = (PFAS_predict['demo_ExteriorWall_RepaintMass'].astype(float) *
                                              demo_residual_total_paintMass_outdoor.reindex(PFAS_predict['year']).
                                              to_numpy())
    PFAS_predict['demo_paintMass_total'] = (PFAS_predict['demo_paintMass_indoor'] +
                                            PFAS_predict['demo_paintMass_outdoor']) # in the unit of million kg
    PFAS_predict['demo_paintMass_accum'] = PFAS_predict['demo_paintMass_total'].astype(float).fillna(0.0).cumsum()

    # landfill leachate & LFG
    PFAS_predict['F9_nonVola_leachate'] = ((PFAS_predict['demo_paintMass_accum'] *
                                            p('Leachate_con_nonVola')) * LG * 365 / SA) / 1e9  # tonnes

    PFAS_predict['F8_vola_LFG'] = ((PFAS_predict['demo_paintMass_accum'] * 1e6 * p('LFG_con_vola')) *
                                   ((p('LFG_gen_rate')*405+p('LFG_gen_rate')*0.1*864)/1269) * 365 / (SA * 1000.0)) / 1e15  # tonnes

    # landfill stocks (tonnes)
    delta = (PFAS_predict['F7_vola_indoor'].astype(float)
             + PFAS_predict['F7_vola_outdoor'].astype(float)
             - PFAS_predict['F8_vola_LFG'].astype(float)).fillna(0.0)
    PFAS_predict['accu_LF_vola'] = delta.cumsum()

    delta = (PFAS_predict['F7_nonVola_indoor'].astype(float)
             + PFAS_predict['F7_nonVola_outdoor'].astype(float)
             - PFAS_predict['F9_nonVola_leachate'].astype(float)).fillna(0.0)
    PFAS_predict['accu_LF_nonVola'] = delta.cumsum()

    PFAS_predict["in_use_stock_total"] = PFAS_predict[["s_vola_indoor", "s_nonVola_indoor",
                                                       "s_vola_outdoor", "s_nonVola_outdoor"]].sum(axis=1)

    PFAS_predict["in_use_emission_total"] = PFAS_predict[["F6_vola_indoor", "F6_nonVola_indoor",
                                                          "F5_vola_outdoor", "F5_nonVola_outdoor"]].sum(axis=1)

    PFAS_predict["landfill_accu_total"] = PFAS_predict[["accu_LF_vola", "accu_LF_nonVola"]].sum(axis=1)

    PFAS_predict["landfill_emission_total"] = PFAS_predict[["F9_nonVola_leachate", "F8_vola_LFG"]].sum(axis=1)

    return PFAS_predict