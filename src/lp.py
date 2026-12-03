"""第二阶段局部投影（连续日历月索引、同一样本四规格阶梯、Holm校正、非对称Wald与MDE）。"""
import numpy as np
import pandas as pd
from scipy import stats
from .stage1 import ols_hac_calendar

def holm_adjust(pvals):
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        running_max = max(running_max, (m - rank) * p[idx])
        adj[idx] = min(1.0, running_max)
    return adj

def run_lp_suite(panel: pd.DataFrame, target_col: str, snap_target_col: str,
                 score_col: str = "re_score_main", eps_col: str = "eps_main", horizons=range(1, 25)):
    df = panel.copy()
    pre_snaps = list(dict.fromkeys([
        f"snap1_{snap_target_col}", f"snap2_{snap_target_col}",
        "snap1_hp_yoy_l0", "snap1_sales_l0", "snap1_ppi_l0", "snap1_ind_l0",
        "snap1_m1_m2_l0", "snap1_pmi_l0", "snap1_export_yoy_l0", "snap1_brent_yoy_l0", "snap1_comm_yoy_l0",
    ]))
    spec_tables = {k: [] for k in ["A_simple", "B_main_no_conc", "C_main", "D_expost"]}
    for h in horizons:
        df["y_chg"] = df[target_col].shift(-h) - df[f"snap1_{snap_target_col}"]
        df["d_brent_fut"] = df["brent_yoy"].shift(-h) - df["snap1_brent_yoy_l0"]
        df["d_comm_fut"] = df["comm_yoy"].shift(-h) - df["snap1_comm_yoy_l0"]
        df["covid_h"] = df["covid"].shift(-h)
        req_all = ["y_chg", score_col, eps_col, "cap_score", "tar_score", "covid_h", "d_brent_fut", "d_comm_fut"] + pre_snaps
        sub = df[(df["date"] >= "2010-01-01") & (df["date"] <= "2026-10-01")].dropna(subset=req_all).copy()
        n_obs, n_ev_m, maxlags = int(len(sub)), int((sub[score_col] != 0).sum()), max(4, h + 1)
        specs_def = {
            "A_simple": (score_col, [score_col, f"snap1_{snap_target_col}", f"snap2_{snap_target_col}"]),
            "B_main_no_conc": (eps_col, [eps_col] + pre_snaps),
            "C_main": (eps_col, [eps_col] + pre_snaps + ["cap_score", "tar_score"]),
            "D_expost": (eps_col, [eps_col] + pre_snaps + ["cap_score", "tar_score", "covid_h", "d_brent_fut", "d_comm_fut"]),
        }
        for sname, (svar, xlist) in specs_def.items():
            res = ols_hac_calendar(sub["y_chg"], sub[xlist], sub["cal_m"].values, maxlags=maxlags)
            b, se, p = float(res.params[svar]), float(res.bse[svar]), float(res.pvalues[svar])
            spec_tables[sname].append({
                "h": h, "beta": b, "se": se,
                "ci90_lo": b - 1.64485 * se, "ci90_hi": b + 1.64485 * se,
                "ci68_lo": b - se, "ci68_hi": b + se,
                "pval": p, "n_obs": n_obs, "n_event_months": n_ev_m,
            })
    out = {}
    for sname, rows in spec_tables.items():
        tdf = pd.DataFrame(rows)
        tdf["p_holm"] = holm_adjust(tdf["pval"].values)
        out[sname] = tdf
    return out

def compute_mde_table(lp_ppi: dict, lp_sales: dict, lp_ind: dict) -> pd.DataFrame:
    """计算 80% 功效、5% 显著性下的最小可检测效应 MDE = 2.8 * median(SE_h)。"""
    rows = []
    for name, d in [("PPI 同比", lp_ppi), ("全国商品房销售额当月同比", lp_sales), ("规模以上工业增加值同比", lp_ind)]:
        se_med = float(d["C_main"]["se"].median())
        se_h12 = float(d["C_main"].loc[d["C_main"]["h"] == 12, "se"].iloc[0])
        rows.append({
            "indicator": name, "median_se_pp": round(se_med, 3),
            "se_h12_pp": round(se_h12, 3), "mde_80pct_pp": round(2.8 * se_med, 2),
        })
    return pd.DataFrame(rows)

def run_asymmetry_wald(panel: pd.DataFrame, target_col="ppi_yoy", snap_target_col="ppi_l0", eps_col="eps_main"):
    df = panel.copy()
    df["tight_pos"] = np.maximum(df[eps_col], 0.0)
    df["ease_pos"] = np.maximum(-df[eps_col], 0.0)
    pre_snaps = list(dict.fromkeys([
        f"snap1_{snap_target_col}", f"snap2_{snap_target_col}",
        "snap1_hp_yoy_l0", "snap1_sales_l0", "snap1_ppi_l0", "snap1_ind_l0",
        "snap1_m1_m2_l0", "snap1_pmi_l0", "snap1_export_yoy_l0", "snap1_brent_yoy_l0", "snap1_comm_yoy_l0",
    ]))
    rows = []
    for h in range(1, 25):
        df["y_chg"] = df[target_col].shift(-h) - df[f"snap1_{snap_target_col}"]
        xlist = ["tight_pos", "ease_pos"] + pre_snaps + ["cap_score", "tar_score"]
        sub = df[(df["date"] >= "2010-01-01") & (df["date"] <= "2026-10-01")].dropna(subset=["y_chg"] + xlist).copy()
        res = ols_hac_calendar(sub["y_chg"], sub[xlist], sub["cal_m"].values, maxlags=max(4, h + 1))
        bt, be = float(res.params["tight_pos"]), float(res.params["ease_pos"])
        cov_m = res.cov_params()
        var_sum = float(cov_m.loc["tight_pos", "tight_pos"] + cov_m.loc["ease_pos", "ease_pos"] + 2.0 * cov_m.loc["tight_pos", "ease_pos"])
        se_sum = np.sqrt(max(var_sum, 1e-12))
        b_sum = bt + be
        p_wald = float(2.0 * (1.0 - stats.norm.cdf(abs(b_sum / se_sum))))
        rows.append({
            "h": h, "beta_tight": bt, "p_tight": float(res.pvalues["tight_pos"]),
            "beta_ease": be, "p_ease": float(res.pvalues["ease_pos"]),
            "beta_sum_asym": b_sum, "se_sum_asym": se_sum,
            "sum_ci90_lo": b_sum - 1.64485 * se_sum, "sum_ci90_hi": b_sum + 1.64485 * se_sum,
            "p_wald": p_wald, "n_obs": int(len(sub)),
        })
    out = pd.DataFrame(rows)
    out["p_wald_holm"] = holm_adjust(out["p_wald"].values)
    return out


def run_single_dosage_lp(panel: pd.DataFrame, horizons=(3, 6, 12, 21)):
    """选择覆盖较好的金融剂量工具单独估计（每上调 5 个百分点首付 / 每上调 25bp 利率），不强行合成总分。"""
    df = panel.copy()
    pre_snaps = [
        "snap1_hp_yoy_l0", "snap1_sales_l0", "snap1_ppi_l0", "snap1_ind_l0",
        "snap1_m1_m2_l0", "snap1_pmi_l0", "snap1_export_yoy_l0", "snap1_brent_yoy_l0",
    ]
    rows = []
    for inst_col, inst_lbl in [("downpay_5pp", "首付比例（每上调5个百分点）"), ("rate_25bp", "房贷利率/贴息（每上调25bp）")]:
        for target_col, snap_c, t_lbl in [("sales_obs", "sales_l0", "商品房销售额同比"), ("ppi_yoy", "ppi_l0", "PPI 同比")]:
            for h in horizons:
                df["y_chg"] = df[target_col].shift(-h) - df[f"snap1_{snap_c}"]
                xlist = [inst_col] + list(dict.fromkeys([f"snap1_{snap_c}", f"snap2_{snap_c}"] + pre_snaps)) + ["cap_score", "tar_score"]
                sub = df[(df["date"] >= "2010-01-01") & (df["date"] <= "2026-10-01")].dropna(subset=["y_chg"] + xlist).copy()
                res = ols_hac_calendar(sub["y_chg"], sub[xlist], sub["cal_m"].values, maxlags=max(4, h + 1))
                b, se, p = float(res.params[inst_col]), float(res.bse[inst_col]), float(res.pvalues[inst_col])
                rows.append({
                    "instrument": inst_lbl, "target": t_lbl, "h": h,
                    "n_obs": int(len(sub)), "n_nonzero_months": int((sub[inst_col] != 0).sum()),
                    "beta_pp": round(b, 3), "se_pp": round(se, 3),
                    "ci90": f"[{b - 1.645*se:+.2f}, {b + 1.645*se:+.2f}]", "pval": round(p, 4),
                })
    return pd.DataFrame(rows)


def run_dosage_loo(panel: pd.DataFrame, events_df: pd.DataFrame, horizons=(12, 21)):
    """逐次剔除首付比例调整月后的留一敏感性检验（商品房销售额同比，h=12 与 h=21）。"""
    df = panel.copy()
    df["ym"] = df["date"].dt.strftime("%Y-%m")
    ev_m = events_df[events_df["in_main_spec"] == 1].copy()
    ev_m["ym"] = ev_m["public_date"].astype(str).str[:7]
    # Build concise policy label per month for downpay events
    short_map = {
        "2010-01": "国十一条(+10pp)",
        "2010-04": "新国十条(+10pp)",
        "2010-09": "929二次调控(+10pp)",
        "2011-01": "新国八条(+10pp)",
        "2014-09": "930新政(-10pp)",
        "2015-03": "330新政(-20pp)",
        "2015-08": "公积金二套(-10pp)",
        "2015-09": "非限购首套(-5pp)",
        "2016-02": "202首付下调(-5pp)",
        "2023-08": "认房不认贷(-5pp)",
        "2024-05": "517新政(-5pp)",
        "2024-09": "924/926新政(-5pp)",
    }
    pre_snaps = [
        "snap1_hp_yoy_l0", "snap1_sales_l0", "snap1_ppi_l0", "snap1_ind_l0",
        "snap1_m1_m2_l0", "snap1_pmi_l0", "snap1_export_yoy_l0", "snap1_brent_yoy_l0",
    ]
    rows, sum_rows = [], []
    for h in horizons:
        df["y_chg"] = df["sales_obs"].shift(-h) - df["snap1_sales_l0"]
        xlist = ["downpay_5pp"] + list(dict.fromkeys(["snap1_sales_l0", "snap2_sales_l0"] + pre_snaps)) + ["cap_score", "tar_score"]
        sub = df[(df["date"] >= "2010-01-01") & (df["date"] <= "2026-10-01")].dropna(subset=["y_chg"] + xlist).copy()
        res_full = ols_hac_calendar(sub["y_chg"], sub[xlist], sub["cal_m"].values, maxlags=max(4, h + 1))
        b_full = float(res_full.params["downpay_5pp"])
        se_full = float(res_full.bse["downpay_5pp"])
        nz_months = sub.loc[sub["downpay_5pp"] != 0, ["ym", "downpay_5pp"]].drop_duplicates("ym")
        h_rows = []
        for _, r in nz_months.iterrows():
            ym = str(r["ym"])
            bp = int(round(float(r["downpay_5pp"]) * 500))
            sub_loo = sub[sub["ym"] != ym].copy()
            res_l = ols_hac_calendar(sub_loo["y_chg"], sub_loo[xlist], sub_loo["cal_m"].values, maxlags=max(4, h + 1))
            b_l = float(res_l.params["downpay_5pp"])
            se_l = float(res_l.bse["downpay_5pp"])
            p_l = float(res_l.pvalues["downpay_5pp"])
            lbl = short_map.get(ym, ym)
            rec = {
                "h": h, "dropped_month": ym, "policy_short": lbl, "downpay_bp": bp,
                "n_obs": int(len(sub_loo)), "beta_full": round(b_full, 3), "se_full": round(se_full, 3),
                "beta_loo": round(b_l, 3), "se_loo": round(se_l, 3),
                "ci90_lo": round(b_l - 1.645 * se_l, 3), "ci90_hi": round(b_l + 1.645 * se_l, 3),
                "pval_loo": round(p_l, 4), "delta_from_full": round(b_l - b_full, 3),
            }
            rows.append(rec)
            h_rows.append(rec)
        hdf = pd.DataFrame(h_rows)
        idx_max = hdf["delta_from_full"].abs().idxmax()
        top = hdf.loc[idx_max]
        dir_ok = bool((hdf["beta_loo"] < 0).all()) if b_full < 0 else bool((hdf["beta_loo"] > 0).all())
        sum_rows.append({
            "h": h, "n_nonzero_months": int(len(hdf)), "beta_full": round(b_full, 3),
            "loo_min": round(float(hdf["beta_loo"].min()), 3), "loo_max": round(float(hdf["beta_loo"].max()), 3),
            "direction_unchanged": dir_ok,
            "most_influential_month": str(top["dropped_month"]),
            "most_influential_policy": str(top["policy_short"]),
            "beta_without_influential": float(top["beta_loo"]),
            "max_abs_delta": round(float(abs(top["delta_from_full"])), 3),
        })
    return pd.DataFrame(rows), pd.DataFrame(sum_rows)
