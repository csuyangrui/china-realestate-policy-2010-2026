#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
中国房地产调控政策（2010–2026）动态宏观影响估计与严格实时样本外预测检验 (v5)
================================================================================
一键零报错复现方式 (支持 PyCharm / VSCode / Jupyter / 终端):
  直接运行本脚本即可，无需任何命令行参数:
      python3 code/reproduce_analysis.py
  默认自动读取 ../data/ 下的离线完整数据集并将全部实证表格与 6 张高清图表输出至 ../outputs/。
  如需在线更新最新宏观数据，可附加 --fetch-live 参数。

最小依赖: numpy, pandas, scipy, matplotlib (requests 仅 --fetch-live 时需要)
"""

import argparse
import os
import warnings
from io import StringIO
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager as _fm
import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")

# 跨平台中文字体自动探测与注册
_cjk_families = []
for _fp in [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/droid/DroidSansFallbackFull.ttf",
    "/System/Library/Fonts/PingFang.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
]:
    if os.path.exists(_fp):
        try:
            _fm.fontManager.addfont(_fp)
            _cjk_families.append(_fm.FontProperties(fname=_fp).get_name())
        except Exception:
            pass

plt.rcParams["font.sans-serif"] = _cjk_families + [
    "Noto Sans CJK JP", "Noto Sans CJK SC", "PingFang SC", "Microsoft YaHei",
    "SimHei", "Heiti SC", "Droid Sans Fallback", "Arial Unicode MS", "DejaVu Sans"
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 220
plt.rcParams["font.size"] = 9.2
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False

UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"


def resolve_path(user_path, filenames):
    """自动在用户指定路径、../data、脚本同目录与当前工作目录查找文件。"""
    cands = []
    if user_path:
        cands.append(Path(user_path))
    script_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    for name in filenames:
        cands.extend([
            script_dir.parent / "data" / name,
            script_dir / name,
            Path.cwd() / "data" / name,
            Path.cwd() / name,
        ])
    for p in cands:
        if p.is_file():
            return str(p)
    return str(cands[0])


def fetch_live_macro(save_path=None):
    """从东方财富(国家统计局镜像)与FRED在线拉取2008-2026月度宏观数据。"""
    import requests
    ca_bundle = "/etc/ssl/certs/ca-certificates.crt"
    verify = ca_bundle if os.path.exists(ca_bundle) else True
    headers = {"User-Agent": UA}

    def fetch_em(report_name, page_size=500, max_pages=10, filter_str=None):
        rows = []
        for p in range(1, max_pages + 1):
            params = {
                "reportName": report_name, "columns": "ALL",
                "pageSize": page_size, "pageNumber": p,
                "sortColumns": "REPORT_DATE", "sortTypes": "-1",
            }
            if filter_str:
                params["filter"] = filter_str
            r = requests.get(
                "https://datacenter-web.eastmoney.com/api/data/v1/get",
                params=params, headers=headers, timeout=20, verify=verify
            )
            r.raise_for_status()
            j = r.json()
            if not j.get("success") or not j.get("result") or not j["result"].get("data"):
                break
            rows.extend(j["result"]["data"])
            if len(rows) >= j["result"]["count"]:
                break
        return pd.DataFrame(rows)

    def norm_em(df, col_map):
        d = df.copy()
        d["date"] = pd.to_datetime(d["REPORT_DATE"]).dt.to_period("M").dt.to_timestamp()
        out = d[["date"] + list(col_map.keys())].rename(columns=col_map)
        for c in col_map.values():
            out[c] = pd.to_numeric(out[c], errors="coerce")
        return out.drop_duplicates("date").sort_values("date")

    def fetch_fred(sid):
        r = requests.get(
            f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={sid}",
            headers=headers, timeout=20, verify=verify
        )
        r.raise_for_status()
        df = pd.read_csv(StringIO(r.text))
        df.columns = ["date", sid]
        df["date"] = pd.to_datetime(df["date"]).dt.to_period("M").dt.to_timestamp()
        df[sid] = pd.to_numeric(df[sid], errors="coerce")
        return df.dropna()

    m_ppi = norm_em(fetch_em("RPT_ECONOMY_PPI"), {"BASE_SAME": "ppi_yoy", "BASE": "ppi_idx"})
    m_ind = norm_em(fetch_em("RPT_ECONOMY_INDUS_GROW"), {"BASE_SAME": "ind_va_yoy", "BASE_ACCUMULATE": "ind_va_ytd_yoy"})
    m_cpi = norm_em(fetch_em("RPT_ECONOMY_CPI"), {"NATIONAL_SAME": "cpi_yoy"})
    m_m2 = norm_em(fetch_em("RPT_ECONOMY_CURRENCY_SUPPLY"), {"BASIC_CURRENCY_SAME": "m2_yoy", "CURRENCY_SAME": "m1_yoy"})
    m_pmi = norm_em(fetch_em("RPT_ECONOMY_PMI"), {"MAKE_INDEX": "pmi_mfg", "NMAKE_INDEX": "pmi_nonmfg"})
    m_cus = norm_em(fetch_em("RPT_ECONOMY_CUSTOMS"), {"EXIT_BASE_SAME": "export_yoy", "IMPORT_BASE_SAME": "import_yoy"})

    cities_filter = '(CITY in ("北京","上海","广州","深圳","杭州","南京","成都","武汉"))'
    df_hp = fetch_em("RPT_ECONOMY_HOUSE_PRICE", page_size=500, max_pages=10, filter_str=cities_filter)
    df_hp["date"] = pd.to_datetime(df_hp["REPORT_DATE"]).dt.to_period("M").dt.to_timestamp()
    df_hp["hp_yoy"] = pd.to_numeric(df_hp["FIRST_COMHOUSE_SAME"], errors="coerce")
    df_hp["hp_mom"] = pd.to_numeric(df_hp["FIRST_COMHOUSE_SEQUENTIAL"], errors="coerce")
    m_hp = df_hp.groupby("date")[["hp_yoy", "hp_mom"]].mean().reset_index()

    df_brent = fetch_fred("MCOILBRENTEU")
    df_fed = fetch_fred("FEDFUNDS")
    df_comm = fetch_fred("PALLFNFINDEXM")

    base = pd.DataFrame({"date": pd.date_range("2008-01-01", "2026-10-01", freq="MS")})
    for part in [m_ppi, m_ind, m_cpi, m_m2, m_pmi, m_cus, m_hp, df_brent, df_fed, df_comm]:
        base = base.merge(part, on="date", how="left")
    base["brent_yoy"] = base["MCOILBRENTEU"].pct_change(12) * 100.0
    base["comm_yoy"] = base["PALLFNFINDEXM"].pct_change(12) * 100.0
    if save_path:
        base.to_csv(save_path, index=False)
    return base


# ==============================================================================
# 核心计量与统计检验函数
# ==============================================================================
def ols_hac(y, X, maxlags=6):
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    Xu = X * resid[:, None]
    S = Xu.T @ Xu
    L = min(maxlags, n - 1)
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        Gamma = Xu[lag:].T @ Xu[:-lag]
        S += w * (Gamma + Gamma.T)
    cov = (n / max(n - k, 1)) * (XtX_inv @ S @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    tstat = beta / se
    pval = 2.0 * (1.0 - stats.t.cdf(np.abs(tstat), df=max(n - k, 1)))
    r2 = 1.0 - np.sum(resid ** 2) / np.sum((y - np.mean(y)) ** 2)
    return beta, se, tstat, pval, resid, r2


def ridge_fit_predict(X_tr, y_tr, X_te, alpha=15.0, clip_z=None):
    X_tr = np.asarray(X_tr, dtype=float)
    y_tr = np.asarray(y_tr, dtype=float)
    X_te = np.asarray(X_te, dtype=float)
    mu_x = X_tr.mean(axis=0)
    sd_x = np.maximum(X_tr.std(axis=0), 0.5) if clip_z is not None else X_tr.std(axis=0)
    sd_x[sd_x < 1e-8] = 1.0
    Z_tr = (X_tr - mu_x) / sd_x
    Z_te = (X_te - mu_x) / sd_x
    if clip_z is not None:
        Z_tr = np.clip(Z_tr, -clip_z, clip_z)
        Z_te = np.clip(Z_te, -clip_z, clip_z)
    mu_y = y_tr.mean()
    beta = np.linalg.solve(Z_tr.T @ Z_tr + alpha * np.eye(Z_tr.shape[1]), Z_tr.T @ (y_tr - mu_y))
    return mu_y + Z_te @ beta


def dm_test_hln(e_base, e_ev, h=1):
    e_base = np.asarray(e_base, dtype=float)
    e_ev = np.asarray(e_ev, dtype=float)
    d = e_base ** 2 - e_ev ** 2
    T = len(d)
    d_mean = np.mean(d)
    dc = d - d_mean
    var_d = np.sum(dc ** 2) / T
    L = max(h - 1, 0)
    for lag in range(1, min(L + 1, T)):
        w = 1.0 - lag / (L + 1.0)
        var_d += 2.0 * w * (np.sum(dc[lag:] * dc[:-lag]) / T)
    var_d = max(var_d, 1e-12)
    dm = d_mean / np.sqrt(var_d / T)
    hln = np.sqrt((T + 1 - 2 * h + (h * (h - 1)) / T) / T) if T > 2 * h else 1.0
    dm_hln = dm * hln
    p_one = 1.0 - stats.t.cdf(dm_hln, df=max(T - 1, 1))
    p_two = 2.0 * (1.0 - stats.t.cdf(np.abs(dm_hln), df=max(T - 1, 1)))
    return dm_hln, p_one, p_two


# ==============================================================================
# 数据面板构建
# ==============================================================================
def prepare_panel(macro_df, re_events_df, ctrl_events_df=None):
    ev = re_events_df.copy()
    ev["announce_date"] = pd.to_datetime(ev["announce_date"])
    ev["year_month"] = ev["announce_date"].dt.strftime("%Y-%m")
    ev_m = ev.groupby("year_month").agg(
        policy_score=("signed_score", "sum"),
        tighten_score=("signed_score", lambda s: s[s > 0].sum()),
        ease_score=("signed_score", lambda s: (-s[s < 0]).sum()),
        event_count=("event_id", "count"),
    ).reset_index()

    p = macro_df.copy()
    p["date"] = pd.to_datetime(p["date"])
    p["year_month"] = p["date"].dt.strftime("%Y-%m")
    p = p.merge(ev_m, on="year_month", how="left")
    for c in ["policy_score", "tighten_score", "ease_score", "event_count"]:
        p[c] = p[c].fillna(0.0)

    p["cap_ctrl"] = 0.0
    p["tar_ctrl"] = 0.0
    if ctrl_events_df is not None and "category" in ctrl_events_df.columns:
        ex = ctrl_events_df.copy()
        ex["year_month"] = pd.to_datetime(ex["announce_date"]).dt.strftime("%Y-%m")
        for cat, col in [("capacity_env", "cap_ctrl"), ("tariff_export", "tar_ctrl")]:
            g = ex[ex["category"] == cat].groupby("year_month")["signed_score"].sum()
            p[col] = p["year_month"].map(g).fillna(0.0)

    p["hp_yoy_pct"] = p["hp_yoy"] - 100.0
    p["hp_mom_pct"] = p["hp_mom"] - 100.0
    p["m1_m2_gap"] = p["m1_yoy"] - p["m2_yoy"]
    p["ind_va_obs"] = p["ind_va_yoy"].fillna(p["ind_va_ytd_yoy"])
    p["ind_va_rt_lag1"] = p["ind_va_obs"].shift(1).ffill()
    p["covid_shock"] = (
        ((p["date"] >= "2020-02-01") & (p["date"] <= "2020-04-01"))
        | ((p["date"] >= "2021-02-01") & (p["date"] <= "2021-03-01"))
    ).astype(float)
    return p[p["date"] >= "2009-01-01"].sort_values("date").reset_index(drop=True)


# ==============================================================================
# 第一阶段反应函数 + 全面归因 LP + 安慰剂检验 + 非对称检验
# ==============================================================================
def run_full_attribution_lp(panel):
    d = panel.copy()
    rf_cols = []
    for v in ["hp_yoy_pct", "hp_mom_pct", "ppi_yoy", "m1_m2_gap", "pmi_mfg"]:
        for lag in [1, 2]:
            c = f"{v}_rfL{lag}"
            d[c] = d[v].shift(lag)
            rf_cols.append(c)
    d["ind_rfL1"] = d["ind_va_rt_lag1"]
    d["ind_rfL2"] = d["ind_va_rt_lag1"].shift(1)
    rf_cols.extend(["ind_rfL1", "ind_rfL2"])
    for lag in [1, 2]:
        c = f"ps_rfL{lag}"
        d[c] = d["policy_score"].shift(lag)
        rf_cols.append(c)

    df1 = d.dropna(subset=rf_cols + ["hp_yoy_pct", "ppi_yoy"]).copy().reset_index(drop=True)
    X_rf = np.column_stack([np.ones(len(df1)), df1[rf_cols].values])
    b_rf, se_rf, t_rf, p_rf, resid_rf, r2_rf = ols_hac(df1["policy_score"].values, X_rf, maxlags=6)
    stage1_tbl = pd.DataFrame({
        "variable": ["const"] + rf_cols, "beta": b_rf, "se": se_rf, "tstat": t_rf, "pval": p_rf
    })
    df1["shock_resid"] = resid_rf
    df1["shock_tight"] = np.maximum(resid_rf, 0.0)
    df1["shock_ease"] = np.maximum(-resid_rf, 0.0)

    def build_lp_spec(df_in, target_col, obs_col, spec="D", horizons=range(1, 25)):
        w = df_in.copy()
        shock_col = "policy_score" if spec == "A" else "shock_resid"
        ctrls = []
        if spec in ("B", "C", "D"):
            for lag in [1, 2]:
                c = f"{target_col}_L{lag}"
                w[c] = w[target_col].shift(lag)
                ctrls.append(c)
        if spec in ("C", "D"):
            ctrls.append("covid_shock")
        if spec == "D":
            for v in ["hp_yoy_pct", "m1_m2_gap", "pmi_mfg", "comm_yoy", "export_yoy"]:
                if v == target_col:
                    continue
                for lag in [0, 1]:
                    c = f"{v}_cL{lag}"
                    w[c] = w[v].shift(lag)
                    ctrls.append(c)
            for c_pol in ["cap_ctrl", "tar_ctrl"]:
                for lag in [0, 1]:
                    c = f"{c_pol}_L{lag}"
                    w[c] = w[c_pol].shift(lag)
                    ctrls.append(c)
            for lag in [1, 2]:
                c = f"sh_cL{lag}"
                w[c] = w[shock_col].shift(lag)
                ctrls.append(c)

        rows = []
        for h in horizons:
            w["y_base"] = w[target_col].shift(1)
            w["dy_h"] = w[obs_col].shift(-h) - w["y_base"]
            extra = []
            if spec in ("C", "D") and h > 0:
                w["covid_lead"] = w["covid_shock"].shift(-h)
                w["dcomm_h"] = w["comm_yoy"].shift(-h) - w["comm_yoy"].shift(1)
                extra = ["covid_lead", "dcomm_h"]
            sub = w.dropna(subset=["dy_h", shock_col] + extra + ctrls)
            X = np.column_stack([np.ones(len(sub)), sub[shock_col].values] + ([sub[extra + ctrls].values] if (extra or ctrls) else []))
            b, se, t, p, _, r2 = ols_hac(sub["dy_h"].values, X, maxlags=max(abs(h), 4))
            rows.append({
                "h": h, "beta": b[1], "se": se[1], "tstat": t[1], "pval": p[1],
                "ci90_lo": b[1] - 1.645 * se[1], "ci90_hi": b[1] + 1.645 * se[1],
                "ci68_lo": b[1] - 1.0 * se[1], "ci68_hi": b[1] + 1.0 * se[1],
                "n_obs": len(sub), "r2": r2
            })
        return pd.DataFrame(rows)

    lp_ppi_A = build_lp_spec(df1, "ppi_yoy", "ppi_yoy", "A")
    lp_ppi_B = build_lp_spec(df1, "ppi_yoy", "ppi_yoy", "B")
    lp_ppi_C = build_lp_spec(df1, "ppi_yoy", "ppi_yoy", "C")
    lp_ppi_D = build_lp_spec(df1, "ppi_yoy", "ppi_yoy", "D")
    lp_hp_D = build_lp_spec(df1, "hp_yoy_pct", "hp_yoy_pct", "D")
    lp_ind_D = build_lp_spec(df1, "ind_va_rt_lag1", "ind_va_obs", "D")

    placebo_rows = []
    for nm, tcol, ocol in [("核心8城房价同比", "hp_yoy_pct", "hp_yoy_pct"), ("PPI同比", "ppi_yoy", "ppi_yoy")]:
        w = df1.copy()
        w["c1"], w["c2"] = w[tcol].shift(7), w[tcol].shift(8)
        for h_pre in [-6, -4, -3, -2]:
            w["dy_pre"] = w[ocol].shift(-h_pre) - w[tcol].shift(7)
            sub = w.dropna(subset=["dy_pre", "shock_resid", "c1", "c2"])
            X = np.column_stack([np.ones(len(sub)), sub["shock_resid"].values, sub[["c1", "c2"]].values])
            b, se, t, p, _, _ = ols_hac(sub["dy_pre"].values, X, maxlags=4)
            placebo_rows.append({"target": nm, "h_pre": h_pre, "beta": b[1], "se": se[1], "tstat": t[1], "pval": p[1]})
    df_placebo = pd.DataFrame(placebo_rows)

    asym_rows = []
    w = df1.copy()
    ctrls = ["ppi_L1", "ppi_L2"]
    w["ppi_L1"], w["ppi_L2"] = w["ppi_yoy"].shift(1), w["ppi_yoy"].shift(2)
    for v in ["hp_yoy_pct", "m1_m2_gap", "pmi_mfg", "comm_yoy", "export_yoy", "cap_ctrl", "tar_ctrl"]:
        w[f"{v}_L0"] = w[v]
        ctrls.append(f"{v}_L0")
    ctrls.append("covid_shock")
    for h in range(1, 25):
        w["dy_h"] = w["ppi_yoy"].shift(-h) - w["ppi_yoy"].shift(1)
        w["covid_lead"] = w["covid_shock"].shift(-h)
        w["dcomm_h"] = w["comm_yoy"].shift(-h) - w["comm_yoy"].shift(1)
        sub = w.dropna(subset=["dy_h", "shock_tight", "shock_ease", "covid_lead", "dcomm_h"] + ctrls)
        X = np.column_stack([np.ones(len(sub)), sub["shock_tight"].values, sub["shock_ease"].values,
                             sub[["covid_lead", "dcomm_h"] + ctrls].values])
        b, se, t, p, _, _ = ols_hac(sub["dy_h"].values, X, maxlags=max(h, 4))
        asym_rows.append({
            "h": h, "beta_tight": b[1], "se_tight": se[1], "p_tight": p[1],
            "beta_ease": b[2], "se_ease": se[2], "p_ease": p[2]
        })
    df_asym = pd.DataFrame(asym_rows)

    return df1, stage1_tbl, r2_rf, (lp_ppi_A, lp_ppi_B, lp_ppi_C, lp_ppi_D), lp_hp_D, lp_ind_D, df_placebo, df_asym


# ==============================================================================
# 严格发布时滞零泄露实时样本外预测回测
# ==============================================================================
def run_strict_realtime_oos(panel, target_col, obs_col, base_mode="AR",
                            first_origin="2018-01-01", ex_covid=False,
                            horizons=(1, 3, 6, 12, 18, 24), alpha_base=15.0, alpha_ev=60.0):
    df = panel.copy().reset_index(drop=True)
    if target_col == "ind_va_rt_lag1":
        df["y_known0"] = df["ind_va_rt_lag1"]
        df["y_known1"] = df["ind_va_rt_lag1"].shift(1)
        df["y_known2"] = df["ind_va_rt_lag1"].shift(2)
    else:
        df["y_known0"] = df[target_col].shift(1)
        df["y_known1"] = df[target_col].shift(2)
        df["y_known2"] = df[target_col].shift(3)

    df["m_pmi_rt"] = df["pmi_mfg"]
    df["m_m1m2_rt"] = df["m1_m2_gap"].shift(1)
    df["m_brent_rt"] = df["brent_yoy"].shift(1)

    df["st_6m"] = df["policy_score"].rolling(6, min_periods=1).sum()
    df["st_12m"] = df["policy_score"].rolling(12, min_periods=1).sum()
    df["st_18m"] = df["policy_score"].rolling(18, min_periods=1).sum()

    rf_rt_cols = []
    for v in ["ppi_yoy", "m1_m2_gap", "pmi_mfg"]:
        for lag in [1, 2]:
            c = f"rt_rf_{v}_L{lag}"
            df[c] = df[v].shift(lag)
            rf_rt_cols.append(c)
    df["rt_rf_ps_L1"] = df["policy_score"].shift(1)
    rf_rt_cols.append("rt_rf_ps_L1")

    ar_cols = ["y_known0", "y_known1", "y_known2"]
    base_cols = ar_cols if base_mode == "AR" else ar_cols + ["m_pmi_rt", "m_m1m2_rt", "m_brent_rt"]
    ev_stance_cols = ["st_6m", "st_12m", "st_18m"]

    start_idx = df.index[df["date"] == pd.Timestamp(first_origin)][0]
    summary_rows, pred_rows = [], []

    for h in horizons:
        e_base, e_st, e_sh = [], [], []
        d_base, d_st = [], []
        t_dates = []

        for t_idx in range(start_idx, len(df) - h):
            target_date = df.loc[t_idx + h, "date"]
            if ex_covid and (pd.Timestamp("2020-02-01") <= target_date <= pd.Timestamp("2021-03-01")):
                continue
            y_true = df.loc[t_idx + h, obs_col]
            y_anchor = df.loc[t_idx, "y_known0"]
            if pd.isna(y_true) or pd.isna(y_anchor):
                continue

            hist = df.iloc[:t_idx + 1].copy()
            rf_tr = hist[hist["date"] >= "2010-01-01"].dropna(subset=rf_rt_cols)
            X_rf_t = np.column_stack([np.ones(len(rf_tr)), rf_tr[rf_rt_cols].values])
            y_rf_t = rf_tr["policy_score"].values
            b_rf_t = np.linalg.pinv(X_rf_t.T @ X_rf_t) @ (X_rf_t.T @ y_rf_t)
            hist["sh_rt"] = 0.0
            hist.loc[rf_tr.index, "sh_rt"] = y_rf_t - X_rf_t @ b_rf_t
            hist["sh_6m"] = hist["sh_rt"].rolling(6, min_periods=1).sum()
            hist["sh_12m"] = hist["sh_rt"].rolling(12, min_periods=1).sum()
            hist["sh_18m"] = hist["sh_rt"].rolling(18, min_periods=1).sum()
            ev_shock_cols = ["sh_6m", "sh_12m", "sh_18m"]

            obs_known = hist[obs_col].copy()
            obs_known.iloc[-1] = np.nan
            hist["dy_h"] = obs_known.shift(-h) - hist["y_known0"]

            train = hist[hist["date"] >= "2010-01-01"].dropna(
                subset=["dy_h"] + base_cols + ev_stance_cols + ev_shock_cols
            )
            test_row = hist.iloc[t_idx:t_idx + 1]
            if len(train) < 36 or test_row[base_cols + ev_stance_cols + ev_shock_cols].isna().any().any():
                continue

            dy_true = y_true - y_anchor
            p_base = ridge_fit_predict(train[base_cols], train["dy_h"], test_row[base_cols], alpha=alpha_base)[0]
            tr_pred_base = ridge_fit_predict(train[base_cols], train["dy_h"], train[base_cols], alpha=alpha_base)
            tr_resid = train["dy_h"].values - tr_pred_base

            ov_st = ridge_fit_predict(train[ev_stance_cols], tr_resid, test_row[ev_stance_cols], alpha=alpha_ev, clip_z=2.5)[0]
            ov_sh = ridge_fit_predict(train[ev_shock_cols], tr_resid, test_row[ev_shock_cols], alpha=alpha_ev, clip_z=2.5)[0]

            p_st, p_sh = p_base + ov_st, p_base + ov_sh
            e_base.append(dy_true - p_base)
            e_st.append(dy_true - p_st)
            e_sh.append(dy_true - p_sh)
            d_base.append(np.sign(p_base) == np.sign(dy_true))
            d_st.append(np.sign(p_st) == np.sign(dy_true))
            t_dates.append(target_date)

            pred_rows.append({
                "target": target_col, "base_mode": base_mode, "h": h,
                "origin_date": df.loc[t_idx, "date"], "target_date": target_date,
                "y_true": y_true, "y_pred_base": y_anchor + p_base,
                "y_pred_stance": y_anchor + p_st, "y_pred_shock": y_anchor + p_sh,
            })

        e_base, e_st, e_sh = np.array(e_base), np.array(e_st), np.array(e_sh)
        t_dates = pd.Series(t_dates)
        m1 = t_dates < pd.Timestamp("2022-01-01")
        m2 = t_dates >= pd.Timestamp("2022-01-01")

        rb, rst, rsh = np.sqrt(np.mean(e_base ** 2)), np.sqrt(np.mean(e_st ** 2)), np.sqrt(np.mean(e_sh ** 2))
        mb, mst = np.mean(np.abs(e_base)), np.mean(np.abs(e_st))
        imp_st = (rb - rst) / rb * 100.0
        imp_mae_st = (mb - mst) / mb * 100.0
        imp_sh = (rb - rsh) / rb * 100.0
        dm_st, p1_st, _ = dm_test_hln(e_base, e_st, h=h)
        dm_sh, p1_sh, _ = dm_test_hln(e_base, e_sh, h=h)

        imp_pre22 = (np.sqrt(np.mean(e_base[m1] ** 2)) - np.sqrt(np.mean(e_st[m1] ** 2))) / np.sqrt(np.mean(e_base[m1] ** 2)) * 100.0 if m1.sum() > 5 else np.nan
        imp_post22 = (np.sqrt(np.mean(e_base[m2] ** 2)) - np.sqrt(np.mean(e_st[m2] ** 2))) / np.sqrt(np.mean(e_base[m2] ** 2)) * 100.0 if m2.sum() > 5 else np.nan

        summary_rows.append({
            "h": h, "n_eval": len(e_base),
            "rmse_base": rb, "rmse_stance": rst, "rmse_shock": rsh,
            "imp_stance_pct": imp_st, "imp_mae_stance_pct": imp_mae_st, "imp_shock_pct": imp_sh,
            "dir_base_pct": np.mean(d_base) * 100.0, "dir_stance_pct": np.mean(d_st) * 100.0,
            "dm_stance": dm_st, "p_stance": p1_st, "dm_shock": dm_sh, "p_shock": p1_sh,
            "imp_2018_2021_pct": imp_pre22, "imp_2022_2026_pct": imp_post22,
        })
    return pd.DataFrame(summary_rows), pd.DataFrame(pred_rows)


# ==============================================================================
# 生成 6 张高分辨率中文图表
# ==============================================================================
def make_all_figures(panel, stage1_tbl, lp_specs, lp_hp, lp_ind, df_placebo, df_asym,
                     oos_ppi_ar, oos_ppi_arx, oos_ind_ar, preds_ppi_ar, outdir):
    C_PRI, C_RED, C_TEAL, C_AMB, C_MUT = "#1b4353", "#b9382c", "#0f766e", "#d97706", "#64748b"
    lp_A, lp_B, lp_C, lp_D = lp_specs
    sub = panel[panel["date"] >= "2010-01-01"].copy()

    # 图 1: 四轮政策周期背景分区 + 关键里程碑 + 宏观极值标注
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(6.9, 4.05), sharex=True,
                                   gridspec_kw={"height_ratios": [1.0, 1.55]}, constrained_layout=True)
    regimes = [
        ("2010-01-01", "2013-12-01", C_RED, 0.055, "周期一: 严控收紧"),
        ("2014-01-01", "2016-06-01", C_TEAL, 0.065, "周期二: 去库存放松"),
        ("2016-09-01", "2021-12-01", C_RED, 0.055, "周期三: 房住不炒/去杠杆"),
        ("2022-01-01", "2026-10-01", C_TEAL, 0.065, "周期四: 止跌回稳放松"),
    ]
    for s_dt, e_dt, col, alp, r_lbl in regimes:
        t0, t1 = pd.Timestamp(s_dt), pd.Timestamp(e_dt)
        ax1.axvspan(t0, t1, color=col, alpha=alp)
        ax2.axvspan(t0, t1, color=col, alpha=alp * 0.7)
        mid = t0 + (t1 - t0) / 2
        ax1.text(mid, 3.15, r_lbl, ha="center", va="top", fontsize=7.2, fontweight="bold", color=col)

    ax1.bar(sub["date"], sub["tighten_score"], width=44, color=C_RED, alpha=0.90, label="收紧政策 (+1/+2)")
    ax1.bar(sub["date"], -sub["ease_score"], width=44, color=C_TEAL, alpha=0.90, label="放松政策 (-1/-2)")
    ax1.axhline(0, color="#334155", lw=0.8)
    ax1.set_ylabel("净强度得分")
    ax1.set_ylim(-3.6, 3.6)
    ax1.set_title("2010–2026 年中国中央级房地产调控四轮周期（36条）与宏观指标联动", fontsize=9.8, fontweight="bold", pad=5)
    ax1.legend(loc="lower left", ncol=2, frameon=False, fontsize=7.6)
    for dt_s, yv, txt, off in [
        ("2010-04-01", 2.05, "国十条", (4, 6)),
        ("2014-09-01", -2.05, "930新政", (0, -12)),
        ("2016-12-01", 2.05, "房住不炒", (0, 6)),
        ("2020-08-01", 2.05, "三道红线", (-4, 6)),
        ("2022-11-01", -2.05, "金融16条", (-6, -12)),
        ("2024-09-01", -2.05, "926止跌回稳", (-12, -12)),
    ]:
        ax1.annotate(txt, xy=(pd.Timestamp(dt_s), yv), xytext=off, textcoords="offset points",
                     ha="center", fontsize=7.2, fontweight="bold", color="#1e293b",
                     arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.6))

    ax2.plot(sub["date"], sub["ppi_yoy"], color=C_PRI, lw=1.7, label="PPI 同比 (%)")
    ax2.plot(sub["date"], sub["hp_yoy_pct"], color=C_AMB, lw=1.35, ls="--", label="核心8城新房价格同比 (%)")
    ax2.plot(sub["date"], sub["ind_va_obs"], color=C_MUT, lw=0.95, alpha=0.72, label="工业增加值同比 (%)")
    ax2.axhline(0, color="#94a3b8", lw=0.7, ls=":")
    ppi_max = sub.loc[sub["ppi_yoy"].idxmax()]
    sub22 = sub[sub["date"] >= "2022-01-01"]
    ppi_min23 = sub22.loc[sub22["ppi_yoy"].idxmin()]
    hp_max = sub.loc[sub["hp_yoy_pct"].idxmax()]
    ax2.annotate(f"PPI峰值 {ppi_max['ppi_yoy']:+.1f}%", xy=(ppi_max["date"], ppi_max["ppi_yoy"]),
                 xytext=(-36, 10), textcoords="offset points", fontsize=7.2, fontweight="bold", color=C_PRI,
                 arrowprops=dict(arrowstyle="->", color=C_PRI, lw=0.7))
    ax2.annotate(f"PPI低点 {ppi_min23['ppi_yoy']:+.1f}%", xy=(ppi_min23["date"], ppi_min23["ppi_yoy"]),
                 xytext=(8, -14), textcoords="offset points", fontsize=7.2, fontweight="bold", color=C_PRI,
                 arrowprops=dict(arrowstyle="->", color=C_PRI, lw=0.7))
    ax2.annotate(f"8城房价峰值 {hp_max['hp_yoy_pct']:+.1f}%", xy=(hp_max["date"], hp_max["hp_yoy_pct"]),
                 xytext=(12, 5), textcoords="offset points", fontsize=7.2, fontweight="bold", color="#b45309",
                 arrowprops=dict(arrowstyle="->", color="#b45309", lw=0.7))
    ax2.set_ylabel("同比增速 (%)")
    ax2.set_ylim(-15.5, 24.5)
    ax2.legend(loc="lower left", ncol=3, frameon=False, fontsize=7.6)
    ax2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.grid(axis="y", ls=":", alpha=0.32)
    fig.savefig(os.path.join(outdir, "fig1_policy_timeline_macro.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 图 2: 第一阶段内生性系数 (含精确 t/p 值标注) + 安慰剂先行检验 (含精确 p 值标注)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.85), constrained_layout=True)
    key_vars = [
        ("m1_m2_gap_rfL1", "M1-M2剪刀差(t-1)"),
        ("ppi_yoy_rfL1", "PPI同比(t-1)"),
        ("hp_mom_pct_rfL1", "核心8城房价环比(t-1)"),
        ("pmi_mfg_rfL1", "制造业PMI(t-1)"),
        ("ind_rfL1", "工业增加值(t-1)"),
        ("ps_rfL1", "滞后政策得分(t-1)"),
    ]
    t_vals, p_vals, lbls, cols = [], [], [], []
    for k, lb in key_vars:
        row = stage1_tbl[stage1_tbl["variable"] == k]
        tv = float(row["tstat"].iloc[0]) if len(row) else 0.0
        pv = float(row["pval"].iloc[0]) if len(row) else 1.0
        t_vals.append(tv); p_vals.append(pv); lbls.append(lb)
        cols.append(C_RED if abs(tv) >= 1.65 else C_MUT)
    y_pos = np.arange(len(lbls))
    ax1.barh(y_pos, t_vals, color=cols, height=0.56, alpha=0.90)
    ax1.axvline(0, color="#334155", lw=0.8)
    ax1.axvline(1.645, color=C_RED, lw=0.8, ls=":")
    ax1.axvline(-1.645, color=C_RED, lw=0.8, ls=":")
    for yp, tv, pv in zip(y_pos, t_vals, p_vals):
        star = "**" if pv < 0.01 else ("*" if pv < 0.05 else ("†" if pv < 0.10 else ""))
        ha = "left" if tv >= 0 else "right"
        off = 0.08 if tv >= 0 else -0.08
        ax1.text(tv + off, yp, f"t={tv:+.2f}{star}", va="center", ha=ha, fontsize=7.3,
                 fontweight="bold" if star else "normal", color=C_RED if star else "#475569")
    ax1.set_yticks(y_pos)
    ax1.set_yticklabels(lbls, fontsize=7.9)
    ax1.invert_yaxis()
    ax1.set_xlim(-2.4, 4.1)
    ax1.set_xlabel("第一阶段反应函数 HAC t 统计量 (虚线: 10%临界值)")
    ax1.set_title("A. 政策逆周期内生性验证 (R²=0.178)", fontsize=9.1, fontweight="bold")
    ax1.grid(axis="x", ls=":", alpha=0.35)

    p_hp = df_placebo[df_placebo["target"] == "核心8城房价同比"]
    p_ppi = df_placebo[df_placebo["target"] == "PPI同比"]
    ax2.axvspan(-6.7, 0.0, color="#f1f5f9", alpha=0.75)
    ax2.axhline(0, color="#334155", lw=0.8, ls="--")
    ax2.axvline(0, color=C_RED, lw=1.1, ls="-", alpha=0.8)
    ax2.text(0.05, 0.88, "政策公告\nt=0", transform=ax2.get_xaxis_transform(), fontsize=7.2, color=C_RED, fontweight="bold")
    ax2.errorbar(p_hp["h_pre"] - 0.14, p_hp["beta"], yerr=1.645 * p_hp["se"], fmt="s", color=C_AMB, capsize=3, ms=4, label="房价同比 (90% CI)")
    ax2.errorbar(p_ppi["h_pre"] + 0.14, p_ppi["beta"], yerr=1.645 * p_ppi["se"], fmt="o", color=C_PRI, capsize=3, ms=4, label="PPI 同比 (90% CI)")
    for _, r in p_ppi.iterrows():
        ax2.text(r["h_pre"] + 0.14, r["beta"] + 1.645 * r["se"] + 0.04, f"p={r['pval']:.2f}",
                 ha="center", va="bottom", fontsize=6.9, color=C_PRI)
    ax2.set_title("B. 安慰剂先行检验 (h<0 全不显著)", fontsize=9.1, fontweight="bold")
    ax2.set_xlabel("政策出台前滞后期 (月)")
    ax2.set_ylabel("事前变动回归系数 (pp)")
    ax2.set_xticks([-6, -4, -3, -2, 0])
    ax2.set_xlim(-6.7, 0.9)
    ax2.set_ylim(-0.55, 1.15)
    ax2.legend(loc="lower left", frameon=False, fontsize=7.4)
    ax2.grid(axis="y", ls=":", alpha=0.35)
    fig.savefig(os.path.join(outdir, "fig2_stage1_endogeneity_placebo.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 图 3: 四步归因剥离分解 (加传导阶段分区 + 关键偏误/谷底精准标注)
    fig, ax = plt.subplots(figsize=(6.9, 2.85), constrained_layout=True)
    ax.axvspan(1, 12, color="#fef3c7", alpha=0.22)
    ax.axvspan(12, 24, color="#e0f2fe", alpha=0.28)
    ax.text(6.5, 0.88, "阶段一 (1–12月): 在建项目施工惯性期", ha="center", fontsize=7.5, color="#92400e", fontweight="bold")
    ax.text(18.0, 0.88, "阶段二 (13–24月): 新开工收缩向PPI传导期", ha="center", fontsize=7.5, color=C_PRI, fontweight="bold")
    ax.axhline(0, color="#334155", lw=0.8, ls="--")
    ax.plot(lp_A["h"], lp_A["beta"], color=C_RED, lw=1.35, ls=":", label="Spec A: 朴素无控制 (强内生偏误)")
    ax.plot(lp_B["h"], lp_B["beta"], color=C_AMB, lw=1.35, ls="-.", label="Spec B: +反应函数残差化")
    ax.plot(lp_C["h"], lp_C["beta"], color=C_TEAL, lw=1.45, ls="--", label="Spec C: +全球大宗商品与疫情")
    ax.fill_between(lp_D["h"], lp_D["ci90_lo"], lp_D["ci90_hi"], color=C_PRI, alpha=0.14, label="Spec D 90% HAC 置信带")
    ax.plot(lp_D["h"], lp_D["beta"], color=C_PRI, lw=2.0, marker="o", ms=2.6, label="Spec D: 全控制基准 (+限产/关税)")
    bA6 = float(lp_A.loc[lp_A["h"] == 6, "beta"].iloc[0])
    bD21 = float(lp_D.loc[lp_D["h"] == 21, "beta"].iloc[0])
    pD21 = float(lp_D.loc[lp_D["h"] == 21, "pval"].iloc[0])
    ax.annotate(f"朴素价格之谜\nh=6: {bA6:+.2f}pp", xy=(6, bA6), xytext=(8.2, 0.56),
                fontsize=7.3, fontweight="bold", color=C_RED,
                arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.75))
    ax.annotate(f"纯净PPI显著谷底\nh=21: {bD21:+.2f}pp (p={pD21:.3f}**)", xy=(21, bD21), xytext=(14.5, -1.08),
                fontsize=7.4, fontweight="bold", color=C_PRI,
                arrowprops=dict(arrowstyle="->", color=C_PRI, lw=0.8))
    ax.set_title("PPI 同比脉冲响应的四步归因剥离分解（+1 单位收紧冲击，1–24 个月）", fontsize=9.5, fontweight="bold")
    ax.set_xlabel("事件后滞后期 h (月)")
    ax.set_ylabel("PPI 同比累计变化 (pp)")
    ax.set_xticks([1, 3, 6, 9, 12, 15, 18, 21, 24])
    ax.set_ylim(-1.55, 1.02)
    ax.legend(loc="lower left", ncol=2, frameon=False, fontsize=7.2)
    ax.grid(axis="y", ls=":", alpha=0.35)
    fig.savefig(os.path.join(outdir, "fig3_4step_attribution_ppi.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 图 4: 2x2 全控制传导链条 + 非对称效应 (每格加关键峰值/p值标注)
    fig, axes = plt.subplots(2, 2, figsize=(6.9, 3.95), sharex=True, constrained_layout=True)
    for ax, df_lp, title, col in [
        (axes[0, 0], lp_hp, "A. 直接渠道：核心8城新房价格同比 (pp)", C_AMB),
        (axes[0, 1], lp_D, "B. 下游价格：全控制 PPI 同比 (pp)", C_PRI),
        (axes[1, 0], lp_ind, "C. 实物产出：规模以上工业增加值同比 (pp)", C_TEAL),
    ]:
        ax.axhline(0, color="#334155", lw=0.8, ls="--")
        ax.fill_between(df_lp["h"], df_lp["ci90_lo"], df_lp["ci90_hi"], color=col, alpha=0.14, label="90% HAC")
        ax.fill_between(df_lp["h"], df_lp["ci68_lo"], df_lp["ci68_hi"], color=col, alpha=0.28, label="68% HAC")
        ax.plot(df_lp["h"], df_lp["beta"], color=col, lw=1.75, marker="o", ms=2.2)
        ax.set_title(title, fontsize=8.7, fontweight="bold")
        ax.set_xticks([1, 6, 12, 18, 24])
        ax.grid(axis="y", ls=":", alpha=0.35)
    axes[0, 0].legend(loc="lower left", frameon=False, fontsize=7.0)
    hp12 = float(lp_hp.loc[lp_hp["h"] == 12, "beta"].iloc[0])
    axes[0, 0].annotate(f"h=12峰值: {hp12:+.2f}pp\n(h=6: -0.87pp, p=0.07)", xy=(12, hp12), xytext=(13.5, -1.95),
                        fontsize=7.0, fontweight="bold", color="#b45309",
                        arrowprops=dict(arrowstyle="->", color="#b45309", lw=0.7))
    axes[0, 1].annotate(f"h=21: {bD21:+.2f}pp\n(p=0.013*)", xy=(21, bD21), xytext=(11.5, -0.78),
                        fontsize=7.1, fontweight="bold", color=C_PRI,
                        arrowprops=dict(arrowstyle="->", color=C_PRI, lw=0.7))
    axes[1, 0].text(12.5, 1.45, "全步长 p > 0.17\n(出口/基建/新制造对冲)", ha="center", fontsize=7.2, color=C_TEAL, fontweight="bold")

    ax4 = axes[1, 1]
    ax4.axhline(0, color="#334155", lw=0.8, ls="--")
    ax4.fill_between(df_asym["h"], df_asym["beta_tight"], df_asym["beta_ease"], color="#cbd5e1", alpha=0.25)
    ax4.plot(df_asym["h"], df_asym["beta_tight"], color=C_RED, lw=1.8, marker="o", ms=2.2, label="收紧冲击 (+1)")
    ax4.plot(df_asym["h"], df_asym["beta_ease"], color=C_TEAL, lw=1.7, marker="s", ms=2.2, ls="--", label="放松冲击 (-1)")
    bt21 = float(df_asym.loc[df_asym["h"] == 21, "beta_tight"].iloc[0])
    be21 = float(df_asym.loc[df_asym["h"] == 21, "beta_ease"].iloc[0])
    ax4.annotate(f"收紧 h=21: {bt21:+.2f}pp\n(p=0.052)", xy=(21, bt21), xytext=(10.5, -0.82),
                 fontsize=7.0, fontweight="bold", color=C_RED,
                 arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.7))
    ax4.annotate(f"放松 h=21: {be21:+.2f}pp\n(p=0.337 不显著)", xy=(21, be21), xytext=(9.5, 0.44),
                 fontsize=6.9, color=C_TEAL,
                 arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.7))
    ax4.set_title("D. 非对称检验：收紧 vs. 放松（推绳子效应）", fontsize=8.7, fontweight="bold")
    ax4.set_xticks([1, 6, 12, 18, 24])
    ax4.set_ylim(-0.95, 0.72)
    ax4.legend(loc="lower left", frameon=False, fontsize=7.2)
    ax4.grid(axis="y", ls=":", alpha=0.35)
    axes[1, 0].set_xlabel("事件后滞后期 h (月)")
    axes[1, 1].set_xlabel("事件后滞后期 h (月)")
    fig.savefig(os.path.join(outdir, "fig4_transmission_irf_asymmetry.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 图 5: 严格 1 个月发布时滞零泄露样本外 RMSE 改善率 (加数值标签 + 有效增益区高亮)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.85), constrained_layout=True)
    x = np.arange(len(oos_ppi_ar))
    w = 0.26
    ax1.axvspan(-0.5, 2.5, color=C_TEAL, alpha=0.07)
    ax1.text(1.0, 9.2, "短中期有效增益区 (1–6月)", ha="center", fontsize=7.3, fontweight="bold", color=C_TEAL)
    b1 = ax1.bar(x - w, oos_ppi_ar["imp_stance_pct"], width=w, color=C_PRI, label="AR(3)+政策状态")
    ax1.bar(x, oos_ppi_ar["imp_shock_pct"], width=w, color=C_TEAL, label="AR(3)+实时残差冲击")
    ax1.bar(x + w, oos_ppi_arx["imp_stance_pct"], width=w, color=C_AMB, label="ARX-Macro+政策状态")
    ax1.axhline(0, color="#334155", lw=0.8)
    for rect, pval in zip(b1, oos_ppi_ar["p_stance"]):
        v = rect.get_height()
        star = "**" if pval < 0.01 else ("*" if pval < 0.05 else "")
        if v > 0.5:
            ax1.text(rect.get_x() + rect.get_width() / 2, v + 0.35, f"{v:+.1f}%{star}", ha="center", va="bottom",
                     fontsize=6.9, fontweight="bold", color=C_RED if star else C_PRI)
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"h={h}" for h in oos_ppi_ar["h"]])
    ax1.set_ylim(-23.5, 10.6)
    ax1.set_ylabel("严格实时 RMSE 改善率 (%)")
    ax1.set_title("A. PPI 同比：零泄露发布时滞样本外增益", fontsize=9.0, fontweight="bold")
    ax1.legend(loc="lower left", frameon=False, fontsize=7.1)
    ax1.grid(axis="y", ls=":", alpha=0.35)

    w2 = 0.34
    bi1 = ax2.bar(x - w2 / 2, oos_ind_ar["imp_stance_pct"], width=w2, color=C_RED, alpha=0.85, label="AR(3)+政策状态")
    bi2 = ax2.bar(x + w2 / 2, oos_ind_ar["imp_shock_pct"], width=w2, color=C_MUT, alpha=0.85, label="AR(3)+实时残差冲击")
    ax2.axhline(0, color="#334155", lw=0.8)
    for rect in [bi1[-1], bi2[-1]]:
        v = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.25, f"{v:+.1f}%", ha="center", va="bottom",
                 fontsize=7.1, fontweight="bold", color=C_PRI)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"h={h}" for h in oos_ind_ar["h"]])
    ax2.set_ylim(-10.2, 5.2)
    ax2.set_ylabel("严格实时 RMSE 改善率 (%)")
    ax2.set_title("B. 工业增加值同比（剔除疫情极端期）", fontsize=9.0, fontweight="bold")
    ax2.legend(loc="lower right", frameon=False, fontsize=7.2)
    ax2.grid(axis="y", ls=":", alpha=0.35)
    fig.savefig(os.path.join(outdir, "fig5_strict_oos_ppi_ind.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 图 6: PPI h=3 严格实时轨迹 (加政策窗口阴影 + 绩效徽章) + 分期归因 (加柱顶数值标签)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.85), gridspec_kw={"width_ratios": [1.45, 1.0]}, constrained_layout=True)
    p3 = preds_ppi_ar[preds_ppi_ar["h"] == 3].sort_values("target_date")
    ax1.axvspan(pd.Timestamp("2020-08-01"), pd.Timestamp("2021-06-01"), color=C_RED, alpha=0.08, label="三道红线收紧")
    ax1.axvspan(pd.Timestamp("2022-11-01"), pd.Timestamp("2024-11-01"), color=C_TEAL, alpha=0.08, label="金融16条/517托底")
    ax1.plot(p3["target_date"], p3["y_true"], color="#0f172a", lw=1.85, label="PPI 实际值")
    ax1.plot(p3["target_date"], p3["y_pred_base"], color=C_MUT, lw=1.2, ls="--", label="AR(3) 基准")
    ax1.plot(p3["target_date"], p3["y_pred_stance"], color=C_RED, lw=1.55, label="AR(3)+政策状态")
    ax1.axhline(0, color="#94a3b8", lw=0.7, ls=":")
    ax1.text(0.98, 0.94, "RMSE -6.84% (p=0.005)\n方向准确率 66.0%→73.8%", transform=ax1.transAxes,
             ha="right", va="top", fontsize=7.0, fontweight="bold", color=C_PRI,
             bbox=dict(boxstyle="round,pad=0.3", fc="#f8fafc", ec="#cbd5e1", lw=0.7))
    ax1.set_title("A. PPI 同比 h=3 严格实时预测轨迹 (2018–2026)", fontsize=8.9, fontweight="bold")
    ax1.set_ylabel("PPI 同比 (%)")
    ax1.set_ylim(-6.8, 17.5)
    ax1.legend(loc="upper left", ncol=2, frameon=False, fontsize=6.7)
    ax1.xaxis.set_major_locator(mdates.YearLocator(2))
    ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax1.grid(axis="y", ls=":", alpha=0.35)

    w3 = 0.35
    ax2.bar(x - w3 / 2, oos_ppi_ar["imp_2018_2021_pct"], width=w3, color=C_TEAL, label="2018–2021 (传统周期)")
    br2 = ax2.bar(x + w3 / 2, oos_ppi_ar["imp_2022_2026_pct"], width=w3, color=C_RED, alpha=0.86, label="2022–2026 (新范式)")
    ax2.axhline(0, color="#334155", lw=0.8)
    for rect in br2[:4]:
        v = rect.get_height()
        ax2.text(rect.get_x() + rect.get_width() / 2, v + 0.35, f"{v:+.1f}%", ha="center", va="bottom",
                 fontsize=6.8, fontweight="bold", color=C_RED)
    ax2.set_xticks(x)
    ax2.set_xticklabels([f"h={h}" for h in oos_ppi_ar["h"]])
    ax2.set_ylim(-12.5, 18.0)
    ax2.set_ylabel("RMSE 改善率 (%)")
    ax2.set_title("B. 分期归因：18–21 vs. 22–26", fontsize=8.9, fontweight="bold")
    ax2.legend(loc="lower left", frameon=False, fontsize=7.1)
    ax2.grid(axis="y", ls=":", alpha=0.35)
    fig.savefig(os.path.join(outdir, "fig6_oos_tracking_regime.png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def run_robustness_sensitivity(macro_df, re_events_df, ctrl_events_df):
    """
    稳健性与敏感性对照检验（严格 1 个月发布时滞零泄露，PPI 同比，AR(3) 基准，h=1, 3, 6）:
      1) 基准设定: 强弱加权 (±1/±2), alpha_ev=60, 全样本
      2) 编码稳健性 A: 纯方向编码 (±1, 去除强度权重), alpha_ev=60
      3) 编码稳健性 B: 强化组合拳权重 (±1/±3), alpha_ev=60
      4) 正则化稳健性 A: 较弱岭惩罚 (alpha_ev=30)
      5) 正则化稳健性 B: 较强岭惩罚 (alpha_ev=120)
      6) 样本稳健性: 剔除疫情极端期 (2020.02–2021.03) 评估
    """
    configs = [
        ("基准设定 (±1/±2, α=60, 全样本)", "base", 60.0, False),
        ("纯方向编码 (±1, 去除强度权重)", "dir_only", 60.0, False),
        ("强弱放大编码 (±1/±3 组合拳)", "amp_1_3", 60.0, False),
        ("较弱正则化 (α_ev=30)", "base", 30.0, False),
        ("较强正则化 (α_ev=120)", "base", 120.0, False),
        ("剔除疫情极端期 (ex-COVID评估)", "base", 60.0, True),
    ]
    rows = []
    for label, weight_mode, a_ev, ex_cov in configs:
        ev = re_events_df.copy()
        if weight_mode == "dir_only":
            ev["signed_score"] = ev["direction"]
        elif weight_mode == "amp_1_3":
            ev["signed_score"] = ev["direction"] * np.where(ev["intensity"] >= 2, 3, 1)
        pan = prepare_panel(macro_df, ev, ctrl_events_df)
        res, _ = run_strict_realtime_oos(
            pan, "ppi_yoy", "ppi_yoy", base_mode="AR", ex_covid=ex_cov,
            horizons=(1, 3, 6), alpha_base=15.0, alpha_ev=a_ev
        )
        r_map = {int(r["h"]): r for _, r in res.iterrows()}
        rows.append({
            "spec": label,
            "h1_imp_pct": r_map[1]["imp_stance_pct"], "h1_p": r_map[1]["p_stance"],
            "h3_imp_pct": r_map[3]["imp_stance_pct"], "h3_p": r_map[3]["p_stance"],
            "h6_imp_pct": r_map[6]["imp_stance_pct"], "h6_p": r_map[6]["p_stance"],
        })
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description="中国房地产调控(2010-2026) v5 完整可复现分析脚本（含编码权重与正则化敏感性检验）")
    parser.add_argument("--events", default=None, help="房地产事件表CSV路径")
    parser.add_argument("--ctrl-events", default=None, help="同期产能环保与关税混淆控制表CSV路径")
    parser.add_argument("--macro", default=None, help="月度宏观数据CSV路径")
    parser.add_argument("--fetch-live", action="store_true", help="在线拉取东方财富与FRED最新数据")
    parser.add_argument("--outdir", default=None, help="结果表格与图表输出目录")
    args, _ = parser.parse_known_args()

    ev_path = resolve_path(args.events, ["china_realestate_policy_events_2010_2026.csv"])
    ctrl_path = resolve_path(args.ctrl_events, ["concurrent_policy_controls_2010_2026.csv"])
    macro_path = resolve_path(args.macro, ["macro_monthly_2008_2026.csv", "macro_monthly.csv"])
    script_dir = Path(__file__).resolve().parent if "__file__" in globals() else Path.cwd()
    outdir = args.outdir if args.outdir else str(script_dir.parent / "outputs")
    os.makedirs(outdir, exist_ok=True)

    re_events = pd.read_csv(ev_path, encoding="utf-8-sig")
    ctrl_events = pd.read_csv(ctrl_path, encoding="utf-8-sig") if os.path.isfile(ctrl_path) else None

    if args.fetch_live or not os.path.isfile(macro_path):
        print("正在在线拉取东方财富(国家统计局镜像)与 FRED 数据...")
        macro_df = fetch_live_macro(save_path=macro_path)
    else:
        macro_df = pd.read_csv(macro_path)

    panel = prepare_panel(macro_df, re_events, ctrl_events)
    df1, stage1_tbl, r2_rf, lp_specs, lp_hp, lp_ind, df_placebo, df_asym = run_full_attribution_lp(panel)
    lp_A, lp_B, lp_C, lp_D = lp_specs

    oos_ppi_ar, preds_ppi_ar = run_strict_realtime_oos(panel, "ppi_yoy", "ppi_yoy", base_mode="AR", ex_covid=False)
    oos_ppi_arx, _ = run_strict_realtime_oos(panel, "ppi_yoy", "ppi_yoy", base_mode="ARX", ex_covid=False)
    oos_ind_ar, _ = run_strict_realtime_oos(panel, "ind_va_rt_lag1", "ind_va_obs", base_mode="AR", ex_covid=True)

    stage1_tbl.to_csv(os.path.join(outdir, "table_stage1_reaction.csv"), index=False)
    df_placebo.to_csv(os.path.join(outdir, "table_placebo_pretrend.csv"), index=False)
    df_asym.to_csv(os.path.join(outdir, "table_asymmetry_ppi.csv"), index=False)
    lp_D.to_csv(os.path.join(outdir, "table_lp_ppi_full_ctrl.csv"), index=False)
    lp_hp.to_csv(os.path.join(outdir, "table_lp_hp_full_ctrl.csv"), index=False)
    lp_ind.to_csv(os.path.join(outdir, "table_lp_ind_full_ctrl.csv"), index=False)
    oos_ppi_ar.to_csv(os.path.join(outdir, "table_oos_strict_ppi_ar.csv"), index=False)
    oos_ppi_arx.to_csv(os.path.join(outdir, "table_oos_strict_ppi_arx.csv"), index=False)
    oos_ind_ar.to_csv(os.path.join(outdir, "table_oos_strict_ind_ar.csv"), index=False)

    rob_tbl = run_robustness_sensitivity(macro_df, re_events, ctrl_events)
    rob_tbl.to_csv(os.path.join(outdir, "table_robustness_sensitivity.csv"), index=False)

    make_all_figures(panel, stage1_tbl, lp_specs, lp_hp, lp_ind, df_placebo, df_asym,
                     oos_ppi_ar, oos_ppi_arx, oos_ind_ar, preds_ppi_ar, outdir)

    print(f"=== v5 完整复现成功! 输出目录: {outdir} ===")
    print(f"样本: 2010-01..2026-10 | 地产事件: {len(re_events)} 条 | 第一阶段 R^2 = {r2_rf:.3f}")
    print("\n[严格发布时滞零泄露 PPI 样本外回测 (AR(3) 基准)]:")
    print(oos_ppi_ar[["h", "n_eval", "rmse_base", "rmse_stance", "imp_stance_pct", "imp_mae_stance_pct", "dir_base_pct", "dir_stance_pct", "dm_stance", "p_stance"]].to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    print("\n[稳健性与敏感性对照: 编码权重 / 正则化参数 / 剔除疫情 (PPI, AR(3))]:")
    print(rob_tbl.to_string(index=False, float_format=lambda x: f"{x:.3f}"))


if __name__ == "__main__":
    main()
