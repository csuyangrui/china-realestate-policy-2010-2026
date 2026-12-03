"""第一阶段政策反应函数（含全样本 LP 识别与实时滚动窗 OOS 政策意外 eps）。"""
import numpy as np
import pandas as pd
from scipy import stats

def ridge_fit_predict(X_tr, y_tr, X_te, alpha=5.0):
    mu = np.mean(X_tr, axis=0)
    sd = np.std(X_tr, axis=0)
    sd = np.where(sd < 1e-12, 1.0, sd)
    Z_tr, Z_te = (X_tr - mu) / sd, (X_te - mu) / sd
    y_mu = float(np.mean(y_tr))
    yc = y_tr - y_mu
    coef = np.linalg.solve(Z_tr.T @ Z_tr + float(alpha) * np.eye(Z_tr.shape[1]), Z_tr.T @ yc)
    return y_mu + Z_tr @ coef, float((y_mu + Z_te @ coef)[0])

def ols_hac_calendar(y_series, X_df, cal_months, maxlags=4):
    y = np.asarray(y_series, dtype=float)
    X_full = X_df.copy()
    X_full.insert(0, "const", 1.0)
    cols = list(X_full.columns)
    X = X_full.values.astype(float)
    cm = np.asarray(cal_months, dtype=int)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ (X.T @ y)
    resid = y - X @ beta
    U = X * resid[:, None]
    L = max(0, int(maxlags))
    S = U.T @ U
    if L > 0:
        diff = cm[:, None] - cm[None, :]
        for lag in range(1, L + 1):
            w = 1.0 - lag / (L + 1.0)
            ii, jj = np.where(diff == lag)
            if len(ii) > 0:
                G = U[ii].T @ U[jj]
                S = S + w * (G + G.T)
    cov = (n / max(n - k, 1)) * (XtX_inv @ S @ XtX_inv)
    se = np.sqrt(np.maximum(np.diag(cov), 1e-18))
    tvals = beta / se
    pvals = 2.0 * (1.0 - stats.t.cdf(np.abs(tvals), df=max(n - k, 1)))
    tss = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - np.sum(resid ** 2) / tss if tss > 0 else 0.0
    class _Res:
        pass
    r = _Res()
    r.params, r.bse = pd.Series(beta, index=cols), pd.Series(se, index=cols)
    r.tvalues, r.pvalues = pd.Series(tvals, index=cols), pd.Series(pvals, index=cols)
    r.resid, r.rsquared, r.nobs = pd.Series(resid, index=X_df.index), float(r2), int(n)
    r._cov = pd.DataFrame(cov, index=cols, columns=cols)
    r.cov_params = lambda: r._cov
    return r

STAGE1_X_BASE = [
    "snap1_hp_yoy_l0", "snap1_hp_mom_l0", "snap1_sales_l0",
    "snap1_ppi_l0", "snap1_ind_l0", "snap1_m1_m2_l0", "snap1_pmi_l0",
    "snap1_export_yoy_l0", "snap1_comm_yoy_l0",
    "snap2_ppi_l0", "snap2_m1_m2_l0", "snap2_hp_mom_l0",
]

def fit_stage1(panel: pd.DataFrame, score_col: str = "re_score_main", analysis_start: str = "2010-01-01", analysis_end: str = "2026-10-01"):
    df = panel.copy()
    df[f"{score_col}_l1"] = df[score_col].shift(1)
    df[f"{score_col}_l2"] = df[score_col].shift(2)
    x_cols = STAGE1_X_BASE + [f"{score_col}_l1", f"{score_col}_l2"]
    valid = df[(df["date"] >= analysis_start) & (df["date"] <= analysis_end)].dropna(subset=[score_col] + x_cols).copy()
    res = ols_hac_calendar(valid[score_col], valid[x_cols], valid["cal_m"].values, maxlags=4)
    eps = pd.Series(np.nan, index=panel.index)
    eps.loc[valid.index] = res.resid.values
    tbl = pd.DataFrame({
        "variable": res.params.index, "coef": res.params.values,
        "se_hac": res.bse.values, "t_stat": res.tvalues.values, "pval": res.pvalues.values,
    })
    return eps, res.rsquared, int(res.nobs), tbl

def compute_realtime_stage1_eps(panel: pd.DataFrame, score_col: str = "re_score_main", alpha_s1: float = 10.0) -> pd.Series:
    """
    严格零泄露滚动实时政策意外 eps_rt[t]：
    对每个月 t，仅使用截止 t-1 月的样本估计第一阶段反应函数（岭回归防小样本奇异），
    计算当月得分的实时意外残差 S_t - E_{t-1}[S_t]。
    """
    df = panel.copy().reset_index(drop=True)
    df["s_l1"] = df[score_col].shift(1)
    df["s_l2"] = df[score_col].shift(2)
    x_cols = ["snap1_ppi_l0", "snap1_ind_l0", "snap1_m1_m2_l0", "snap1_pmi_l0", "snap1_brent_yoy_l0", "s_l1", "s_l2"]
    eps_rt = np.full(len(df), np.nan)
    for i in range(len(df)):
        if df.loc[i, "date"] < pd.Timestamp("2012-01-01"):
            continue
        if df.loc[i, x_cols].isna().any():
            continue
        tr = df.iloc[:i].dropna(subset=[score_col] + x_cols)
        tr = tr[tr["date"] >= pd.Timestamp("2010-01-01")]
        if len(tr) < 24:
            eps_rt[i] = float(df.loc[i, score_col])
            continue
        _, pred_s = ridge_fit_predict(
            tr[x_cols].values.astype(float), tr[score_col].values.astype(float),
            df.loc[i, x_cols].values.astype(float).reshape(1, -1), alpha=alpha_s1
        )
        eps_rt[i] = float(df.loc[i, score_col]) - pred_s
    return pd.Series(eps_rt, index=panel.index)
