"""严格两层截止日期零泄露样本外回测：双编码（原始得分 vs 实时政策意外eps）、三基准（AR/ARX/本月不动RW）与Clark–West检验。"""
import numpy as np
import pandas as pd
from scipy import stats
from .stage1 import ridge_fit_predict

def clark_west_calendar(e_base, e_alt, y_hat_base, y_hat_alt, cal_months, h):
    """
    Clark & West (2007) 嵌套模型 MSPE-adjusted 检验（采用实际日历月间距 HAC 方差）：
    f_t = e_base^2 - [e_alt^2 - (y_hat_base - y_hat_alt)^2]，单边 H1: 扩展模型优于嵌套基准 (E[f_t] > 0)。
    """
    eb = np.asarray(e_base, dtype=float)
    ea = np.asarray(e_alt, dtype=float)
    adj = (np.asarray(y_hat_base, dtype=float) - np.asarray(y_hat_alt, dtype=float)) ** 2
    f = eb ** 2 - (ea ** 2 - adj)
    cm = np.asarray(cal_months, dtype=int)
    n = len(f)
    if n < 8:
        return np.nan, np.nan
    f_mean = float(np.mean(f))
    fc = f - f_mean
    L = max(1, h - 1)
    s_tot = float(np.sum(fc ** 2))
    diff = cm[:, None] - cm[None, :]
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        ii, jj = np.where(diff == lag)
        if len(ii) > 0:
            s_tot += 2.0 * w * float(np.sum(fc[ii] * fc[jj]))
    var_f = max(s_tot / max(n - 1, 1), 1e-12)
    cw_stat = f_mean / np.sqrt(var_f / n)
    pval_one = float(1.0 - stats.norm.cdf(cw_stat))
    return float(cw_stat), pval_one

def block_bootstrap_calendar(e_base, e_alt, cal_months, block_len, n_boot=2000, seed=42):
    lb, la = np.asarray(e_base, dtype=float) ** 2, np.asarray(e_alt, dtype=float) ** 2
    cm = np.asarray(cal_months, dtype=int)
    if len(lb) < 8:
        return np.nan, np.nan
    m_min, m_max = int(cm.min()), int(cm.max())
    grid_len = m_max - m_min + 1
    gb, ga = np.full(grid_len, np.nan), np.full(grid_len, np.nan)
    gb[cm - m_min], ga[cm - m_min] = lb, la
    rng = np.random.default_rng(seed)
    b = max(1, min(int(block_len), grid_len))
    n_blocks = int(np.ceil(grid_len / b))
    imps = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        starts = rng.integers(0, grid_len, size=n_blocks)
        idx = np.concatenate([(s + np.arange(b)) % grid_len for s in starts])[:grid_len]
        vb, va = gb[idx], ga[idx]
        ok = ~np.isnan(vb)
        if np.sum(ok) < 5:
            imps[i] = np.nan
            continue
        rb, ra = np.sqrt(np.mean(vb[ok])), np.sqrt(np.mean(va[ok]))
        imps[i] = (rb - ra) / rb * 100.0 if rb > 0 else 0.0
    imps = imps[~np.isnan(imps)]
    if len(imps) < 50:
        return np.nan, np.nan
    lo, hi = np.percentile(imps, [5.0, 95.0])
    return float(lo), float(hi)

def build_realtime_feature_table(panel: pd.DataFrame, ev_df: pd.DataFrame, snap_df: pd.DataFrame,
                                 eps_rt_series: pd.Series = None, score_mode: str = "main"):
    ev = ev_df.copy()
    if score_mode == "main":
        ev = ev[ev["in_main_spec"] == 1].copy()
        ev["use_score"] = ev["signed_score"].astype(float)
    elif score_mode == "wide":
        ev["use_score"] = ev["signed_score"].astype(float)
    elif score_mode == "dir":
        ev = ev[ev["in_main_spec"] == 1].copy()
        ev["use_score"] = ev["direction"].astype(float)
    else:
        raise ValueError(score_mode)
    ev["pub_dt"] = pd.to_datetime(ev["public_date"])

    rt = snap_df.copy()
    rt["ym"] = panel["ym"].values
    rt["cal_m"] = panel["cal_m"].values
    rt["origin_date"] = panel["origin_date"].values

    s6, s12, s18, last_pub = [], [], [], []
    for od_str in rt["origin_date"]:
        od_dt = pd.Timestamp(od_str)
        vis = ev[ev["pub_dt"] <= od_dt]
        s6.append(float(vis[vis["pub_dt"] > (od_dt - pd.DateOffset(months=6))]["use_score"].sum()))
        s12.append(float(vis[vis["pub_dt"] > (od_dt - pd.DateOffset(months=12))]["use_score"].sum()))
        s18.append(float(vis[vis["pub_dt"] > (od_dt - pd.DateOffset(months=18))]["use_score"].sum()))
        last_pub.append(str(vis["public_date"].max()) if len(vis) > 0 else None)
    rt["s_6m"], rt["s_12m"], rt["s_18m"], rt["ev_last_pub"] = s6, s12, s18, last_pub

    # 实时滚动政策意外 eps 的 6/12/18 个月累计特征（零泄露）
    if eps_rt_series is not None:
        e_vals = pd.Series(eps_rt_series.values).fillna(0.0)
        rt["e_6m"] = e_vals.rolling(6, min_periods=1).sum().values
        rt["e_12m"] = e_vals.rolling(12, min_periods=1).sum().values
        rt["e_18m"] = e_vals.rolling(18, min_periods=1).sum().values
    return rt

def run_strict_oos(rt_df: pd.DataFrame, label_lookup: dict, cfg: dict,
                   target_series: str = "ppi_yoy", base_type: str = "AR",
                   policy_feat_type: str = "score", horizons=None,
                   ex_covid_eval: bool = False, audit_horizons=(1, 3, 6, 12, 18, 24)):
    if horizons is None:
        horizons = cfg["model"]["horizons"]
    rt = rt_df.copy().reset_index(drop=True)
    pfx = {"ppi_yoy": "ppi", "ind_va_yoy": "ind", "sales_yoy": "sales"}[target_series]
    l0, l1, l2 = f"{pfx}_l0", f"{pfx}_l1", f"{pfx}_l2"
    base_feats = [l0, l1, l2] if base_type == "AR" else [l0, l1, l2, "pmi_l0", "m1_m2_l0", "brent_yoy_l0"]
    ev_feats = ["s_6m", "s_12m", "s_18m"] if policy_feat_type == "score" else ["e_6m", "e_12m", "e_18m"]
    lbl_map = label_lookup[target_series]
    alpha_b, alpha_e = float(cfg["model"]["ridge_alpha_base"]), float(cfg["model"]["ridge_alpha_event"])
    min_tr = int(cfg["model"]["min_train_rows"])
    n_boot, seed0 = int(cfg["model"]["bootstrap_resamples"]), int(cfg["model"]["bootstrap_seed"])

    summary_rows, audit_rows, preds_by_h = [], [], {}
    for h in horizons:
        t_yms = (pd.to_datetime(rt["ym"] + "-01") + pd.DateOffset(months=h)).dt.strftime("%Y-%m")
        rt["target_ym"] = t_yms
        rt["target_val"] = rt["target_ym"].map(lambda m: lbl_map[m][0] if m in lbl_map else np.nan)
        rt["target_avail"] = rt["target_ym"].map(lambda m: lbl_map[m][1] if m in lbl_map else None)
        rt["y_delta"] = rt["target_val"] - rt[l0]

        eval_mask = (rt["ym"] >= cfg["sample"]["eval_start"]) & (rt["ym"] <= cfg["sample"]["eval_end"]) & rt["target_val"].notna()
        if ex_covid_eval:
            eval_mask &= ~rt["target_ym"].between(cfg["sample"]["covid_start"], cfg["sample"]["covid_end"])

        rec_list = []
        for idx in rt[eval_mask].index.tolist():
            row_t = rt.loc[idx]
            od = row_t["origin_date"]
            if row_t[base_feats + ev_feats].isna().any():
                continue
            for avc in ["ppi_avail", "ind_avail", "sales_avail", "pmi_avail", "m1_avail", "brent_avail"]:
                if pd.notna(row_t[avc]):
                    assert str(row_t[avc]) <= str(od), f"Input leakage! {avc}={row_t[avc]} > {od}"
            if pd.notna(row_t["ev_last_pub"]):
                assert str(row_t["ev_last_pub"]) <= str(od), f"Policy leakage! {row_t['ev_last_pub']} > {od}"

            tr = rt[
                (rt["ym"] >= "2010-01") & (rt["origin_date"] < od)
                & rt["target_avail"].notna() & (rt["target_avail"] <= od)
            ].dropna(subset=["y_delta"] + base_feats + ev_feats)
            if len(tr) < min_tr:
                continue
            last_tr_av = str(tr["target_avail"].max())
            assert last_tr_av <= str(od), f"Label leakage! {last_tr_av} > {od}"

            y_tr = tr["y_delta"].values.astype(float)
            pred_tr_b, pred_d_base = ridge_fit_predict(
                tr[base_feats].values.astype(float), y_tr,
                row_t[base_feats].values.astype(float).reshape(1, -1), alpha=alpha_b
            )
            resid_tr = y_tr - pred_tr_b
            _, pred_d_ov = ridge_fit_predict(
                tr[ev_feats].values.astype(float), resid_tr,
                row_t[ev_feats].values.astype(float).reshape(1, -1), alpha=alpha_e
            )
            y0, y_true = float(row_t[l0]), float(row_t["target_val"])
            yp_b, yp_e = y0 + pred_d_base, y0 + pred_d_base + pred_d_ov

            rec_list.append({
                "origin_month": row_t["ym"], "cal_m": int(row_t["cal_m"]), "origin_date": od,
                "target_month": row_t["target_ym"], "horizon": h, "n_train": int(len(tr)),
                "last_train_label_avail": last_tr_av, "last_policy_pub": row_t["ev_last_pub"],
                "y_rw": y0, "y_true": y_true, "y_pred_base": yp_b, "y_pred_event": yp_e,
                "err_rw": y_true - y0, "err_base": y_true - yp_b, "err_event": y_true - yp_e,
            })
            if h in audit_horizons:
                audit_rows.append({
                    "target_series": target_series, "base_model": base_type, "policy_feat": policy_feat_type,
                    "horizon": h, "origin_month": row_t["ym"], "origin_date": od, "target_month": row_t["target_ym"],
                    "ppi_ref": row_t["ppi_ref"], "ppi_avail": row_t["ppi_avail"],
                    "sales_ref": row_t["sales_ref"], "sales_avail": row_t["sales_avail"],
                    "ind_ref": row_t["ind_ref"], "ind_avail": row_t["ind_avail"],
                    "pmi_ref": row_t["pmi_ref"], "pmi_avail": row_t["pmi_avail"], "pmi_val": row_t["pmi_l0"],
                    "brent_ref": row_t["brent_ref"], "brent_avail": row_t["brent_avail"],
                    "last_policy_pub": row_t["ev_last_pub"], "last_train_label_avail": last_tr_av,
                    "n_train": int(len(tr)), "y_rw": round(y0, 4),
                    "y_pred_base": round(yp_b, 4), "y_pred_event": round(yp_e, 4), "y_true": round(y_true, 4),
                })

        pdf = pd.DataFrame(rec_list)
        preds_by_h[h] = pdf
        n_eval = int(len(pdf))
        rmse_rw = float(np.sqrt(np.mean(pdf["err_rw"] ** 2)))
        rmse_b = float(np.sqrt(np.mean(pdf["err_base"] ** 2)))
        rmse_e = float(np.sqrt(np.mean(pdf["err_event"] ** 2)))
        mae_b = float(np.mean(np.abs(pdf["err_base"])))
        mae_e = float(np.mean(np.abs(pdf["err_event"])))
        imp_rmse = (rmse_b - rmse_e) / rmse_b * 100.0
        imp_vs_rw = (rmse_rw - rmse_e) / rmse_rw * 100.0
        imp_mae = (mae_b - mae_e) / mae_b * 100.0
        cw_s, cw_p = clark_west_calendar(pdf["err_base"], pdf["err_event"], pdf["y_pred_base"], pdf["y_pred_event"], pdf["cal_m"], h)
        blk = max(6, h)
        ci_lo, ci_hi = block_bootstrap_calendar(pdf["err_base"], pdf["err_event"], pdf["cal_m"], block_len=blk, n_boot=n_boot, seed=seed0 + h)

        p1, p2 = pdf[pdf["origin_month"] <= "2021-12"], pdf[pdf["origin_month"] >= "2022-01"]
        i18 = (np.sqrt(np.mean(p1["err_base"] ** 2)) - np.sqrt(np.mean(p1["err_event"] ** 2))) / np.sqrt(np.mean(p1["err_base"] ** 2)) * 100.0 if len(p1) > 4 else np.nan
        i22 = (np.sqrt(np.mean(p2["err_base"] ** 2)) - np.sqrt(np.mean(p2["err_event"] ** 2))) / np.sqrt(np.mean(p2["err_base"] ** 2)) * 100.0 if len(p2) > 4 else np.nan

        summary_rows.append({
            "h": h, "n_origins": n_eval,
            "rmse_rw": round(rmse_rw, 4), "rmse_base": round(rmse_b, 4), "rmse_event": round(rmse_e, 4),
            "imp_rmse_pct": round(imp_rmse, 3), "imp_vs_rw_pct": round(imp_vs_rw, 3),
            "boot_block_len": blk, "boot_ci90_lo": round(ci_lo, 3), "boot_ci90_hi": round(ci_hi, 3),
            "mae_base": round(mae_b, 4), "mae_event": round(mae_e, 4), "imp_mae_pct": round(imp_mae, 3),
            "cw_stat": round(cw_s, 3), "cw_p": round(cw_p, 4),
            "imp_18_21_pct": round(float(i18), 3) if pd.notna(i18) else np.nan,
            "imp_22_26_pct": round(float(i22), 3) if pd.notna(i22) else np.nan,
        })
    return pd.DataFrame(summary_rows), preds_by_h, pd.DataFrame(audit_rows)
