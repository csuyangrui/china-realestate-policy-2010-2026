"""事件推动量分解（动态 +1/+2 推动量与“政策类型 × 宏观周期”叠加分解合表）。"""
import numpy as np
import pandas as pd
from .events import classify_policy_type

def compute_event_push_tables(ev_df, lp_sales, lp_ind, lp_ppi, preds_ppi_ar, preds_ppi_arx, preds_sales_arx, preds_ind_ar):
    mag_rows = []
    for label, d_lp in [("全国商品房销售额当月同比", lp_sales), ("规模以上工业增加值同比", lp_ind), ("PPI 同比", lp_ppi)]:
        mc, md = d_lp["C_main"], d_lp["D_expost"]
        for h in [1, 3, 6, 12, 18, 20, 21, 24]:
            rc, rd = mc[mc["h"] == h].iloc[0], md[md["h"] == h].iloc[0]
            mag_rows.append({
                "indicator": label, "h": h,
                "main_push_1u_pp": round(float(rc["beta"]), 3), "main_push_2u_pp": round(float(rc["beta"]) * 2.0, 3),
                "main_ci90_1u": f"[{rc['ci90_lo']:+.2f}, {rc['ci90_hi']:+.2f}]", "main_p_raw": round(float(rc["pval"]), 4),
                "main_p_holm": round(float(rc["p_holm"]), 4),
                "expost_push_1u_pp": round(float(rd["beta"]), 3), "expost_push_2u_pp": round(float(rd["beta"]) * 2.0, 3),
                "expost_p_raw": round(float(rd["pval"]), 4), "expost_p_holm": round(float(rd["p_holm"]), 4),
            })

    # 合并“哪一类事件推得最多 × 哪个 regime 推得最多”为一张表
    ev_m = ev_df[ev_df["in_main_spec"] == 1].copy()
    ev_m["ptype"] = ev_m["channel"].apply(classify_policy_type)
    episodes = [
        ("房住不炒收紧期 (2018-08..2019-12)", "2018-08", "2019-12", "顶层定调与行政限购"),
        ("三道红线强收紧期 (2020-09..2022-04)", "2020-09", "2022-04", "房企融资与供给托底"),
        ("金融16条/供求关系托底期 (2022-07..2024-04)", "2022-07", "2024-04", "房企融资与供给托底"),
        ("517/926/贴息强放松期 (2024-05..2026-09)", "2024-05", "2026-09", "金融信贷与财税剂量"),
    ]
    ep_rows = []
    for series_lbl, pdict, h_val in [
        ("PPI 同比 (AR(3), h=3)", preds_ppi_ar, 3),
        ("PPI 同比 (ARX, h=3)", preds_ppi_arx, 3),
        ("商品房销售额 (ARX, h=3)", preds_sales_arx, 3),
        ("工业增加值 (AR(3), h=3)", preds_ind_ar, 3),
    ]:
        pdf = pdict[h_val].copy()
        pdf["ov"] = pdf["y_pred_event"] - pdf["y_pred_base"]
        for ep_name, s_ym, e_ym, dom_type in episodes:
            sub = pdf[(pdf["origin_month"] >= s_ym) & (pdf["origin_month"] <= e_ym)]
            if len(sub) == 0:
                continue
            ov = sub["ov"].values
            rb, re_ = float(np.sqrt(np.mean(sub["err_base"] ** 2))), float(np.sqrt(np.mean(sub["err_event"] ** 2)))
            ep_rows.append({
                "series_model": series_lbl, "regime": ep_name, "dominant_policy_type": dom_type,
                "n_origins": int(len(sub)), "mean_push_pp": round(float(np.mean(ov)), 3),
                "mean_abs_push_pp": round(float(np.mean(np.abs(ov))), 3),
                "min_push_pp": round(float(np.min(ov)), 3), "max_push_pp": round(float(np.max(ov)), 3),
                "rmse_imp_pct": round((rb - re_) / rb * 100.0, 2) if rb > 0 else 0.0,
            })
    return pd.DataFrame(mag_rows), pd.DataFrame(ep_rows)
