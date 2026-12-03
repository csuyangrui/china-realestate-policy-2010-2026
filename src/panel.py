"""构建连续日历月面板与事件月开始前月末快照审计表。"""
import numpy as np
import pandas as pd
from .ledger import ReleaseLedger, month_end_str, ym_to_int

def build_continuous_panel(cfg: dict, ledger: ReleaseLedger, ev: pd.DataFrame, ctrl: pd.DataFrame):
    mac = pd.read_csv(cfg["data_dir"] / "macro_monthly_2008_2026.csv")
    full_idx = pd.date_range(cfg["sample"]["panel_start"], cfg["sample"]["panel_end"], freq="MS")
    panel = pd.DataFrame({"date": full_idx})
    panel["ym"] = panel["date"].dt.strftime("%Y-%m")
    panel["cal_m"] = panel["ym"].apply(ym_to_int)
    panel["origin_date"] = panel["ym"].apply(month_end_str)

    mac["date"] = pd.to_datetime(mac["date"])
    panel = panel.merge(mac, on="date", how="left")

    panel["ind_va_obs"] = np.where(
        panel["date"].dt.month == 1, np.nan,
        np.where(panel["date"].dt.month == 2, panel["ind_va_ytd_yoy"], panel["ind_va_yoy"]),
    )
    panel["sales_obs"] = np.where(panel["date"].dt.month <= 2, np.nan, panel["sales_yoy"])
    panel["covid"] = panel["date"].between("2020-01-01", "2020-06-01").astype(float)

    ev_main = ev[ev["in_main_spec"] == 1].copy()
    ev_wide = ev.copy()

    def agg_events(df_e, score_col, prefix):
        g = df_e.groupby("year_month").agg(
            score=(score_col, "sum"),
            tight=(score_col, lambda s: s[s > 0].sum()),
            ease=(score_col, lambda s: (-s[s < 0]).sum()),
            n_ev=("event_id", "count"),
        ).reset_index().rename(columns={"year_month": "ym"})
        return g.rename(columns={
            "score": f"re_score_{prefix}", "tight": f"re_tight_{prefix}",
            "ease": f"re_ease_{prefix}", "n_ev": f"re_nev_{prefix}",
        })

    for df_e, col, pfx in [(ev_main, "signed_score", "main"), (ev_wide, "signed_score", "wide"), (ev_main, "direction", "dir")]:
        panel = panel.merge(agg_events(df_e, col, pfx), on="ym", how="left")
        for c in [f"re_score_{pfx}", f"re_tight_{pfx}", f"re_ease_{pfx}", f"re_nev_{pfx}"]:
            panel[c] = panel[c].fillna(0.0)

    # 按约束落地月 (bite_date) 聚合主口径得分，并按首次公开月聚合单一剂量（首付变动、利率变动）
    bite_g = ev_main.groupby("bite_date")["signed_score"].sum().reset_index().rename(
        columns={"bite_date": "ym", "signed_score": "re_score_bite"}
    )
    dose_g = ev_main.groupby("year_month").agg(
        downpay_5pp=("downpay_bp", lambda s: float(s.sum()) / 500.0),
        rate_25bp=("rate_bp", lambda s: float(s.sum()) / 25.0),
    ).reset_index().rename(columns={"year_month": "ym"})
    panel = panel.merge(bite_g, on="ym", how="left").merge(dose_g, on="ym", how="left")
    for c in ["re_score_bite", "downpay_5pp", "rate_25bp"]:
        panel[c] = panel[c].fillna(0.0)

    cat_col = "category" if "category" in ctrl.columns else ctrl.columns[2]
    sc_col = "signed_score" if "signed_score" in ctrl.columns else "score"
    cap_g = ctrl[ctrl[cat_col].astype(str).str.contains("产能|环保|cap|env", case=False, na=False)].groupby("year_month")[sc_col].sum().reset_index().rename(columns={"year_month": "ym", sc_col: "cap_score"})
    tar_g = ctrl[ctrl[cat_col].astype(str).str.contains("关税|贸易|tar|trade", case=False, na=False)].groupby("year_month")[sc_col].sum().reset_index().rename(columns={"year_month": "ym", sc_col: "tar_score"})
    panel = panel.merge(cap_g, on="ym", how="left").merge(tar_g, on="ym", how="left")
    panel["cap_score"] = panel["cap_score"].fillna(0.0)
    panel["tar_score"] = panel["tar_score"].fillna(0.0)

    snap_df = pd.DataFrame([ledger.snapshot_at(od) for od in panel["origin_date"]])
    snap_cols = ["ppi_l0", "ind_l0", "sales_l0", "pmi_l0", "m1_m2_l0", "hp_yoy_l0", "hp_mom_l0", "export_yoy_l0", "brent_yoy_l0", "comm_yoy_l0"]
    for c in snap_cols:
        panel[f"snap1_{c}"] = snap_df[c].shift(1).values
        panel[f"snap2_{c}"] = snap_df[c].shift(2).values

    pre_audit = pd.DataFrame({
        "event_month": panel["ym"],
        "pre_cutoff_date": snap_df["cutoff_date"].shift(1),
        "ppi_ref": snap_df["ppi_ref"].shift(1), "ppi_avail": snap_df["ppi_avail"].shift(1),
        "sales_ref": snap_df["sales_ref"].shift(1), "sales_avail": snap_df["sales_avail"].shift(1),
        "ind_ref": snap_df["ind_ref"].shift(1), "ind_avail": snap_df["ind_avail"].shift(1),
        "pmi_ref": snap_df["pmi_ref"].shift(1), "pmi_avail": snap_df["pmi_avail"].shift(1),
        "brent_ref": snap_df["brent_ref"].shift(1), "brent_avail": snap_df["brent_avail"].shift(1),
    })
    pre_audit = pre_audit[panel["date"] >= cfg["sample"]["analysis_start"]].reset_index(drop=True)

    coding_rows = []
    for label, df_e, pfx in [
        ("主口径（中央住房强弱 ±1/±2）", ev_main, "main"),
        ("宽口径（含地方标杆/一般降息/争议政策 ±1/±2）", ev_wide, "wide"),
        ("主口径纯方向（中央住房 ±1）", ev_main, "dir"),
    ]:
        coding_rows.append({
            "coding_spec": label, "n_events": int(len(df_e)),
            "n_tighten": int((df_e["direction"] > 0).sum()), "n_ease": int((df_e["direction"] < 0).sum()),
            "n_active_months": int((panel[f"re_nev_{pfx}"] > 0).sum()),
            "sample_start": str(df_e["public_date"].min()), "sample_end": str(df_e["public_date"].max()),
        })
    return panel, pd.DataFrame(coding_rows), snap_df, pre_audit
