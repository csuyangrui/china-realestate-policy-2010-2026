"""共用按日查询函数：服务“预测月末快照”与“事件月开始前月末快照”双时间线。"""
import calendar
import numpy as np
import pandas as pd

def month_end_str(ym: str) -> str:
    y, m = map(int, ym.split("-"))
    return f"{y:04d}-{m:02d}-{calendar.monthrange(y, m)[1]:02d}"

def ym_to_int(ym: str) -> int:
    y, m = map(int, ym.split("-"))
    return y * 12 + m

class ReleaseLedger:
    def __init__(self, rel_df: pd.DataFrame, conservative_shift_days: int = 0):
        rel = rel_df.copy()
        rel["avail_dt"] = pd.to_datetime(rel["available_date"])
        if conservative_shift_days > 0:
            mask = rel["verification"] != "实际公告日"
            rel.loc[mask, "avail_dt"] = rel.loc[mask, "avail_dt"] + pd.Timedelta(days=int(conservative_shift_days))
            rel["available_date"] = rel["avail_dt"].dt.strftime("%Y-%m-%d")
        rel = rel.sort_values(["series", "reference_month", "avail_dt"])
        self.rel_by_s = {s: g.reset_index(drop=True) for s, g in rel.groupby("series")}
        self.label_lookup = {}
        for s in ["ppi_yoy", "ind_va_yoy", "sales_yoy"]:
            g = self.rel_by_s[s].groupby("reference_month", as_index=False).last()
            self.label_lookup[s] = dict(zip(g["reference_month"], zip(g["value"], g["available_date"])))

    def latest_k(self, series_name: str, cutoff_dt: pd.Timestamp, k: int = 3):
        g = self.rel_by_s[series_name]
        vis = g[g["avail_dt"] <= cutoff_dt]
        if vis.empty:
            return [(np.nan, None, None)] * k
        dedup = vis.groupby("reference_month", as_index=False).last().sort_values("reference_month", ascending=False)
        out = []
        for i in range(k):
            if i < len(dedup):
                r = dedup.iloc[i]
                out.append((float(r["value"]), str(r["reference_month"]), str(r["available_date"])))
            else:
                out.append((np.nan, None, None))
        return out

    def exact_yoy(self, series_name: str, cutoff_dt: pd.Timestamp):
        g = self.rel_by_s[series_name]
        vis = g[g["avail_dt"] <= cutoff_dt]
        if vis.empty:
            return np.nan, None, None
        dedup = vis.groupby("reference_month", as_index=False).last().sort_values("reference_month", ascending=False)
        latest = dedup.iloc[0]
        ref_ym, avail_s = str(latest["reference_month"]), str(latest["available_date"])
        y, m = map(int, ref_ym.split("-"))
        prev_ym = f"{y - 1:04d}-{m:02d}"
        prev_rows = dedup[dedup["reference_month"] == prev_ym]
        if prev_rows.empty:
            return np.nan, ref_ym, avail_s
        v_now, v_prev = float(latest["value"]), float(prev_rows.iloc[0]["value"])
        yoy = (v_now / v_prev - 1.0) * 100.0 if v_prev > 0 else np.nan
        return yoy, ref_ym, avail_s

    def snapshot_at(self, cutoff_str: str) -> dict:
        cd = pd.Timestamp(cutoff_str)
        ppi = self.latest_k("ppi_yoy", cd, 3)
        ind = self.latest_k("ind_va_yoy", cd, 3)
        sls = self.latest_k("sales_yoy", cd, 3)
        pmi = self.latest_k("pmi_mfg", cd, 1)
        m1 = self.latest_k("m1_yoy", cd, 1)
        m2 = self.latest_k("m2_yoy", cd, 1)
        hp_y = self.latest_k("hp_yoy", cd, 1)
        hp_m = self.latest_k("hp_mom", cd, 1)
        exp = self.latest_k("export_yoy", cd, 1)
        brent_yoy, brent_ref, brent_av = self.exact_yoy("brent", cd)
        comm_yoy, comm_ref, comm_av = self.exact_yoy("imf_comm", cd)
        for av in [ppi[0][2], ind[0][2], sls[0][2], pmi[0][2], m1[0][2], hp_y[0][2], exp[0][2], brent_av, comm_av]:
            if av is not None:
                assert str(av) <= cutoff_str, f"Snapshot leakage! {av} > {cutoff_str}"
        return {
            "cutoff_date": cutoff_str,
            "ppi_l0": ppi[0][0], "ppi_l1": ppi[1][0], "ppi_l2": ppi[2][0], "ppi_ref": ppi[0][1], "ppi_avail": ppi[0][2],
            "ind_l0": ind[0][0], "ind_l1": ind[1][0], "ind_l2": ind[2][0], "ind_ref": ind[0][1], "ind_avail": ind[0][2],
            "sales_l0": sls[0][0], "sales_l1": sls[1][0], "sales_l2": sls[2][0], "sales_ref": sls[0][1], "sales_avail": sls[0][2],
            "pmi_l0": pmi[0][0], "pmi_ref": pmi[0][1], "pmi_avail": pmi[0][2],
            "m1_m2_l0": (m1[0][0] - m2[0][0]) if (pd.notna(m1[0][0]) and pd.notna(m2[0][0])) else np.nan,
            "m1_ref": m1[0][1], "m1_avail": m1[0][2],
            "hp_yoy_l0": hp_y[0][0], "hp_mom_l0": hp_m[0][0], "hp_ref": hp_y[0][1], "hp_avail": hp_y[0][2],
            "export_yoy_l0": exp[0][0], "export_ref": exp[0][1], "export_avail": exp[0][2],
            "brent_yoy_l0": brent_yoy, "brent_ref": brent_ref, "brent_avail": brent_av,
            "comm_yoy_l0": comm_yoy, "comm_ref": comm_ref, "comm_avail": comm_av,
        }
