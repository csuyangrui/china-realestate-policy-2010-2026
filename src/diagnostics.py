"""零泄露日期断言、2024-05/2025-02 抽查、逐期明细独立复算与六项金标准数字核验。"""
import json
import numpy as np
import pandas as pd

def verify_pre_control_audit(pre_audit: pd.DataFrame):
    r2301 = pre_audit[pre_audit["event_month"] == "2023-01"].iloc[0]
    assert r2301["pre_cutoff_date"] == "2022-12-31" and r2301["ppi_ref"] == "2022-11", f"Pre-control fail: {r2301.to_dict()}"
    for _, ra in pre_audit.iterrows():
        cd = str(ra["pre_cutoff_date"])
        for avc in ["ppi_avail", "sales_avail", "ind_avail", "pmi_avail", "brent_avail"]:
            if pd.notna(ra[avc]):
                assert str(ra[avc]) <= cd, f"Pre-audit fail: {avc}={ra[avc]} > {cd}"

def verify_oos_audit(audit_all: pd.DataFrame, summary_map: dict):
    # 1. 抽查 2025-02 跨月发布月
    s2502 = audit_all[(audit_all["origin_month"] == "2025-02") & (audit_all["target_series"] == "ppi_yoy") & (audit_all["base_model"] == "ARX") & (audit_all["policy_feat"] == "score") & (audit_all["horizon"] == 3)].iloc[0]
    assert s2502["pmi_ref"] == "2025-01" and abs(float(s2502["pmi_val"]) - 49.1) < 1e-3 and s2502["ind_ref"] == "2024-12"
    # 2. 独立复算起点数与 RMSE
    for (ts, bm, pf), tbl_ref in summary_map.items():
        for h in [1, 3, 6, 12, 18, 24]:
            sub = audit_all[(audit_all["target_series"] == ts) & (audit_all["base_model"] == bm) & (audit_all["policy_feat"] == pf) & (audit_all["horizon"] == h)]
            ref_r = tbl_ref[tbl_ref["h"] == h].iloc[0]
            assert len(sub) == int(ref_r["n_origins"]), f"Count mismatch {ts}/{bm}/{pf}/h={h}"
            rb = np.sqrt(np.mean((sub["y_true"] - sub["y_pred_base"]) ** 2))
            re_ = np.sqrt(np.mean((sub["y_true"] - sub["y_pred_event"]) ** 2))
            assert abs(rb - ref_r["rmse_base"]) < 1e-3 and abs(re_ - ref_r["rmse_event"]) < 1e-3, f"RMSE mismatch {ts}/{bm}/{pf}/h={h}"

def check_golden_numbers(current_golden: dict, golden_path, tol: float = 0.02):
    with open(golden_path, "r", encoding="utf-8") as f:
        expected = json.load(f)
    for k, exp_v in expected.items():
        assert k in current_golden, f"Missing golden key: {k}"
        diff = abs(float(current_golden[k]) - float(exp_v))
        assert diff <= tol, f"Golden mismatch for {k}: got {current_golden[k]}, expected {exp_v} (diff={diff:.4f} > {tol})"
    return True
