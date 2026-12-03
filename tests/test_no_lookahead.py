"""测试 1：严格无前视泄露断言（涵盖事前月末快照与两层截止日期样本外预测明细）。"""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

def test_stage1_pre_control_no_lookahead():
    pre = pd.read_csv(ROOT / "outputs" / "stage1_pre_control_audit.csv")
    assert len(pre) >= 180
    r2301 = pre[pre["event_month"] == "2023-01"].iloc[0]
    assert r2301["pre_cutoff_date"] == "2022-12-31"
    assert r2301["ppi_ref"] == "2022-11"
    for _, row in pre.iterrows():
        cd = str(row["pre_cutoff_date"])
        for col in ["ppi_avail", "sales_avail", "ind_avail", "pmi_avail", "brent_avail"]:
            if pd.notna(row[col]):
                assert str(row[col]) <= cd

def test_oos_two_layer_cutoff_and_202502_spot_check():
    aud = pd.read_csv(ROOT / "outputs" / "oos_audit_detail.csv")
    assert len(aud) >= 2000
    for col in ["ppi_avail", "sales_avail", "ind_avail", "pmi_avail", "brent_avail", "last_policy_pub", "last_train_label_avail"]:
        non_null = aud[aud[col].notna()]
        assert (non_null[col].astype(str) <= non_null["origin_date"].astype(str)).all(), f"Leakage in {col}"
    # 抽查 2025-02-28：不得使用 3 月 1 日才公布的 PMI 50.2 或 3 月 17 日才公布的 1-2 月工业合并值
    s = aud[(aud["origin_month"] == "2025-02") & (aud["target_series"] == "ppi_yoy") & (aud["base_model"] == "ARX") & (aud["policy_feat"] == "score") & (aud["horizon"] == 3)].iloc[0]
    assert s["pmi_ref"] == "2025-01"
    assert abs(float(s["pmi_val"]) - 49.1) < 1e-3
    assert s["ind_ref"] == "2024-12"
