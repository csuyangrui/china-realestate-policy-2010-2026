"""测试 3：六项金标准实证数字一致性核验。"""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent

def test_six_golden_numbers():
    with open(ROOT / "configs" / "golden.json", "r", encoding="utf-8") as f:
        golden = json.load(f)
    assert len(golden) == 6
    lp_c = pd.read_csv(ROOT / "outputs" / "table_lp_ppi_main.csv")
    ppi_ar = pd.read_csv(ROOT / "outputs" / "table_oos_strict_ppi_ar.csv")
    ppi_arx_eps = pd.read_csv(ROOT / "outputs" / "table_oos_strict_ppi_arx_eps.csv")
    sls_arx = pd.read_csv(ROOT / "outputs" / "table_oos_strict_sales_arx.csv")
    ind_ar = pd.read_csv(ROOT / "outputs" / "table_oos_strict_ind_ar_full.csv")

    checks = {
        "lp_ppi_h21_main_C": float(lp_c.loc[lp_c["h"] == 21, "beta"].iloc[0]),
        "oos_ppi_ar_h3_score_imp": float(ppi_ar.loc[ppi_ar["h"] == 3, "imp_rmse_pct"].iloc[0]),
        "oos_ppi_arx_h3_eps_imp": float(ppi_arx_eps.loc[ppi_arx_eps["h"] == 3, "imp_rmse_pct"].iloc[0]),
        "oos_sales_arx_h3_score_imp": float(sls_arx.loc[sls_arx["h"] == 3, "imp_rmse_pct"].iloc[0]),
        "oos_ind_ar_h3_score_imp": float(ind_ar.loc[ind_ar["h"] == 3, "imp_rmse_pct"].iloc[0]),
    }
    for k, v in checks.items():
        assert abs(v - float(golden[k])) <= 0.02, f"Golden mismatch {k}: {v} vs {golden[k]}"
