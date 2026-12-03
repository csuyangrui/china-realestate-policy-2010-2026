import pandas as pd
from src.config import load_config
from src.ledger import ReleaseLedger
from src.events import load_events
from src.panel import build_continuous_panel
from src.lp import run_dosage_loo

def test_dosage_loo_sales_stability():
    cfg = load_config()
    rel_df = pd.read_csv(cfg["data_dir"] / "releases.csv")
    ledger = ReleaseLedger(rel_df, conservative_shift_days=0)
    ev, ctrl = load_events(cfg["data_dir"])
    panel, _, _, _ = build_continuous_panel(cfg, ledger, ev, ctrl)
    df_loo, df_sum = run_dosage_loo(panel, ev, horizons=(12, 21))
    assert len(df_sum) == 2
    for h in (12, 21):
        sub = df_loo[df_loo["h"] == h]
        assert len(sub) == 7
        assert (sub["beta_loo"] < 0).all()
