"""测试 2：房地产调控事件表 Schema、主口径扩容与未收 12 条清单核验。"""
from pathlib import Path
import pandas as pd
from src.events import REQUIRED_EVENT_COLS

ROOT = Path(__file__).resolve().parent.parent

def test_event_table_schema_and_coverage():
    ev = pd.read_csv(ROOT / "data" / "china_realestate_policy_events_2010_2026.csv")
    for c in REQUIRED_EVENT_COLS:
        assert c in ev.columns, f"Missing column {c}"
    main_ev = ev[ev["in_main_spec"] == 1]
    assert 37 <= len(main_ev) <= 42
    assert ev["event_id"].is_unique
    assert ev["direction"].isin([-1, 1]).all()
    assert ev["intensity"].isin([1, 2]).all()
    # 核验补入的 5 条关键中央政策均在主口径内
    for pub_dt in ["2011-01-28", "2015-12-21", "2022-07-28", "2023-07-24", "2024-04-30"]:
        assert (main_ev["public_date"] == pub_dt).any(), f"Missing added central policy {pub_dt}"

def test_excluded_12_table():
    ex = pd.read_csv(ROOT / "data" / "excluded_events_12.csv")
    assert len(ex) == 12
    assert {"ex_id", "date", "candidate_event", "category", "exclusion_reason"}.issubset(set(ex.columns))
