"""加载并校验房地产调控事件表与同期跨部门控制表。"""
from pathlib import Path
import pandas as pd

REQUIRED_EVENT_COLS = [
    "event_id", "public_date", "effective_date", "bite_date", "year_month",
    "doc_no", "policy_level", "in_main_spec", "policy_name", "issuing_body",
    "channel", "direction", "intensity", "signed_score",
    "downpay_bp", "rate_bp", "limit_cities", "summary", "source_url",
]

def load_events(data_dir: Path):
    ev = pd.read_csv(data_dir / "china_realestate_policy_events_2010_2026.csv")
    missing = [c for c in REQUIRED_EVENT_COLS if c not in ev.columns]
    assert not missing, f"Event table missing columns: {missing}"
    ev["year_month"] = ev["public_date"].astype(str).str.slice(0, 7)
    ctrl = pd.read_csv(data_dir / "concurrent_policy_controls_2010_2026.csv")
    if "year_month" not in ctrl.columns:
        ctrl["year_month"] = ctrl["public_date"].astype(str).str.slice(0, 7)
    return ev, ctrl

def classify_policy_type(channel_str: str) -> str:
    s = str(channel_str)
    if any(k in s for k in ["三道红线", "集中度", "房企", "供给", "保交楼", "融资", "存量"]):
        return "房企融资与供给托底"
    if any(k in s for k in ["税", "贴息", "利率", "首付", "限贷", "金融", "公积金"]):
        return "金融信贷与财税剂量"
    return "顶层定调与行政限购"
