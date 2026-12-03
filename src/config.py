"""读取 configs/main.yaml 主配置。"""
from pathlib import Path
import yaml

def load_config(project_root: Path = None) -> dict:
    if project_root is None:
        project_root = Path(__file__).resolve().parent.parent
    cfg_path = project_root / "configs" / "main.yaml"
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["project_root"] = project_root
    cfg["data_dir"] = project_root / cfg["paths"]["data_dir"]
    cfg["output_dir"] = project_root / cfg["paths"]["output_dir"]
    cfg["golden_path"] = project_root / cfg["paths"]["golden_file"]
    return cfg
