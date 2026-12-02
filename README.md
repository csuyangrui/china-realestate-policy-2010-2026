# 中国房地产调控政策冲击的动态宏观影响估计与严格实时样本外预测检验（2010–2026，v5 出版级满版终稿）

本压缩包为完整可复现研究项目，聚焦 **2010–2026 年中国中央级房地产调控政策（36 条核验事件）**，提供严格满 8 页（一章一页、逐页 87%–100% 均衡排布）的正式研究报告、全部离线原始与整理数据集、跨平台零报错复现代码及 6 张高信息密度中文图表。

## 一键复现（Windows / macOS / Linux，PyCharm / VSCode / Jupyter 通用）
```bash
pip install -r requirements.txt
python3 code/reproduce_analysis.py
```
默认离线读取 `data/` 并输出全部 10 份实证结果 CSV（含 `table_robustness_sensitivity.csv`）与 6 张 220 DPI 图表至 `outputs/`；附加 `--fetch-live` 可在线更新数据。
