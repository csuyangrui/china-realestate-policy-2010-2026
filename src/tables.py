"""图表绘制模块：输出 7 张简体中文无重叠高清实证图表。"""
import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib import font_manager as _fm

def _ensure_sc_fonts():
    """确保优先加载简体中文(SC)字体，避免 Linux 下 .ttc 默认回退至日文(JP)/繁体(TC)字形。"""
    sc_dir = Path("/tmp/zh_sc_fonts")
    sc_reg = sc_dir / "NotoSansCJKsc-Regular.otf"
    sc_bld = sc_dir / "NotoSansCJKsc-Bold.otf"
    if not sc_reg.exists():
        for ttc_p, out_p in [
            ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", sc_reg),
            ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", sc_bld),
        ]:
            if os.path.exists(ttc_p):
                try:
                    from fontTools.ttLib import TTCollection
                    sc_dir.mkdir(parents=True, exist_ok=True)
                    ttc = TTCollection(ttc_p)
                    for ft in ttc.fonts:
                        nms = [n.toUnicode() for n in ft["name"].names if n.nameID in (1, 4, 6)]
                        if any("SC" in nm for nm in nms):
                            ft.save(str(out_p))
                            break
                except Exception:
                    pass
    for _fp in [
        str(sc_reg), str(sc_bld),
        "C:/Windows/Fonts/msyh.ttc", "C:/Windows/Fonts/simhei.ttf", "/System/Library/Fonts/PingFang.ttc",
    ]:
        if os.path.exists(_fp):
            try:
                _fm.fontManager.addfont(_fp)
            except Exception:
                pass

_ensure_sc_fonts()
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK SC", "Microsoft YaHei", "PingFang SC", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["figure.facecolor"] = "white"
plt.rcParams["axes.facecolor"] = "white"

def make_all_figures(panel, stage1_tbl, stage1_r2, lp_sales, lp_ind, lp_ppi,
                     df_asym, oos_sales_ar, oos_sales_arx, oos_ind_full, oos_ind_excov,
                     oos_ppi_ar, oos_ppi_arx, preds_ppi_ar, outdir: Path):
    C_PRI, C_RED, C_TEAL, C_AMB, C_MUT = "#1b4353", "#b9382c", "#0f766e", "#d97706", "#64748b"
    sub = panel[panel["date"] >= "2010-01-01"].copy()

    # 图 1: 主口径(38条)四轮周期与三项核心结果变量
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(7.5, 3.65), sharex=True, gridspec_kw={"height_ratios": [1.05, 1.45]}, constrained_layout=True)
    for s_dt, e_dt, col, alp, r_lbl in [
        ("2010-01-01", "2013-12-01", C_RED, 0.05, "周期一: 严控收紧"),
        ("2014-01-01", "2016-06-01", C_TEAL, 0.06, "周期二: 去库存放松"),
        ("2016-09-01", "2021-12-01", C_RED, 0.05, "周期三: 房住不炒/去杠杆"),
        ("2022-01-01", "2026-10-01", C_TEAL, 0.06, "周期四: 止跌回稳放松"),
    ]:
        t0, t1 = pd.Timestamp(s_dt), pd.Timestamp(e_dt)
        ax1.axvspan(t0, t1, color=col, alpha=alp)
        ax2.axvspan(t0, t1, color=col, alpha=alp * 0.65)
        ax1.text(t0 + (t1 - t0) / 2, 4.15, r_lbl, ha="center", va="top", fontsize=8.0, fontweight="bold", color=col)
    ax1.bar(sub["date"], sub["re_tight_main"], width=44, color=C_RED, alpha=0.90, label="收紧 (+1/+2)")
    ax1.bar(sub["date"], -sub["re_ease_main"], width=44, color=C_TEAL, alpha=0.90, label="放松 (-1/-2)")
    ax1.axhline(0, color="#334155", lw=0.8)
    ax1.set_ylabel("净强度得分", fontsize=8.6)
    ax1.set_ylim(-4.3, 4.45)
    ax1.set_yticks([-2, 0, 2])
    ax1.set_title("2010–2026 年中央住房调控主口径（38条）与三项核心结果指标联动", fontsize=10.2, fontweight="bold", pad=5)
    ax1.legend(loc="lower left", ncol=2, frameon=False, fontsize=8.0)
    for dt_s, yv, txt, xy_t in [
        ("2010-04-01", 2.0, "国十条", ("2011-08-01", 2.85)),
        ("2015-12-01", -2.0, "去库存", ("2017-03-01", -3.45)),
        ("2020-08-01", 2.0, "三道红线", ("2020-05-01", 2.85)),
        ("2023-07-01", -2.0, "供求关系", ("2022-03-01", -3.45)),
        ("2026-09-01", -2.0, "全国房贷贴息", ("2025-05-01", -3.45)),
    ]:
        ax1.annotate(txt, xy=(pd.Timestamp(dt_s), yv), xytext=(pd.Timestamp(xy_t[0]), xy_t[1]),
                     ha="center", va="center", fontsize=7.6, fontweight="bold", color="#1e293b",
                     arrowprops=dict(arrowstyle="-", color="#64748b", lw=0.6))
    ax2.plot(sub["date"], sub["ppi_yoy"], color=C_PRI, lw=1.65, label="PPI 同比 (%, 左轴)")
    ax2.plot(sub["date"], sub["ind_va_obs"], color=C_MUT, lw=0.95, alpha=0.8, label="工业增加值同比 (%, 左轴)")
    ax2.axhline(0, color="#94a3b8", lw=0.7, ls=":")
    ax2.set_ylabel("PPI / 工业增加值 (%)", fontsize=8.5)
    ax2.set_ylim(-14, 24)
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    ax2_r.plot(sub["date"], sub["sales_obs"], color=C_AMB, lw=1.15, ls="--", alpha=0.88, label="全国商品房销售额当月同比 (%, 右轴)")
    ax2_r.set_ylabel("商品房销售额同比 (%)", color="#b45309", fontsize=8.5)
    ax2_r.tick_params(axis="y", colors="#b45309")
    ax2_r.set_ylim(-60, 115)
    h1, l1 = ax2.get_legend_handles_labels()
    h2, l2 = ax2_r.get_legend_handles_labels()
    ax2.legend(h1 + h2, l1 + l2, loc="upper right", ncol=2, frameon=False, fontsize=7.6)
    ax2.xaxis.set_major_locator(mdates.YearLocator(2))
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax2.grid(axis="y", ls=":", alpha=0.28)
    fig.savefig(outdir / "fig1_policy_timeline_macro.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # 图 2: 第一阶段内生性 + 同一样本 PPI 四规格阶梯
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.5, 3.05), gridspec_kw={"width_ratios": [1.05, 1.25]}, constrained_layout=True)
    s1 = stage1_tbl.set_index("variable")
    lbls, tvals = [], []
    for k, l in [("snap1_ppi_l0", "上月末可见 PPI"), ("snap1_m1_m2_l0", "上月末可见 M1-M2"), ("snap1_sales_l0", "上月末可见商品房销售"),
                 ("snap1_hp_mom_l0", "上月末可见 8城房价环比"), ("snap1_pmi_l0", "上月末可见 PMI"), ("re_score_main_l1", "滞后政策得分(t-1)")]:
        if k in s1.index:
            lbls.append(l); tvals.append(float(s1.loc[k, "t_stat"]))
    yp = np.arange(len(lbls))[::-1]
    ax1.barh(yp, tvals, height=0.58, color=[C_RED if abs(v) >= 1.65 else C_MUT for v in tvals], alpha=0.88)
    ax1.axvline(0, color="#334155", lw=0.8); ax1.axvline(1.65, color=C_RED, lw=0.7, ls=":"); ax1.axvline(-1.65, color=C_RED, lw=0.7, ls=":")
    for y_i, tv in zip(yp, tvals):
        ax1.text(tv + (0.12 if tv >= 0 else -0.12), y_i, f"t={tv:+.2f}", va="center", ha="left" if tv >= 0 else "right", fontsize=7.6, color=C_RED if abs(tv) >= 1.65 else "#475569")
    ax1.set_yticks(yp); ax1.set_yticklabels(lbls, fontsize=8.6)
    ax1.set_xlim(min(-2.5, min(tvals) - 1.2), max(3.8, max(tvals) + 1.4))
    ax1.set_xlabel("事前快照反应函数 HAC t 统计量", fontsize=8.2)
    ax1.set_title(f"A. 政策内生性（事前月末快照, R²={stage1_r2:.3f}）", fontsize=9.0, fontweight="bold")
    ax1.grid(axis="x", ls=":", alpha=0.3)

    hs = lp_ppi["C_main"]["h"].values
    ax2.fill_between(hs, lp_ppi["C_main"]["ci90_lo"], lp_ppi["C_main"]["ci90_hi"], color=C_PRI, alpha=0.14, label="主规格(C) 90% CI")
    ax2.plot(hs, lp_ppi["A_simple"]["beta"], color=C_RED, ls=":", lw=1.35, label="A: 简单关联")
    ax2.plot(hs, lp_ppi["B_main_no_conc"]["beta"], color=C_AMB, ls="-.", lw=1.3, label="B: +政策反应残差")
    ax2.plot(hs, lp_ppi["C_main"]["beta"], color=C_PRI, lw=1.8, marker="o", ms=2.3, label="C: 主规格(+限产/关税)")
    ax2.plot(hs, lp_ppi["D_expost"]["beta"], color=C_TEAL, ls="--", lw=1.45, label="D: 事后油价/商品条件(切断中介)")
    ax2.axhline(0, color="#334155", lw=0.75)
    ax2.set_xticks([1, 6, 12, 18, 24]); ax2.set_xlabel("事件后滞后期 h (月)", fontsize=7.1); ax2.set_ylabel("PPI 同比累积变化 (pp)", fontsize=7.1)
    ax2.set_title("B. 同一样本 PPI 四规格阶梯（A→B→C→D）", fontsize=8.0, fontweight="bold")
    ax2.legend(loc="lower left", ncol=1, frameon=False, fontsize=5.9)
    ax2.grid(axis="y", ls=":", alpha=0.3)
    fig.savefig(outdir / "fig2_stage1_and_specs.png", dpi=240, bbox_inches="tight")
    plt.close(fig)

    # 图 3: 放大版三项核心目标变量 1-24 个月响应 + 非对称 Wald
    fig, axes = plt.subplots(2, 2, figsize=(6.9, 4.35), constrained_layout=True)
    for ax, df_m, df_ep, col, title in [
        (axes[0, 0], lp_sales["C_main"], lp_sales["D_expost"], C_AMB, "A. 全国商品房销售额当月同比 (pp)"),
        (axes[0, 1], lp_ind["C_main"], lp_ind["D_expost"], C_TEAL, "B. 规模以上工业增加值同比 (pp)"),
        (axes[1, 0], lp_ppi["C_main"], lp_ppi["D_expost"], C_PRI, "C. PPI 同比：主规格(C) vs. 事后条件(D)"),
    ]:
        hv = df_m["h"].values
        ax.fill_between(hv, df_m["ci90_lo"], df_m["ci90_hi"], color=col, alpha=0.17, label="主规格 90% HAC")
        ax.plot(hv, df_m["beta"], color=col, lw=1.75, marker="o", ms=2.4, label="主规格(事前+同期政策)")
        ax.plot(hv, df_ep["beta"], color="#64748b", lw=1.25, ls="--", label="事后商品/疫情条件")
        ax.axhline(0, color="#334155", lw=0.75, ls=":")
        idx_min = int(df_m["pval"].idxmin())
        hm, bm, pm, phm = int(df_m.loc[idx_min, "h"]), float(df_m.loc[idx_min, "beta"]), float(df_m.loc[idx_min, "pval"]), float(df_m.loc[idx_min, "p_holm"])
        ax.text(0.03, 0.05, f"主规格最小p: h={hm}, {bm:+.2f}pp (p={pm:.3f}, Holm={phm:.2f})",
                transform=ax.transAxes, fontsize=6.3, fontweight="bold", color=col, bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.84))
        ax.set_title(title, fontsize=8.3, fontweight="bold"); ax.set_xticks([1, 6, 12, 18, 24]); ax.grid(axis="y", ls=":", alpha=0.28)
    axes[0, 0].legend(loc="upper right", frameon=False, fontsize=6.0)
    axes[1, 0].set_xlabel("事件后滞后期 h (月)")
    ax4 = axes[1, 1]
    ha = df_asym["h"].values
    ax4.fill_between(ha, df_asym["sum_ci90_lo"], df_asym["sum_ci90_hi"], color="#94a3b8", alpha=0.22, label="对称和(β收+β放) 90% CI")
    ax4.plot(ha, df_asym["beta_tight"], color=C_RED, lw=1.6, marker="o", ms=2.3, label="收紧冲击 (+1)")
    ax4.plot(ha, df_asym["beta_ease"], color=C_TEAL, lw=1.6, ls="--", marker="s", ms=2.2, label="放松冲击 (+1)")
    ax4.axhline(0, color="#334155", lw=0.75, ls=":")
    iw = int(df_asym["p_wald"].idxmin())
    ax4.text(0.03, 0.05, f"Wald对称检验最小p: h={int(df_asym.loc[iw,'h'])} (p={df_asym.loc[iw,'p_wald']:.3f}, Holm={df_asym.loc[iw,'p_wald_holm']:.2f})",
             transform=ax4.transAxes, fontsize=6.2, fontweight="bold", color="#334155", bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.85))
    ax4.set_title("D. PPI 非对称检验：收紧 vs. 放松与 Wald 区间", fontsize=8.3, fontweight="bold")
    ax4.set_xticks([1, 6, 12, 18, 24]); ax4.set_xlabel("事件后滞后期 h (月)"); ax4.legend(loc="upper left", frameon=False, fontsize=6.1); ax4.grid(axis="y", ls=":", alpha=0.28)
    fig.savefig(outdir / "fig3_three_outcomes_irf.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 图 4: 三项结果变量 OOS 改善率
    rep_h = [1, 3, 6, 12, 18, 24]
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.45), constrained_layout=True)
    x, w = np.arange(len(rep_h)), 0.35
    p_ar = oos_ppi_ar[oos_ppi_ar["h"].isin(rep_h)].reset_index(drop=True)
    p_arx = oos_ppi_arx[oos_ppi_arx["h"].isin(rep_h)].reset_index(drop=True)
    axes[0].bar(x - w/2, p_ar["imp_rmse_pct"], width=w, color=C_PRI, alpha=0.90, label="AR(3)")
    axes[0].errorbar(x - w/2, p_ar["imp_rmse_pct"], yerr=np.maximum(np.vstack([p_ar["imp_rmse_pct"] - p_ar["boot_ci90_lo"], p_ar["boot_ci90_hi"] - p_ar["imp_rmse_pct"]]), 0), fmt="none", ecolor="#0f172a", elinewidth=0.75, capsize=1.8)
    axes[0].bar(x + w/2, p_arx["imp_rmse_pct"], width=w, color=C_AMB, alpha=0.88, label="ARX")
    axes[0].axhline(0, color="#334155", lw=0.75); axes[0].set_title("A. PPI 同比 RMSE 改善 (%)", fontsize=7.9, fontweight="bold"); axes[0].legend(loc="lower left", frameon=False, fontsize=6.2)

    s_ar = oos_sales_ar[oos_sales_ar["h"].isin(rep_h)].reset_index(drop=True)
    s_arx = oos_sales_arx[oos_sales_arx["h"].isin(rep_h)].reset_index(drop=True)
    axes[1].bar(x - w/2, s_ar["imp_rmse_pct"], width=w, color=C_MUT, alpha=0.82, label="AR(3)")
    axes[1].bar(x + w/2, s_arx["imp_rmse_pct"], width=w, color=C_TEAL, alpha=0.90, label="ARX")
    axes[1].errorbar(x + w/2, s_arx["imp_rmse_pct"], yerr=np.maximum(np.vstack([s_arx["imp_rmse_pct"] - s_arx["boot_ci90_lo"], s_arx["boot_ci90_hi"] - s_arx["imp_rmse_pct"]]), 0), fmt="none", ecolor="#0f172a", elinewidth=0.75, capsize=1.8)
    axes[1].axhline(0, color="#334155", lw=0.75); axes[1].set_title("B. 商品房销售额 RMSE 改善 (%)", fontsize=7.9, fontweight="bold"); axes[1].legend(loc="lower left", frameon=False, fontsize=6.2)

    i_f = oos_ind_full[oos_ind_full["h"].isin(rep_h)].reset_index(drop=True)
    i_e = oos_ind_excov[oos_ind_excov["h"].isin(rep_h)].reset_index(drop=True)
    axes[2].bar(x - w/2, i_f["imp_rmse_pct"], width=w, color=C_RED, alpha=0.82, label="全样本")
    axes[2].bar(x + w/2, i_e["imp_rmse_pct"], width=w, color=C_MUT, alpha=0.85, label="剔疫情")
    axes[2].axhline(0, color="#334155", lw=0.75); axes[2].set_title("C. 工业增加值 RMSE 改善 (%)", fontsize=7.9, fontweight="bold"); axes[2].legend(loc="lower left", frameon=False, fontsize=6.2)
    for ax in axes:
        ax.set_xticks(x); ax.set_xticklabels([f"{h}m" for h in rep_h], fontsize=6.7); ax.grid(axis="y", ls=":", alpha=0.28)
    fig.savefig(outdir / "fig4_strict_oos_three_targets.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 图 5: 实时回测中事件把 PPI(h=3) 预测推了多少 pp + 分期归因
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.9, 2.65), gridspec_kw={"width_ratios": [1.38, 1.0]}, constrained_layout=True)
    p3 = preds_ppi_ar[3].copy()
    p3["o_dt"] = pd.to_datetime(p3["origin_month"] + "-01")
    p3["ov"] = p3["y_pred_event"] - p3["y_pred_base"]
    ax1.axvspan(pd.Timestamp("2020-08-01"), pd.Timestamp("2022-04-01"), color=C_RED, alpha=0.07, label="三道红线收紧窗")
    ax1.axvspan(pd.Timestamp("2022-07-01"), pd.Timestamp("2025-12-01"), color=C_TEAL, alpha=0.07, label="保交楼/517放松窗")
    ax1.bar(p3["o_dt"], p3["ov"], width=26, color=[C_TEAL if v >= 0 else C_RED for v in p3["ov"]], alpha=0.88)
    ax1.axhline(0, color="#334155", lw=0.8)
    min_r, max_r = p3.loc[p3["ov"].idxmin()], p3.loc[p3["ov"].idxmax()]
    ax1.annotate(f"最大下推 {min_r['ov']:+.2f}pp", xy=(min_r["o_dt"], min_r["ov"]), xytext=(pd.Timestamp("2018-04-01"), min_r["ov"] - 0.12),
                 fontsize=6.2, fontweight="bold", color=C_RED, arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.7))
    ax1.annotate(f"最大上推 {max_r['ov']:+.2f}pp", xy=(max_r["o_dt"], max_r["ov"]), xytext=(pd.Timestamp("2019-10-01"), max_r["ov"] + 0.16),
                 fontsize=6.2, fontweight="bold", color=C_TEAL, arrowprops=dict(arrowstyle="->", color=C_TEAL, lw=0.7))
    ax1.set_ylim(p3["ov"].min() - 0.42, p3["ov"].max() + 0.62)
    ax1.set_ylabel("事件叠加净推动量 Δ_overlay (pp)", fontsize=7.0)
    ax1.set_title("A. 实时回测中事件把 PPI(h=3) 预测推了多少 (pp)", fontsize=8.0, fontweight="bold")
    ax1.legend(loc="upper right", ncol=1, frameon=False, fontsize=5.9)
    ax1.xaxis.set_major_locator(mdates.YearLocator(2)); ax1.xaxis.set_major_formatter(mdates.DateFormatter("%Y")); ax1.grid(axis="y", ls=":", alpha=0.28)

    p_rep = oos_ppi_ar[oos_ppi_ar["h"].isin(rep_h)].reset_index(drop=True)
    x_r = np.arange(len(rep_h))
    v1, v2 = p_rep["imp_18_21_pct"].values, p_rep["imp_22_26_pct"].values
    ax2.bar(x_r - w/2, v1, width=w, color=C_TEAL, alpha=0.88, label="2018–2021")
    ax2.bar(x_r + w/2, v2, width=w, color=C_RED, alpha=0.88, label="2022–2026")
    ax2.axhline(0, color="#334155", lw=0.75)
    for i in range(4):
        if pd.notna(v2[i]) and v2[i] > 0:
            ax2.text(x_r[i] + w/2, v2[i] + 0.5, f"{v2[i]:+.1f}%", ha="center", va="bottom", fontsize=6.0, fontweight="bold", color=C_RED)
    ax2.set_xticks(x_r); ax2.set_xticklabels([f"{h}m" for h in rep_h], fontsize=8.0); ax2.set_ylabel("RMSE 改善率 (%)")
    ax2.set_ylim(min(np.nanmin(v1), np.nanmin(v2)) - 2.5, max(np.nanmax(v1), np.nanmax(v2)) + 3.8)
    ax2.set_title("B. 分期归因（AR(3) 基准）", fontsize=8.0, fontweight="bold"); ax2.legend(loc="lower left", frameon=False, fontsize=6.3); ax2.grid(axis="y", ls=":", alpha=0.28)
    fig.savefig(outdir / "fig5_event_push_regime.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_error_dist_figure(preds_ppi_ar, preds_ppi_arx, outdir: Path):
    """图 6: 103 个历史起点的 PPI(h=3) 绝对误差变化分布（|e_event| - |e_base|），标出 2024-05 所在位置。"""
    C_PRI, C_RED, C_TEAL, C_AMB = "#1b4353", "#b9382c", "#0f766e", "#d97706"
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.35), constrained_layout=True)
    for ax, pdict, title in [
        (axes[0], preds_ppi_ar, "A. AR(3) 基准：103 起点绝对误差变化分布 (h=3)"),
        (axes[1], preds_ppi_arx, "B. ARX 基准：103 起点绝对误差变化分布 (h=3)"),
    ]:
        df = pdict[3].copy()
        df["d_abs"] = np.abs(df["err_event"]) - np.abs(df["err_base"])
        vals = df["d_abs"].values
        r2405 = df[df["origin_month"] == "2024-05"].iloc[0]
        v2405 = float(r2405["d_abs"])
        pct_imp = float(np.mean(vals < 0) * 100.0)
        med = float(np.median(vals))

        bins = np.linspace(min(-1.0, vals.min() - 0.05), max(1.0, vals.max() + 0.05), 24)
        n_h, edges, patches = ax.hist(vals, bins=bins, edgecolor="white", lw=0.4)
        for patch, left_e, right_e in zip(patches, edges[:-1], edges[1:]):
            patch.set_facecolor(C_TEAL if (left_e + right_e) / 2 < 0 else "#cbd5e1")
        ax.axvline(0, color="#334155", lw=0.9, ls="--")
        ax.axvline(v2405, color=C_RED, lw=1.45, ls="-")
        ymax = max(n_h) * 1.28
        ax.set_ylim(0, ymax)
        ax.annotate(f"2024-05\n({v2405:+.2f}pp)", xy=(v2405, ymax * 0.68),
                    xytext=(v2405 + 0.24, ymax * 0.76),
                    ha="left", fontsize=8.0, fontweight="bold", color=C_RED,
                    arrowprops=dict(arrowstyle="->", color=C_RED, lw=0.8))
        ax.text(0.03, 0.93, f"误差缩小占比: {pct_imp:.1f}%\n中位变化: {med:+.3f}pp",
                transform=ax.transAxes, va="top", ha="left", fontsize=7.6, color=C_PRI,
                bbox=dict(boxstyle="round,pad=0.2", fc="#f8fafc", ec="#cbd5e1", lw=0.5))
        ax.set_title(title, fontsize=9.0, fontweight="bold")
        ax.set_xlabel("绝对误差变化 |e_事件| − |e_基准| (pp，负值=改善)", fontsize=8.0)
        ax.set_ylabel("预测起点数", fontsize=8.0)
        ax.grid(axis="y", ls=":", alpha=0.28)
    fig.savefig(outdir / "fig6_error_dist_202405.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_dosage_loo_figure(df_loo: pd.DataFrame, df_loo_sum: pd.DataFrame, outdir: Path):
    """图 7: 逐次剔除首付调整月后的商品房销售额同比剂量响应（h=12 与 h=21 留一敏感性）。"""
    C_PRI, C_RED, C_TEAL = "#1b4353", "#b9382c", "#0f766e"
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.75), constrained_layout=True)
    for ax, h, panel_lbl in [(axes[0], 12, "A. 12 个月后商品房销售额同比 (h=12)"), (axes[1], 21, "B. 21 个月后商品房销售额同比 (h=21)")]:
        sub = df_loo[df_loo["h"] == h].reset_index(drop=True)
        srow = df_loo_sum[df_loo_sum["h"] == h].iloc[0]
        b_full = float(srow["beta_full"])
        inf_m = str(srow["most_influential_month"])
        y_pos = np.arange(len(sub))
        ax.axvline(0.0, color="#64748b", lw=0.9, ls=":")
        ax.axvline(b_full, color=C_PRI, lw=1.2, ls="--")
        for i, r in sub.iterrows():
            is_inf = str(r["dropped_month"]) == inf_m
            col = C_RED if is_inf else C_TEAL
            xval = float(r["beta_loo"])
            lo, hi = float(r["ci90_lo"]), float(r["ci90_hi"])
            ax.errorbar(
                xval, i, xerr=[[xval - lo], [hi - xval]],
                fmt="o", color=col, ecolor=col, elinewidth=1.5, capsize=3.0,
                markersize=5.4 if is_inf else 4.5, zorder=4
            )
        labels = [f"剔除 {r['dropped_month']} {r['policy_short']}" for _, r in sub.iterrows()]
        ax.set_yticks(y_pos)
        ax.set_yticklabels(labels, fontsize=7.4)
        ax.invert_yaxis()
        ax.set_xlabel("首付每上调 5pp 的响应估计与 90% CI (pp)", fontsize=7.8)
        ax.set_title(
            f"{panel_lbl}\n全样本 {b_full:+.2f}pp (虚线) | 范围 [{srow['loo_min']:+.2f}, {srow['loo_max']:+.2f}] | 最大影响 {inf_m} (红)",
            fontsize=7.6, fontweight="bold", color=C_PRI, pad=4
        )
        ax.grid(axis="x", ls=":", alpha=0.35)
    fig.savefig(outdir / "fig7_dosage_loo_sales.png", dpi=220, bbox_inches="tight")
    plt.close(fig)
