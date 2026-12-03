"""一键主入口：支持 python -m src.run_all [--check-golden]。"""
import argparse
import json
import pandas as pd
from .config import load_config
from .ledger import ReleaseLedger
from .events import load_events
from .panel import build_continuous_panel
from .stage1 import fit_stage1, compute_realtime_stage1_eps
from .lp import run_lp_suite, compute_mde_table, run_asymmetry_wald, run_single_dosage_lp, run_dosage_loo
from .forecast import build_realtime_feature_table, run_strict_oos
from .push import compute_event_push_tables
from .diagnostics import verify_pre_control_audit, verify_oos_audit, check_golden_numbers
from .tables import make_all_figures, make_error_dist_figure, make_dosage_loo_figure

def run_pipeline(check_golden: bool = False, save_golden: bool = False):
    cfg = load_config()
    out_dir = cfg["output_dir"]
    out_dir.mkdir(parents=True, exist_ok=True)

    rel_df = pd.read_csv(cfg["data_dir"] / "releases.csv")
    ledger = ReleaseLedger(rel_df, conservative_shift_days=0)
    ev, ctrl = load_events(cfg["data_dir"])
    panel, coding_summary, snap_df, pre_audit = build_continuous_panel(cfg, ledger, ev, ctrl)
    verify_pre_control_audit(pre_audit)

    coding_summary.to_csv(out_dir / "table_event_coding_summary.csv", index=False, encoding="utf-8-sig")
    pre_audit.to_csv(out_dir / "stage1_pre_control_audit.csv", index=False, encoding="utf-8-sig")

    # Stage 1 (全样本 LP + 滚动实时 OOS eps)
    eps_main, r2_main, n_s1, stage1_tbl = fit_stage1(panel, "re_score_main")
    panel["eps_main"] = eps_main
    eps_rt = compute_realtime_stage1_eps(panel, "re_score_main", alpha_s1=cfg["model"]["ridge_alpha_stage1_oos"])
    stage1_tbl.to_csv(out_dir / "table_stage1_reaction.csv", index=False, encoding="utf-8-sig")

    # LP (三项核心结果变量 + MDE + 非对称 Wald)
    lp_sales = run_lp_suite(panel, "sales_obs", "sales_l0", "re_score_main", "eps_main")
    lp_ind = run_lp_suite(panel, "ind_va_obs", "ind_l0", "re_score_main", "eps_main")
    lp_ppi = run_lp_suite(panel, "ppi_yoy", "ppi_l0", "re_score_main", "eps_main")
    # 以约束落地月 (bite_date) 重估动态响应（预测仍严格按公开日入模）
    eps_bite, r2_bite, _, _ = fit_stage1(panel, "re_score_bite")
    panel["eps_bite"] = eps_bite
    lp_ppi_bite = run_lp_suite(panel, "ppi_yoy", "ppi_l0", "re_score_bite", "eps_bite")
    lp_ppi_bite["C_main"].to_csv(out_dir / "table_lp_ppi_bite_main.csv", index=False, encoding="utf-8-sig")
    lp_ppi_bite["D_expost"].to_csv(out_dir / "table_lp_ppi_bite_expost.csv", index=False, encoding="utf-8-sig")
    df_dose = run_single_dosage_lp(panel)
    df_dose.to_csv(out_dir / "table_dosage_test.csv", index=False, encoding="utf-8-sig")
    df_loo, df_loo_sum = run_dosage_loo(panel, ev)
    df_loo.to_csv(out_dir / "table_dosage_loo.csv", index=False, encoding="utf-8-sig")
    df_loo_sum.to_csv(out_dir / "table_dosage_loo_summary.csv", index=False, encoding="utf-8-sig")
    df_mde = compute_mde_table(lp_ppi, lp_sales, lp_ind)
    df_asym = run_asymmetry_wald(panel, "ppi_yoy", "ppi_l0", "eps_main")

    lp_sales["C_main"].to_csv(out_dir / "table_lp_sales_main.csv", index=False, encoding="utf-8-sig")
    lp_ind["C_main"].to_csv(out_dir / "table_lp_ind_main.csv", index=False, encoding="utf-8-sig")
    lp_ppi["C_main"].to_csv(out_dir / "table_lp_ppi_main.csv", index=False, encoding="utf-8-sig")
    lp_ppi["D_expost"].to_csv(out_dir / "table_lp_ppi_expost.csv", index=False, encoding="utf-8-sig")
    df_mde.to_csv(out_dir / "table_lp_mde.csv", index=False, encoding="utf-8-sig")
    df_asym.to_csv(out_dir / "table_asymmetry_ppi.csv", index=False, encoding="utf-8-sig")

    lp_comp = lp_ppi["A_simple"][["h", "n_obs", "n_event_months", "beta", "pval"]].rename(columns={"beta": "beta_A", "pval": "p_A"})
    for key, sfx in [("B_main_no_conc", "B"), ("C_main", "C"), ("D_expost", "D")]:
        t = lp_ppi[key][["h", "beta", "se", "pval", "p_holm"]].rename(
            columns={"beta": f"beta_{sfx}", "se": f"se_{sfx}", "pval": f"p_{sfx}", "p_holm": f"pholm_{sfx}"}
        )
        lp_comp = lp_comp.merge(t, on="h")
    lp_comp.to_csv(out_dir / "table_lp_ppi_4spec_compare.csv", index=False, encoding="utf-8-sig")

    # 严格零泄露 OOS: 双编码 (score & eps) × 三基准 (AR, ARX, RW)
    rt_main = build_realtime_feature_table(panel, ev, snap_df, eps_rt_series=eps_rt, score_mode="main")
    oos_ppi_ar, preds_ppi_ar, aud_pa = run_strict_oos(rt_main, ledger.label_lookup, cfg, "ppi_yoy", "AR", "score")
    oos_ppi_arx, preds_ppi_arx, aud_px = run_strict_oos(rt_main, ledger.label_lookup, cfg, "ppi_yoy", "ARX", "score")
    oos_ppi_ar_eps, _, aud_pae = run_strict_oos(rt_main, ledger.label_lookup, cfg, "ppi_yoy", "AR", "eps")
    oos_ppi_arx_eps, _, aud_pxe = run_strict_oos(rt_main, ledger.label_lookup, cfg, "ppi_yoy", "ARX", "eps")

    oos_sales_ar, _, aud_sa = run_strict_oos(rt_main, ledger.label_lookup, cfg, "sales_yoy", "AR", "score")
    oos_sales_arx, preds_sales_arx, aud_sx = run_strict_oos(rt_main, ledger.label_lookup, cfg, "sales_yoy", "ARX", "score")
    oos_sales_arx_eps, _, _ = run_strict_oos(rt_main, ledger.label_lookup, cfg, "sales_yoy", "ARX", "eps")

    oos_ind_full, preds_ind_ar, aud_ia = run_strict_oos(rt_main, ledger.label_lookup, cfg, "ind_va_yoy", "AR", "score", ex_covid_eval=False)
    oos_ind_excov, _, _ = run_strict_oos(rt_main, ledger.label_lookup, cfg, "ind_va_yoy", "AR", "score", ex_covid_eval=True)
    oos_ind_arx_full, _, aud_ix = run_strict_oos(rt_main, ledger.label_lookup, cfg, "ind_va_yoy", "ARX", "score", ex_covid_eval=False)
    oos_ind_arx_eps, _, _ = run_strict_oos(rt_main, ledger.label_lookup, cfg, "ind_va_yoy", "ARX", "eps", ex_covid_eval=False)

    for fn, df_o in [
        ("table_oos_strict_ppi_ar.csv", oos_ppi_ar), ("table_oos_strict_ppi_arx.csv", oos_ppi_arx),
        ("table_oos_strict_ppi_ar_eps.csv", oos_ppi_ar_eps), ("table_oos_strict_ppi_arx_eps.csv", oos_ppi_arx_eps),
        ("table_oos_strict_sales_ar.csv", oos_sales_ar), ("table_oos_strict_sales_arx.csv", oos_sales_arx),
        ("table_oos_strict_sales_arx_eps.csv", oos_sales_arx_eps),
        ("table_oos_strict_ind_ar_full.csv", oos_ind_full), ("table_oos_strict_ind_ar_excovid.csv", oos_ind_excov),
        ("table_oos_strict_ind_arx_full.csv", oos_ind_arx_full), ("table_oos_strict_ind_arx_eps.csv", oos_ind_arx_eps),
    ]:
        df_o.to_csv(out_dir / fn, index=False, encoding="utf-8-sig")

    audit_all = pd.concat([aud_pa, aud_px, aud_pae, aud_pxe, aud_sa, aud_sx, aud_ia, aud_ix], ignore_index=True)
    audit_all.to_csv(out_dir / "oos_audit_detail.csv", index=False, encoding="utf-8-sig")
    verify_oos_audit(audit_all, {
        ("ppi_yoy", "AR", "score"): oos_ppi_ar, ("ppi_yoy", "ARX", "score"): oos_ppi_arx,
        ("ppi_yoy", "AR", "eps"): oos_ppi_ar_eps, ("ppi_yoy", "ARX", "eps"): oos_ppi_arx_eps,
        ("sales_yoy", "AR", "score"): oos_sales_ar, ("sales_yoy", "ARX", "score"): oos_sales_arx,
        ("ind_va_yoy", "AR", "score"): oos_ind_full, ("ind_va_yoy", "ARX", "score"): oos_ind_arx_full,
    })

    # 推动量分解与稳健性 (+7天保守日期)
    df_mag, df_ep = compute_event_push_tables(ev, lp_sales, lp_ind, lp_ppi, preds_ppi_ar, preds_ppi_arx, preds_sales_arx, preds_ind_ar)
    df_mag.to_csv(out_dir / "table_event_push_magnitude.csv", index=False, encoding="utf-8-sig")
    df_ep.to_csv(out_dir / "table_episode_overlay_push.csv", index=False, encoding="utf-8-sig")

    ledger_late = ReleaseLedger(rel_df, conservative_shift_days=cfg["model"]["conservative_shift_days"])
    snap_late = pd.DataFrame([ledger_late.snapshot_at(od) for od in panel["origin_date"]])
    rt_late = build_realtime_feature_table(panel, ev, snap_late, eps_rt_series=eps_rt, score_mode="main")
    ta_late, _, _ = run_strict_oos(rt_late, ledger_late.label_lookup, cfg, "ppi_yoy", "AR", "score", horizons=(1, 3, 6), audit_horizons=())
    tx_late, _, _ = run_strict_oos(rt_late, ledger_late.label_lookup, cfg, "ppi_yoy", "ARX", "score", horizons=(1, 3, 6), audit_horizons=())
    ta_late.to_csv(out_dir / "table_oos_date_shift_ar.csv", index=False, encoding="utf-8-sig")
    tx_late.to_csv(out_dir / "table_oos_date_shift_arx.csv", index=False, encoding="utf-8-sig")

    make_all_figures(panel, stage1_tbl, r2_main, lp_sales, lp_ind, lp_ppi,
                     df_asym, oos_sales_ar, oos_sales_arx, oos_ind_full, oos_ind_excov,
                     oos_ppi_ar, oos_ppi_arx, preds_ppi_ar, out_dir)
    make_error_dist_figure(preds_ppi_ar, preds_ppi_arx, out_dir)
    make_dosage_loo_figure(df_loo, df_loo_sum, out_dir)

    # 六项金标准数字
    golden = {
        "stage1_r2": round(float(r2_main), 4),
        "lp_ppi_h21_main_C": round(float(lp_ppi["C_main"].loc[lp_ppi["C_main"]["h"] == 21, "beta"].iloc[0]), 4),
        "oos_ppi_ar_h3_score_imp": round(float(oos_ppi_ar.loc[oos_ppi_ar["h"] == 3, "imp_rmse_pct"].iloc[0]), 3),
        "oos_ppi_arx_h3_eps_imp": round(float(oos_ppi_arx_eps.loc[oos_ppi_arx_eps["h"] == 3, "imp_rmse_pct"].iloc[0]), 3),
        "oos_sales_arx_h3_score_imp": round(float(oos_sales_arx.loc[oos_sales_arx["h"] == 3, "imp_rmse_pct"].iloc[0]), 3),
        "oos_ind_ar_h3_score_imp": round(float(oos_ind_full.loc[oos_ind_full["h"] == 3, "imp_rmse_pct"].iloc[0]), 3),
    }
    if save_golden:
        with open(cfg["golden_path"], "w", encoding="utf-8") as f:
            json.dump(golden, f, indent=2, ensure_ascii=False)
    if check_golden:
        check_golden_numbers(golden, cfg["golden_path"], tol=float(cfg["model"]["golden_tol"]))
        print("GOLDEN CHECK PASS:", golden)

    # 打印关键验收摘要（含 2024-05 实例走账）
    print(f"=== 模块化管线运行成功 | Stage1 R^2 = {r2_main:.3f} (N={n_s1}) ===")
    print("LP PPI h=21 阶梯 (A->B->C->D):", lp_comp[lp_comp["h"] == 21][["n_obs", "beta_A", "p_A", "beta_B", "beta_C", "p_C", "beta_D", "p_D", "pholm_D"]].to_dict(orient="records")[0])
    print("\n[落地月 bite_date 重估 PPI LP (h=12, 21) vs 公开月]:")
    for h_i in [12, 21]:
        rc_p = lp_ppi["C_main"].loc[lp_ppi["C_main"]["h"] == h_i].iloc[0]
        rc_b = lp_ppi_bite["C_main"].loc[lp_ppi_bite["C_main"]["h"] == h_i].iloc[0]
        rd_b = lp_ppi_bite["D_expost"].loc[lp_ppi_bite["D_expost"]["h"] == h_i].iloc[0]
        print(f"  h={h_i}: 公开月主规格={rc_p['beta']:+.3f} (p={rc_p['pval']:.3f}) | 落地月主规格={rc_b['beta']:+.3f} (p={rc_b['pval']:.3f}) | 落地月事后条件={rd_b['beta']:+.3f} (p={rd_b['pval']:.4f}, Holm={rd_b['p_holm']:.3f})")
    print("\n[首付比例留一敏感性检验 (商品房销售额 h=12, 21)]:")
    print(df_loo_sum.to_string(index=False))
    print(df_loo[["h", "dropped_month", "policy_short", "beta_loo", "ci90_lo", "ci90_hi", "pval_loo", "delta_from_full"]].to_string(index=False))
    print("\n[单一金融剂量工具检验 (不硬合成总分)]:")
    print(df_dose.to_string(index=False))
    print("\n[关键 90% 区块重抽样区间核对]:")
    for lbl, df_o, hs in [
        ("PPI AR (score)", oos_ppi_ar, [3, 6, 24]),
        ("PPI AR (eps)", oos_ppi_ar_eps, [3, 6, 24]),
        ("PPI ARX (score)", oos_ppi_arx, [3, 6, 24]),
        ("PPI ARX (eps)", oos_ppi_arx_eps, [3, 6, 24]),
        ("Sales ARX (score)", oos_sales_arx, [3, 24]),
    ]:
        sub_o = df_o[df_o["h"].isin(hs)][["h", "imp_rmse_pct", "boot_ci90_lo", "boot_ci90_hi", "cw_p"]]
        print(lbl, "->", sub_o.to_dict(orient="records"))
    print("MDE (80% power, pp):")
    print(df_mde.to_string(index=False))
    print()
    print("[PPI 双编码(score vs eps) × 双基准(AR vs ARX) + RW(本月不动)]:")
    for lbl, df_o in [("PPI AR (score)", oos_ppi_ar), ("PPI AR (eps)", oos_ppi_ar_eps), ("PPI ARX (score)", oos_ppi_arx), ("PPI ARX (eps)", oos_ppi_arx_eps)]:
        print(lbl)
        print(df_o[df_o["h"].isin([1, 3, 6, 12, 18, 24])][["h", "n_origins", "rmse_rw", "rmse_base", "rmse_event", "imp_rmse_pct", "imp_vs_rw_pct", "cw_p"]].to_string(index=False))
    print()
    print("[商品房销售额 (ARX score & eps) + RW]:")
    for lbl, df_o in [("Sales ARX (score)", oos_sales_arx), ("Sales ARX (eps)", oos_sales_arx_eps)]:
        print(lbl)
        print(df_o[df_o["h"].isin([1, 3, 6, 12, 24])][["h", "n_origins", "rmse_rw", "rmse_base", "rmse_event", "imp_rmse_pct", "imp_vs_rw_pct", "cw_p"]].to_string(index=False))
    print()
    print("[2024-05 月末预测 2024-08 PPI 走账实例]:")
    m2405 = audit_all[(audit_all["origin_month"] == "2024-05") & (audit_all["target_series"] == "ppi_yoy") & (audit_all["policy_feat"] == "score") & (audit_all["horizon"] == 3)]
    print(m2405[["base_model", "origin_date", "target_month", "y_rw", "y_pred_base", "y_pred_event", "y_true", "last_policy_pub", "n_train"]].to_string(index=False))
    print()
    print("[政策类型 × 周期 Regime 叠加分解表]:")
    print(df_ep.to_string(index=False))

def main():
    p = argparse.ArgumentParser(description="中国房地产调控政策动态影响与零泄露预测模块化入口")
    p.add_argument("--check-golden", action="store_true", help="运行后校验六项金标准数字")
    p.add_argument("--save-golden", action="store_true", help="将当前六项金标准数字写入 configs/golden.json")
    args, _ = p.parse_known_args()
    run_pipeline(check_golden=args.check_golden, save_golden=args.save_golden)

if __name__ == "__main__":
    main()
