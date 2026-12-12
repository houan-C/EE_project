"""Update figures 2, 3, 4 for the fully expanded, log-separable Q-F-G-PSR formulation."""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

for fp in [
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Medium.ttc",
    "/usr/share/fonts/noto-cjk/NotoSerifCJK-Regular.ttc",
]:
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK TC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200
plt.rcParams["savefig.bbox"] = "tight"

VERIF_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(VERIF_DIR, "data")
FIG_DIR = os.path.abspath(os.path.join(VERIF_DIR, "..", "figures"))
os.makedirs(FIG_DIR, exist_ok=True)


def main():
    base = json.load(open(os.path.join(DATA_DIR, "qfpsr_verification_results.json"), encoding="utf-8"))
    exp = json.load(open(os.path.join(DATA_DIR, "expanded_qfpsr_results.json"), encoding="utf-8"))

    ch = base["channel_stats"]
    rows = base["qfpsr_verification"]["rows_19"]
    rd = base["rd_verification"]

    g_exp = exp["gop_expansion"]
    f_el = exp["fps_elasticity"]
    ep = exp["explicit_params"]
    ch_law = exp["channel_psr_law"]
    val = exp["validation_57pts"]

    # =========================================================================
    # Figure 2: Distance Failure + Explicit G Expansion + Explicit F Elasticity
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # (a) PSR vs Distance failure
    trs = ch["traces"]
    r_pts = [t for t in trs if t["site"] == "11/29"]
    f_pts = [t for t in trs if t["site"] == "12/06"]
    axes[0].scatter([t["dist_km"] for t in r_pts], [t["psr"] * 100 for t in r_pts], s=75, color="#c0392b", marker="^", zorder=5, label="11/29 瑞芳海岸 (n=3)")
    axes[0].scatter([t["dist_km"] for t in f_pts], [t["psr"] * 100 for t in f_pts], s=60, color="#2980b9", marker="o", zorder=4, label="12/06 福隆海岸 (n=16)")
    ds_all = np.array([t["dist_km"] for t in trs])
    ps_all = np.array([t["psr"] * 100 for t in trs])
    sl, ic = np.polyfit(np.log10(ds_all), ps_all, 1)
    dg = np.linspace(0.8, 13.0, 100)
    axes[0].plot(dg, np.clip(sl * np.log10(dg) + ic, 0, 100), color="#7f8c8d", ls="--", lw=1.8,
                 label=f"對數距離擬合 R² = {ch['r2_psr_vs_log10D_all19']:.2f} (失效)")
    axes[0].annotate("8.5 km\n45.4%–85.7%", xy=(8.5, 45.4), xytext=(9.3, 47.0),
                     arrowprops=dict(arrowstyle="->", color="#444", lw=0.9), fontsize=8.2)
    axes[0].annotate("12.3 km\n54.8% vs 94.3%", xy=(12.3, 94.3), xytext=(8.5, 91.2),
                     arrowprops=dict(arrowstyle="->", color="#444", lw=0.9), fontsize=8.2)
    axes[0].set_title("(a) 距離 D 無法跨場域預測 PSR", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("幾何距離 D (km)", fontsize=10)
    axes[0].set_ylabel("實測封包成功率 PSR (%)", fontsize=10)
    axes[0].set_ylim(40, 104)
    axes[0].grid(True, ls="--", alpha=0.4)
    axes[0].legend(fontsize=8.2, loc="lower left")

    # (b) Explicit G expansion: k_avg(G) = k_I * (1 + (G-1)*eta_P) / G
    gops = np.array(g_exp["gops"])
    g_fine = np.linspace(1.0, 30.5, 200)
    for key, col, mk, lbl_pfx in [
        ("5fps", "#c0392b", "o", "5 fps (UAV50 表 6-3)"),
        ("30fps", "#2980b9", "s", "30 fps (UAV50 表 6-2)"),
    ]:
        gd = g_exp[key]
        kI, eta = gd["k_I"], gd["eta_P"]
        axes[1].scatter(gops, gd["obs"], s=55, color=col, marker=mk, zorder=5, label=f"{lbl_pfx} 實測")
        axes[1].plot(g_fine, kI * (1.0 + (g_fine - 1.0) * eta) / g_fine, color=col, lw=2.1,
                     label=f"顯式 G 展開 (η_P={eta:.3f}, R²={gd['r2']:.4f})")
    axes[1].set_title("(b) 顯式 GOP 展開：[1+(G−1)η_P]/G", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("編碼群組長度 G (frames / GOP)", fontsize=10)
    axes[1].set_ylabel("平均每幀封包數 k (Y-SSIM ≈ 0.82)", fontsize=10)
    axes[1].set_xlim(0.2, 31.2)
    axes[1].set_ylim(0, 31.5)
    axes[1].grid(True, ls="--", alpha=0.4)
    axes[1].legend(fontsize=8.0, loc="upper right")

    # (c) Explicit FPS Elasticity delta_G: pps vs F_tx on log-log
    fx = np.array(f_el["fps"])
    f_fine = np.linspace(4.5, 33.0, 100)
    for key, d_val, col, mk, name in [
        ("pps_g1", f_el["delta_1"], "#2980b9", "s", "GOP=1 (All-Intra)"),
        ("pps_g3", f_el["delta_3"], "#c0392b", "o", "GOP=3 (差分壓縮)"),
    ]:
        yv = np.array(f_el[key])
        coef = np.polyfit(np.log(fx), np.log(yv), 1)
        axes[2].scatter(fx, yv, s=60, color=col, marker=mk, zorder=5)
        axes[2].plot(f_fine, np.exp(coef[1]) * (f_fine ** coef[0]), color=col, lw=2.2,
                     label=f"{name}: δ_G = {d_val:.3f}")
    axes[2].set_xscale("log")
    axes[2].set_yscale("log")
    axes[2].set_xticks([5, 10, 30])
    axes[2].set_xticklabels(["5", "10", "30"])
    axes[2].set_yticks([50, 100, 200, 500])
    axes[2].set_yticklabels(["50", "100", "200", "500"])
    axes[2].set_title("(c) 幀率資料彈性指數 δ_G (Q = 0.820)", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("發送幀率 F_tx (fps, 對數軸)", fontsize=10)
    axes[2].set_ylabel("純視訊總封包率 R_vid (pps, 對數軸)", fontsize=10)
    axes[2].grid(True, which="both", ls="--", alpha=0.35)
    axes[2].legend(fontsize=8.5, loc="upper left")

    fig.suptitle("為何捨棄距離 D 並顯式展開 Q 與 G：GOP 內部縮放律與幀率彈性指數實證", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_why_psr_replaces_d.png"))
    plt.close(fig)

    # =========================================================================
    # Figure 3: 4-Term Log-Separable Q-F-G-PSR Verification Across 19 Traces
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))
    gamma_all = ch_law["gamma_all19"]
    p_line = np.linspace(0.44, 1.00, 120)

    r19 = [r for r in rows if r["site"] == "11/29"]
    f19 = [r for r in rows if r["site"] == "12/06"]

    # (a) 3 modes curves F_eff = F_tx(Q,G) * PSR^gamma_ch vs 19 traces
    pm = val["per_mode"]
    specs = [
        ("Quality(CRF=34)", "qual_obs", "#8e44ad", "s", "Quality CRF=34 (2.45 fps)"),
        ("Balanced(CRF=36)", "bal_sat_obs", "#c0392b", "o", "Balanced CRF=36 (5.00 fps)"),
        ("Perf(CRF=38)", "perf_obs", "#16a085", "^", "Performance CRF=38 (9.80 fps)"),
    ]
    for nm, obs_k, col, mk, label in specs:
        f_exp = pm[nm]["f_tx_expanded"]
        f_act = pm[nm]["f_tx_actual"]
        axes[0].plot(p_line * 100, f_exp * (p_line ** gamma_all), color=col, lw=2.2,
                     label=f"{label}\n對數分離公式 (R²={pm[nm]['r2_expanded']:.3f} / 實際上限 {pm[nm]['r2_actual_ftx']:.3f})")
        axes[0].scatter([r["psr"] * 100 for r in rows], [r[obs_k] for r in rows],
                        s=46, color=col, marker=mk, edgecolor="#222", lw=0.4, alpha=0.88, zorder=5)

    axes[0].set_title("(a) 三模式對數分離主方程式 F_eff(Q, G=3, PSR) vs. 19 組實測", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("封包成功率 PSR (%)", fontsize=10.5)
    axes[0].set_ylabel("有效可解碼 TX 幀率 F_eff (fps)", fontsize=10.5)
    ax0_r = axes[0].twinx()
    ax0_r.set_ylim(0, 10.8 * 6)
    ax0_r.set_ylabel("RIFE 6× 顯示幀率 (fps)", fontsize=10, color="#555")
    axes[0].set_xlim(43, 101.5)
    axes[0].set_ylim(0, 10.8)
    axes[0].grid(True, ls="--", alpha=0.4)
    axes[0].legend(fontsize=8.0, loc="upper left")

    # (b) Parity Plot: Expanded 4-term Log-Separable Formula (57 pts)
    axes[1].plot([0, 10.5], [0, 10.5], "k-", lw=1.4, label="理論完美線 y = x")
    axes[1].fill_between([0, 10.5], [-0.35, 10.15], [0.35, 10.85], color="#2ecc71", alpha=0.12, label="±0.35 TX fps 誤差帶")

    for nm, obs_k, col, mk, label in specs:
        f_exp = pm[nm]["f_tx_expanded"]
        obs_v = np.array([r[obs_k] for r in rows])
        pred_v = f_exp * (np.array([r["psr"] for r in rows]) ** gamma_all)
        axes[1].scatter(obs_v, pred_v, s=54, color=col, marker=mk, alpha=0.88,
                        label=f"{nm}: 展開式預測 (RMSE={pm[nm]['rmse_expanded']:.3f})")

    axes[1].text(0.55, 6.2,
                 f"全 57 筆點跨模式整合驗算：\n"
                 f"• 純展開無重擬合：R² = {val['expanded_all57_r2']:.4f}, RMSE = {val['expanded_all57_rmse']:.3f} fps\n"
                 f"• 11/29 盲測 12/06 (48點)：R² = {val['expanded_1206_48pts_blind_r2']:.4f}, RMSE = {val['expanded_1206_48pts_blind_rmse']:.3f}\n"
                 f"• 含實際排程上限：R² = {val['actual_ftx_all57_r2']:.4f}, RMSE = {val['actual_ftx_all57_rmse']:.3f} fps",
                 fontsize=8.3, bbox=dict(boxstyle="round,pad=0.4", fc="#f8f9f9", ec="#bdc3c7"))

    axes[1].set_title("(b) 全 57 筆操作點（3 模式 × 19 場測）展開式預測 vs. 實測", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("19 組實錄序列回放實測 F_eff (TX fps)", fontsize=10.5)
    axes[1].set_ylabel("展開式 Q–F–G–PSR 預測 F_eff (TX fps)", fontsize=10.5)
    axes[1].set_xlim(0, 10.5)
    axes[1].set_ylim(0, 10.5)
    axes[1].grid(True, ls="--", alpha=0.4)
    axes[1].legend(fontsize=8.1, loc="lower right")

    fig.suptitle("完全展開對數分離 Q–F–G–PSR 守恆方程式：全 19 組實錄端到端驗證", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_qfpsr_19traces_proof.png"))
    plt.close(fig)

    # =========================================================================
    # Figure 4: Engineering Conclusions (Zero-Refit Table 4-2 & Pure PSR^gamma)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0))

    # (a) Zero-refit Table 4-2 prediction from expanded (c0_I, alpha, eta_P, delta_3)
    t42 = rd["uav50_table42_isobw"]["rows"]
    q42 = np.array([r["ssim_y"] for r in t42])
    f42 = np.array([r["tx_fps"] for r in t42])
    g_fac = (1.0 + 2.0 * ep["eta_P_5"]) / 3.0
    q_fine = np.linspace(0.74, 0.90, 200)
    k_q_fine = g_fac * (ep["c0_I"] * q_fine / (1.0 - q_fine)) ** (1.0 / ep["alpha_op"])
    f_fine = ep["F_ref"] * (ep["C_vid"] / (ep["F_ref"] * k_q_fine)) ** (1.0 / ep["delta_3"])

    axes[0].plot(q_fine, f_fine, color="#c0392b", lw=2.4,
                 label=f"無損展開式 F_tx(Q, G=3)（零對表4-2重擬合）\nRMSE_F = {ep['t42_rmse_fps']:.3f} fps")
    axes[0].scatter(q42, f42, s=55, color="#2980b9", zorder=4, label="UAVdataset50 表 4-2 實測參考點")
    for crf_t, nm, col in [(34.0, "CRF34 高畫質\n(2.45 fps, 0.868)", "#8e44ad"),
                           (36.0, "CRF36 平衡\n(5.00 fps, 0.819)", "#c0392b"),
                           (38.0, "CRF38 高流暢\n(9.80 fps, 0.763)", "#16a085")]:
        pt = [r for r in t42 if abs(r["crf"] - crf_t) < 0.05][0]
        axes[0].scatter([pt["ssim_y"]], [pt["tx_fps"]], s=110, color=col, edgecolor="#111", lw=1.0, zorder=6)
        dx, dy = (-52, -26) if crf_t == 34.0 else ((10, 8) if crf_t == 36.0 else (10, -5))
        axes[0].annotate(nm, (pt["ssim_y"], pt["tx_fps"]), textcoords="offset points", xytext=(dx, dy),
                         fontsize=8.3, fontweight="bold", color=col,
                         arrowprops=dict(arrowstyle="->", color=col, lw=0.8))

    axes[0].set_title("(a) 無損端等頻寬模式交換律：F_tx(Q, G=3) 零重擬合預測", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("目標畫面結構相似性 Y-SSIM (Q)", fontsize=10.5)
    axes[0].set_ylabel("對應 TX 傳輸幀率 F_tx (fps)", fontsize=10.5)
    axes[0].set_xlim(0.74, 0.90)
    axes[0].set_ylim(0.5, 12.2)
    axes[0].grid(True, ls="--", alpha=0.4)
    axes[0].legend(fontsize=8.3, loc="upper right")

    # (b) Pure Channel Power Law P_dec = PSR^gamma_ch across all 3 modes
    axes[1].plot(p_line * 100, p_line * 100, "k:", lw=1.3, label="理想極限線 P_dec = PSR (γ_ch = 1.0)")
    axes[1].plot(p_line * 100, (p_line ** gamma_all) * 100, color="#c0392b", lw=2.5,
                 label=f"純通道冪律 P_dec = PSR^{gamma_all:.2f}\n(全 19 組 R² = {ch_law['surv_r2_all19']:.4f}, RMSE = {ch_law['surv_rmse_all19']*100:.2f}%)")

    axes[1].scatter([r["psr"] * 100 for r in rows], [r["qual_surv"] * 100 for r in rows],
                    s=50, color="#8e44ad", marker="s", alpha=0.85, label="Quality CRF=34 (2.45 fps 實測存活率)")
    axes[1].scatter([r["psr"] * 100 for r in rows], [r["bal_sat_surv"] * 100 for r in rows],
                    s=55, color="#c0392b", marker="o", alpha=0.85, label="Balanced CRF=36 (5.00 fps 實測存活率)")
    axes[1].scatter([r["psr"] * 100 for r in rows], [r["perf_surv"] * 100 for r in rows],
                    s=50, color="#16a085", marker="^", alpha=0.85, label="Performance CRF=38 (9.80 fps 實測存活率)")

    psr_80 = (0.80 ** (1.0 / gamma_all)) * 100.0
    axes[1].axhline(80.0, color="#e67e22", ls="--", lw=1.2)
    axes[1].axvline(psr_80, color="#e67e22", ls="--", lw=1.2)
    axes[1].annotate(f"80% 幀率維持門檻\nPSR_min = 0.8^(1/{gamma_all:.2f}) = {psr_80:.1f}%",
                     xy=(psr_80, 80.0), xytext=(50.0, 86.0),
                     arrowprops=dict(arrowstyle="->", color="#d35400", lw=1.0), fontsize=8.5, fontweight="bold", color="#d35400")

    axes[1].set_title("(b) 純 PSR 通道冪律與三模式存活不變性", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("封包成功率 PSR (%)", fontsize=10.5)
    axes[1].set_ylabel("區塊解碼存活率 / 幀率維持率 (%)", fontsize=10.5)
    axes[1].set_xlim(43, 101.5)
    axes[1].set_ylim(30, 104)
    axes[1].grid(True, ls="--", alpha=0.4)
    axes[1].legend(fontsize=8.1, loc="lower right")

    fig.suptitle("對數分離 Q–F–G–PSR 方程式之工程設計律與臨界通道門檻", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig4_qfpsr_operating_manifold.png"))
    plt.close(fig)

    for z in [0.95, 0.90, 0.80, 0.70, 0.50]:
        p_req = (z ** (1.0 / gamma_all)) * 100.0
        print(f"Retention {int(z*100):2d}% (RIFE {29.3*z:4.1f} fps): PSR_min = {p_req:.2f}%")
    print("Updated figs 2, 3, 4 cleanly!")


if __name__ == "__main__":
    main()
