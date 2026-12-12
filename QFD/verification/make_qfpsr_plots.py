"""Generate 4 publication-grade verification figures for the reframed Q-F-PSR report."""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from scipy.stats import binom, gamma as gamma_dist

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


def Q_exp(k, beta, gamma):
    return 1.0 / (1.0 + gamma * np.exp(-beta * k))


def Q_pow(k, c0, alpha):
    return 1.0 / (1.0 + c0 * (k ** (-alpha)))


def main():
    data = json.load(open(os.path.join(DATA_DIR, "qfpsr_verification_results.json"), encoding="utf-8"))
    rd = data["rd_verification"]
    ch = data["channel_stats"]
    qf = data["qfpsr_verification"]

    # =========================================================================
    # Figure 1: Unified SSIM-to-MSE Rate-Distortion Proof (3 panels)
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.7))

    # (a) UAVdataset50 (480x270, 5 fps, GOP=3)
    u50 = rd["uav50_5fps_gop3"]
    ku = np.array(u50["k_frame"])
    qu = np.array(u50["q"])
    crfs_u = u50["crfs"]
    tr_mask = np.array([i % 2 == 0 for i in range(len(crfs_u))])
    k_grid = np.linspace(2.3, 130.0, 300)

    axes[0].scatter(ku[tr_mask], qu[tr_mask], s=55, color="#1f77b4", zorder=4, label="訓練點 (偶數 CRF)")
    axes[0].scatter(ku[~tr_mask], qu[~tr_mask], s=65, marker="^", color="#ff7f0e", edgecolor="#222", linewidth=0.6, zorder=5, label="跨驗證盲測點 (奇數 CRF)")
    axes[0].plot(k_grid, Q_pow(k_grid, u50["pow"]["c0"], u50["pow"]["alpha"]), color="#c0392b", lw=2.3,
                 label=f"Power-Logistic\n(RMSE={u50['pow']['rmse']:.4f}, R²={u50['pow']['r2']:.4f})")
    axes[0].plot(k_grid, Q_exp(k_grid, u50["exp"]["beta"], u50["exp"]["gamma"]), color="#7f8c8d", ls="--", lw=1.7,
                 label=f"Gaussian Exp-Logistic\n(RMSE={u50['exp']['rmse']:.4f})")
    for c_tag in [20, 32, 36, 42, 46]:
        idx = crfs_u.index(c_tag)
        if c_tag == 20:
            dx, dy = (-36, -12)
        elif c_tag == 46:
            dx, dy = (5, -8)
        else:
            dx, dy = (5, -8)
        axes[0].annotate(f"CRF{c_tag}", (ku[idx], qu[idx]), textcoords="offset points", xytext=(dx, dy), fontsize=8, color="#333")
    axes[0].set_title("(a) UAVdataset50（480×270, GOP=3, 5 fps）", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("平均每幀封包數 k（222 B/pkt）", fontsize=10)
    axes[0].set_ylabel("壓縮結構相似性 Y-SSIM (Q)", fontsize=10)
    axes[0].set_xlim(0, 132)
    axes[0].set_ylim(0.60, 1.00)
    axes[0].grid(True, ls="--", alpha=0.4)
    axes[0].legend(fontsize=8.2, loc="lower right")

    # (b) test_footage.MP4 (320x180, GOP=1 & GOP=2)
    g1 = rd["test_footage_gop1_le50"]
    g2 = rd["test_footage_gop2_le50"]
    k_g = np.linspace(3.5, 70.0, 250)
    axes[1].scatter(g1["k"], g1["q"], s=45, color="#2980b9", marker="o", zorder=4, label="test_footage GOP=1 (CRF 18–50)")
    axes[1].plot(k_g, Q_pow(k_g, g1["pow"]["c0"], g1["pow"]["alpha"]), color="#2980b9", lw=2.1,
                 label=f"GOP=1 Power (RMSE={g1['pow']['rmse']:.4f})")
    axes[1].scatter(g2["k"], g2["q"], s=45, color="#27ae60", marker="s", zorder=4, label="test_footage GOP=2 (CRF 18–50)")
    axes[1].plot(k_g, Q_pow(k_g, g2["pow"]["c0"], g2["pow"]["alpha"]), color="#27ae60", lw=2.1,
                 label=f"GOP=2 Power (RMSE={g2['pow']['rmse']:.4f})")
    axes[1].plot(k_g, Q_exp(k_g, g1["exp"]["beta"], g1["exp"]["gamma"]), color="#7f8c8d", ls=":", lw=1.5,
                 label=f"GOP=1 Exp 基準 (RMSE={g1['exp']['rmse']:.4f})")
    axes[1].set_title("(b) test_footage.MP4（320×180, GOP=1 & 2）", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("平均每幀封包數 k（222 B/pkt）", fontsize=10)
    axes[1].set_ylabel("壓縮結構相似性 Y-SSIM (Q)", fontsize=10)
    axes[1].set_xlim(2, 70)
    axes[1].set_ylim(0.50, 1.00)
    axes[1].grid(True, ls="--", alpha=0.4)
    axes[1].legend(fontsize=8.0, loc="lower right")

    # (c) Log-logit linearization ln(1/Q - 1) vs ln(k)
    for lbl, pts, c0, al, col, mk in [
        ("UAV50 GOP=3 (α=0.63)", (ku, qu), u50["pow"]["c0"], u50["pow"]["alpha"], "#c0392b", "o"),
        ("test_footage GOP=1 (α=2.01)", (np.array(g1["k"]), np.array(g1["q"])), g1["pow"]["c0"], g1["pow"]["alpha"], "#2980b9", "s"),
        ("test_footage GOP=2 (α=1.86)", (np.array(g2["k"]), np.array(g2["q"])), g2["pow"]["c0"], g2["pow"]["alpha"], "#27ae60", "^"),
    ]:
        kx, qx = pts
        lx = np.log(kx)
        ly = np.log(1.0 / qx - 1.0)
        axes[2].scatter(lx, ly, s=38, color=col, marker=mk, zorder=4)
        lgrid = np.linspace(lx.min(), lx.max(), 100)
        axes[2].plot(lgrid, np.log(c0) - al * lgrid, color=col, lw=1.9, label=lbl)
    axes[2].set_title("(c) 雙對數線性化檢驗 ln(1/Q − 1) vs ln(k)", fontsize=11, fontweight="bold")
    axes[2].set_xlabel("ln(k)", fontsize=10)
    axes[2].set_ylabel(r"$\ln(1/Q - 1) = \ln(D(k)/D_0)$", fontsize=10)
    axes[2].grid(True, ls="--", alpha=0.4)
    axes[2].legend(fontsize=8.3, loc="lower left")

    fig.suptitle("SSIM-to-MSE 統一率失真定理跨資料集、跨解析度與跨 GOP 實證檢驗", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig1_ssim_mse_rd_proof.png"))
    plt.close(fig)

    # =========================================================================
    # Figure 2: Why Distance D Fails and PSR + L_b Regime Replaces It
    # =========================================================================
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.6))
    trs = ch["traces"]
    r_pts = [t for t in trs if t["site"] == "11/29"]
    f_pts = [t for t in trs if t["site"] == "12/06"]

    # (a) PSR vs Distance (showing R^2=0.237 failure)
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
    axes[0].annotate("12.3 km\n54.8% vs 94.3%", xy=(12.3, 94.3), xytext=(8.6, 91.5),
                     arrowprops=dict(arrowstyle="->", color="#444", lw=0.9), fontsize=8.2)
    axes[0].annotate("3.9 km 瑞芳 58.0%\nvs 4.9 km 福隆 99.3%", xy=(3.9, 58.0), xytext=(1.3, 62.0),
                     arrowprops=dict(arrowstyle="->", color="#c0392b", lw=0.9), fontsize=8.0, color="#922b21")
    axes[0].set_title("(a) 距離 D 無法跨場域／跨時段預測 PSR", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("幾何距離 D (km)", fontsize=10)
    axes[0].set_ylabel("實測封包成功率 PSR (%)", fontsize=10)
    axes[0].set_ylim(40, 104)
    axes[0].grid(True, ls="--", alpha=0.4)
    axes[0].legend(fontsize=8.2, loc="lower left")

    # (b) Burst Length L_b vs PSR
    axes[1].scatter([t["psr"] * 100 for t in r_pts], [t["L_mean"] for t in r_pts], s=75, color="#c0392b", marker="^", zorder=5, label="11/29 瑞芳")
    axes[1].scatter([t["psr"] * 100 for t in f_pts], [t["L_mean"] for t in f_pts], s=60, color="#2980b9", marker="o", zorder=4, label="12/06 福隆")
    axes[1].axvspan(98.0, 101.0, color="#2ecc71", alpha=0.12)
    axes[1].hlines(ch["L_decay_median"], 43, 98, colors="#e67e22", linestyles="--", lw=2.2, label=f"衰減區中位數 L_b = {ch['L_decay_median']:.2f} (n=10)")
    axes[1].hlines(ch["L_plateau_mean"], 98, 101, colors="#27ae60", linestyles="-", lw=2.6, label=f"平台區均值 L_b = {ch['L_plateau_mean']:.2f} (n=9)")
    axes[1].axvline(98.0, color="#27ae60", ls=":", lw=1.3)
    axes[1].set_title("(b) 改以 PSR 為自變數後 L_b 呈現雙態收斂", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("實測封包成功率 PSR (%)", fontsize=10)
    axes[1].set_ylabel("平均連掉包長度 L_b (packets)", fontsize=10)
    axes[1].set_xlim(43, 101.5)
    axes[1].set_ylim(0, 11.8)
    axes[1].grid(True, ls="--", alpha=0.4)
    axes[1].legend(fontsize=8.2, loc="upper left")

    # (c) Scale-Invariant Scene Complexity CV_k across 3 CRF modes
    cvs = qf["cv_stats"]
    m_names = ["Quality\nCRF=34\n(2.45 fps)", "Balanced\nCRF=36\n(5.00 fps)", "Performance\nCRF=38\n(9.80 fps)"]
    mean_ks = [cvs["quality_crf34"]["mean_k"], cvs["balanced_crf36"]["mean_k"], cvs["performance_crf38"]["mean_k"]]
    cv_vals = [cvs["quality_crf34"]["cv"], cvs["balanced_crf36"]["cv"], cvs["performance_crf38"]["cv"]]
    x = np.arange(3)
    ax2 = axes[2].twinx()
    b = axes[2].bar(x - 0.15, mean_ks, width=0.35, color="#3498db", alpha=0.85, label="平均 k_GOP3 (左軸)")
    l = ax2.plot(x + 0.15, cv_vals, color="#c0392b", marker="D", ms=8, lw=2.2, label="變異係數 CV_k (右軸)")
    for xi, mk, cvv in zip(x, mean_ks, cv_vals):
        axes[2].text(xi - 0.15, mk + 2.0, f"{mk:.1f}", ha="center", va="bottom", fontsize=8.5, color="#1f618d")
        ax2.text(xi + 0.15, cvv + 0.015, f"{cvv:.3f}", ha="center", va="bottom", fontsize=8.8, fontweight="bold", color="#c0392b")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(m_names, fontsize=9)
    axes[2].set_ylabel("平均 GOP 封包需求 k_GOP3", fontsize=10, color="#1f618d")
    ax2.set_ylabel("景物複雜度變異係數 CV_k = σ/μ", fontsize=10, color="#c0392b")
    axes[2].set_ylim(0, 108)
    ax2.set_ylim(0.25, 0.55)
    ax2.axhline(0.42, color="#c0392b", ls=":", alpha=0.6)
    axes[2].set_title("(c) 跨等頻寬模式尺度不變變異係數 CV_k ≈ 0.42", fontsize=11, fontweight="bold")
    axes[2].grid(axis="y", ls="--", alpha=0.35)

    fig.suptitle("為何捨棄距離 D 改以 PSR 為核心變數：通道雙態收斂與景物尺度不變性", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig2_why_psr_replaces_d.png"))
    plt.close(fig)

    # =========================================================================
    # Figure 3: End-to-End Q-F-PSR Proof Across All 19 Real Field Traces
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.2))
    p_grid = np.array(qf["psr_grid"]) * 100.0
    c_sat = np.array(qf["curve_bal_sat_L431"])
    c_0 = np.array(qf["curve_bal_nofec_L431"])

    rows = qf["rows_19"]
    r19 = [r for r in rows if r["site"] == "11/29"]
    f19 = [r for r in rows if r["site"] == "12/06"]

    # (a) F_eff vs PSR (Balanced CRF=36, 5 fps)
    m_oos = qf["metrics_all19_bal_oos_L431"]
    m_reg = qf["metrics_all19_bal_reg"]
    m_0 = qf["metrics_all19_bal_nofec"]

    axes[0].plot(p_grid, c_sat, color="#c0392b", lw=2.5,
                 label=f"Q–F–PSR 解析預測（飽和 FEC, L_b=4.31）\nR²={m_oos['r2']:.4f}, RMSE={m_oos['rmse']:.3f} TX fps")
    axes[0].plot(p_grid, c_0, color="#7f8c8d", ls="--", lw=2.0,
                 label=f"Q–F–PSR 解析預測（無 FEC r=0）\nR²={m_0['r2']:.4f}, RMSE={m_0['rmse']:.3f} TX fps")

    axes[0].scatter([r["psr"] * 100 for r in r19], [r["bal_sat_obs"] for r in r19],
                    s=80, color="#e74c3c", marker="^", edgecolor="#222", lw=0.6, zorder=6, label="11/29 瑞芳實錄（飽和 FEC, n=3）")
    axes[0].scatter([r["psr"] * 100 for r in f19], [r["bal_sat_obs"] for r in f19],
                    s=60, color="#2980b9", marker="o", edgecolor="#222", lw=0.5, zorder=5, label="12/06 福隆實錄（飽和 FEC, n=16）")
    axes[0].scatter([r["psr"] * 100 for r in rows], [r["bal_0_obs"] for r in rows],
                    s=40, color="#95a5a6", marker="x", lw=1.4, zorder=4, label="19 組實錄無 FEC (r=0) 對照")

    axes[0].set_title("(a) 平衡模式（CRF=36, GOP=3）有效 TX 幀率 vs. PSR", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("封包成功率 PSR (%)", fontsize=10.5)
    axes[0].set_ylabel("有效可解碼 TX 幀率 F_eff (fps)", fontsize=10.5)
    ax0_r = axes[0].twinx()
    ax0_r.set_ylim(0, 5.4 * 6)
    ax0_r.set_ylabel("RIFE 6× 顯示幀率 (fps)", fontsize=10, color="#555")
    axes[0].set_xlim(43, 101.5)
    axes[0].set_ylim(0, 5.4)
    axes[0].grid(True, ls="--", alpha=0.4)
    axes[0].legend(fontsize=8.2, loc="upper left")

    # (b) Parity plot across all 3 modes x 19 traces = 57 operating points!
    mq = qf["metrics_all19_qual"]
    mp = qf["metrics_all19_perf"]
    axes[1].plot([0, 10.2], [0, 10.2], "k-", lw=1.4, label="理論完美線 y = x")
    axes[1].fill_between([0, 10.2], [0 - 0.3, 10.2 - 0.3], [0.3, 10.5], color="#2ecc71", alpha=0.12, label="±0.30 TX fps 誤差帶")

    axes[1].scatter([r["qual_obs"] for r in rows], [r["qual_ana_pred"] for r in rows],
                    s=55, color="#8e44ad", marker="s", alpha=0.85,
                    label=f"Quality CRF=34 (n=19, RMSE={mq['rmse']:.3f}, R²={mq['r2']:.3f})")
    axes[1].scatter([r["bal_sat_obs"] for r in rows], [r["bal_reg_pred"] for r in rows],
                    s=60, color="#c0392b", marker="o", alpha=0.9,
                    label=f"Balanced CRF=36 (n=19, RMSE={m_reg['rmse']:.3f}, R²={m_reg['r2']:.3f})")
    axes[1].scatter([r["perf_obs"] for r in rows], [r["perf_ana_pred"] for r in rows],
                    s=60, color="#16a085", marker="^", alpha=0.85,
                    label=f"Performance CRF=38 (n=19, RMSE={mp['rmse']:.3f}, R²={mp['r2']:.3f})")

    axes[1].set_title("(b) 全三模式 × 19 組場測序列（共 57 筆）理論預測 vs. 實測", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("19 組實錄序列回放實測 F_eff (TX fps)", fontsize=10.5)
    axes[1].set_ylabel("Q–F–PSR 閉式方程式預測 F_eff (TX fps)", fontsize=10.5)
    axes[1].set_xlim(0, 10.2)
    axes[1].set_ylim(0, 10.2)
    axes[1].grid(True, ls="--", alpha=0.4)
    axes[1].legend(fontsize=8.2, loc="upper left")

    fig.suptitle("重構後 Q–F–PSR 守恆方程式於 11/29 + 12/06 共 19 組真實無線序列之端到端驗證", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig3_qfpsr_19traces_proof.png"))
    plt.close(fig)

    # =========================================================================
    # Figure 4: Practical Engineering Laws (Iso-Bandwidth & Mode Invariance)
    # =========================================================================
    fig, axes = plt.subplots(1, 2, figsize=(13.8, 5.0))

    # (a) Iso-Bandwidth Q-F Conservation Curve (Table 4-2, PSR=100%)
    t42 = rd["uav50_table42_isobw"]
    trows = t42["rows"]
    q42 = np.array([r["ssim_y"] for r in trows])
    f42 = np.array([r["tx_fps"] for r in trows])
    c0_42, a_42 = t42["pow"]["c0"], t42["pow"]["alpha"]
    q_fine = np.linspace(0.74, 0.90, 200)
    f_fine = 74.65 * ((1.0 - q_fine) / (c0_42 * q_fine)) ** (1.0 / a_42)

    axes[0].plot(q_fine, f_fine, color="#c0392b", lw=2.4,
                 label=f"無損等頻寬守恆律 F_tx(Q)\n(C_video=74.65 pps, RMSE_F={t42['pow']['rmse_F_fps']:.3f} fps)")
    axes[0].scatter(q42, f42, s=55, color="#2980b9", zorder=4, label="UAVdataset50 表 4-2 實測參考點")
    for crf_t, nm, col in [(34.0, "CRF34 高畫質\n(2.45 fps, 0.868)", "#8e44ad"),
                           (36.0, "CRF36 平衡\n(5.00 fps, 0.819)", "#c0392b"),
                           (38.0, "CRF38 高流暢\n(9.80 fps, 0.763)", "#16a085")]:
        pt = [r for r in trows if abs(r["crf"] - crf_t) < 0.05][0]
        axes[0].scatter([pt["ssim_y"]], [pt["tx_fps"]], s=110, color=col, edgecolor="#111", lw=1.0, zorder=6)
        dx, dy = (-52, -26) if crf_t == 34.0 else ((10, 8) if crf_t == 36.0 else (10, -5))
        axes[0].annotate(nm, (pt["ssim_y"], pt["tx_fps"]), textcoords="offset points", xytext=(dx, dy),
                         fontsize=8.3, fontweight="bold", color=col,
                         arrowprops=dict(arrowstyle="->", color=col, lw=0.8))

    axes[0].set_title("(a) 無損端等頻寬模式設計律：Q(F_tx) 與整數 CRF 旋鈕", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("目標畫面結構相似性 Y-SSIM (Q)", fontsize=10.5)
    axes[0].set_ylabel("對應 TX 傳輸幀率 F_tx (fps)", fontsize=10.5)
    axes[0].set_xlim(0.74, 0.90)
    axes[0].set_ylim(0.5, 12.2)
    axes[0].grid(True, ls="--", alpha=0.4)
    axes[0].legend(fontsize=8.5, loc="upper right")

    # (b) 3-Mode Normalized Retention Rate (= P_dec) vs PSR across all 19 traces
    p_s = np.linspace(45.0, 100.0, 60)
    # Retention rate = F_eff / F_tx(100%)
    axes[1].plot(p_s, p_s, "k:", lw=1.3, label="理想極限線 P_dec = PSR (45° 對角線)")

    # Plot analytical retention curves for Balanced
    bal_ret = np.array(qf["curve_bal_sat_L431"]) / max(qf["curve_bal_sat_L431"]) * 100.0
    psr_80 = float(np.interp(80.0, bal_ret, p_grid))
    axes[1].plot(p_grid, bal_ret, color="#c0392b", lw=2.3, label="Q–F–PSR 飽和 FEC 理論存活包絡 (L_b=4.31)")

    axes[1].scatter([r["psr"] * 100 for r in rows], [r["qual_surv"] * 100 for r in rows],
                    s=50, color="#8e44ad", marker="s", alpha=0.85, label="Quality CRF=34 (2.45 fps, 實測存活率)")
    axes[1].scatter([r["psr"] * 100 for r in rows], [r["bal_sat_surv"] * 100 for r in rows],
                    s=55, color="#c0392b", marker="o", alpha=0.85, label="Balanced CRF=36 (5.00 fps, 實測存活率)")
    axes[1].scatter([r["psr"] * 100 for r in rows], [r["perf_surv"] * 100 for r in rows],
                    s=50, color="#16a085", marker="^", alpha=0.85, label="Performance CRF=38 (9.80 fps, 實測存活率)")

    axes[1].axhline(80.0, color="#e67e22", ls="--", lw=1.2)
    axes[1].axvline(psr_80, color="#e67e22", ls="--", lw=1.2)
    axes[1].annotate(f"80% 幀率維持門檻\nPSR_min ≈ {psr_80:.1f}%", xy=(psr_80, 80.0), xytext=(55.0, 85.0),
                     arrowprops=dict(arrowstyle="->", color="#d35400", lw=1.0), fontsize=8.5, fontweight="bold", color="#d35400")

    axes[1].set_title("(b) 飽和 FEC 等頻寬三模式存活率不變性與臨界 PSR 門檻", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("封包成功率 PSR (%)", fontsize=10.5)
    axes[1].set_ylabel("區塊解碼存活率 / 幀率維持率 (%)", fontsize=10.5)
    axes[1].set_xlim(43, 101.5)
    axes[1].set_ylim(30, 104)
    axes[1].grid(True, ls="--", alpha=0.4)
    axes[1].legend(fontsize=8.2, loc="lower right")

    fig.suptitle("Q–F–PSR 方程式之工程設計結論：模式切換律、飽和 FEC 存活不變性與臨界門檻", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig4_qfpsr_operating_manifold.png"))
    plt.close(fig)
    print("Saved 4 figures to", FIG_DIR)


if __name__ == "__main__":
    main()
