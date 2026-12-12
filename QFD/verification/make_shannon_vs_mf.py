"""Generate comparison metrics & Figure 5: Shannon (Branch A) vs Mallat-Falzon (Branch B)."""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
from scipy.optimize import curve_fit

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
    return 1.0 / (1.0 + c0 * (np.maximum(k, 1e-9) ** (-alpha)))


def r2_score(y, yp):
    return float(1.0 - np.sum((y - yp) ** 2) / np.sum((y - np.mean(y)) ** 2))


def main():
    base = json.load(open(os.path.join(DATA_DIR, "qfpsr_verification_results.json"), encoding="utf-8"))
    exp_d = json.load(open(os.path.join(DATA_DIR, "expanded_qfpsr_results.json"), encoding="utf-8"))
    rd = base["rd_verification"]
    u50 = rd["uav50_5fps_gop3"]

    crfs = u50["crfs"]
    kf = np.array(u50["k_frame"])
    qv = np.array(u50["q"])
    idx_op = np.array([i for i, c in enumerate(crfs) if 32 <= c <= 42])

    # Fit both on full range & active range
    pe_full = (u50["exp"]["beta"], u50["exp"]["gamma"])
    pp_full = (u50["pow"]["c0"], u50["pow"]["alpha"])
    pe_op, _ = curve_fit(Q_exp, kf[idx_op], qv[idx_op], p0=[0.05, 0.5], maxfev=20000)
    pp_op, _ = curve_fit(Q_pow, kf[idx_op], qv[idx_op], p0=[1.1, 0.6], maxfev=20000)

    r2_pow_op = r2_score(qv[idx_op], Q_pow(kf[idx_op], *pp_op))
    r2_exp_op = r2_score(qv[idx_op], Q_exp(kf[idx_op], *pe_op))
    print(f"Active CRF 32-42 R2: Branch A (Exp) = {r2_exp_op:.5f} | Branch B (Pow) = {r2_pow_op:.5f}")
    print(f"Branch A Q(0+) at full-fit = {1.0/(1.0 + pe_full[1]):.4f}, active-fit = {1.0/(1.0 + pe_op[1]):.4f}")

    # 3-panel Figure 5
    fig, axes = plt.subplots(1, 3, figsize=(15.6, 4.8))

    # (a) Boundary behavior (k -> 0) and high-rate saturation (k -> 130)
    k_grid = np.linspace(0.05, 130.0, 400)
    axes[0].scatter(kf, qv, s=50, color="#2c3e50", zorder=5, label="UAVdataset50 實測 (CRF 20–46)")
    axes[0].plot(k_grid, Q_exp(k_grid, *pe_full), color="#7f8c8d", ls="--", lw=2.2,
                 label=f"分支 A：Shannon 高斯指數\n($R^2$={u50['exp']['r2']:.4f}, $Q(0^+)$={1/(1+pe_full[1]):.2f} ≠ 0)")
    axes[0].plot(k_grid, Q_pow(k_grid, *pp_full), color="#c0392b", lw=2.4,
                 label=f"分支 B：Mallat–Falzon 冪律\n($R^2$={u50['pow']['r2']:.4f}, $Q(0^+)$=0)")
    axes[0].scatter([0.0], [1.0 / (1.0 + pe_full[1])], s=85, color="#7f8c8d", marker="X", zorder=6)
    axes[0].annotate(f"非物理截距\n$Q(0^+)$={1/(1+pe_full[1]):.2f}", xy=(0.3, 1/(1+pe_full[1])), xytext=(18, 0.56),
                     arrowprops=dict(arrowstyle="->", color="#555", lw=1.0), fontsize=8.3, color="#444")
    axes[0].annotate("高碼率過早飽和\n(CRF20 偏高至 0.999)", xy=(123, 0.999), xytext=(55, 0.72),
                     arrowprops=dict(arrowstyle="->", color="#555", lw=1.0), fontsize=8.2, color="#444")
    axes[0].set_title(r"(a) 全域率失真曲線與 $k\to 0^+$ 物理邊界對照", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("平均每幀封包數 k（222 B/pkt）", fontsize=10)
    axes[0].set_ylabel("壓縮結構相似性 Y-SSIM (Q)", fontsize=10)
    axes[0].set_xlim(-3, 132)
    axes[0].set_ylim(0.0, 1.04)
    axes[0].grid(True, ls="--", alpha=0.4)
    axes[0].legend(fontsize=8.2, loc="lower right")

    # (b) Table 4-2 Iso-Bandwidth F_tx(Q) comparison (zero-refit vs observed)
    t42 = rd["uav50_table42_isobw"]["rows"]
    q42 = np.array([r["ssim_y"] for r in t42])
    f42 = np.array([r["tx_fps"] for r in t42])
    delta_3 = exp_d["fps_elasticity"]["delta_3"]
    C_vid = 74.65
    F_ref = 5.0
    q_fine = np.linspace(0.75, 0.895, 200)

    k_b = (pp_op[0] * q_fine / (1.0 - q_fine)) ** (1.0 / pp_op[1])
    f_b = F_ref * (C_vid / (F_ref * k_b)) ** (1.0 / delta_3)
    k_a_op = np.log(pe_op[1] * q_fine / (1.0 - q_fine)) / pe_op[0]
    f_a_op = F_ref * (C_vid / (F_ref * k_a_op)) ** (1.0 / delta_3)
    k_a_full = np.log(pe_full[1] * q_fine / (1.0 - q_fine)) / pe_full[0]
    f_a_full = F_ref * (C_vid / (F_ref * k_a_full)) ** (1.0 / delta_3)

    axes[1].scatter(q42, f42, s=60, color="#2c3e50", zorder=6, label="UAVdataset50 表 4-2 實測 (2.0–9.8 fps)")
    axes[1].plot(q_fine, f_b, color="#c0392b", lw=2.4, label="分支 B (CRF32–42): RMSE=0.104 fps, R²=0.998")
    axes[1].plot(q_fine, f_a_op, color="#2980b9", ls="--", lw=2.0, label="分支 A (CRF32–42): RMSE=0.691 fps, R²=0.926")
    axes[1].plot(q_fine, f_a_full, color="#7f8c8d", ls=":", lw=1.9, label="分支 A (CRF20–46): RMSE=1.445 fps, R²=0.675")
    axes[1].set_title("(b) 無損等頻寬 F_tx(Q) 預測偏差（表 4-2 零重擬合）", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("目標畫面結構相似性 Y-SSIM (Q)", fontsize=10)
    axes[1].set_ylabel("對應 TX 幀率 F_tx (fps)", fontsize=10)
    axes[1].set_xlim(0.75, 0.895)
    axes[1].set_ylim(0.5, 11.8)
    axes[1].grid(True, ls="--", alpha=0.4)
    axes[1].legend(fontsize=7.9, loc="upper right")

    # (c) End-to-End 57-point R^2 & per-mode breakdown bar chart
    cats = ["全域整合\n(57 點)", "12/06 盲測\n(48 點)", "Quality\n(CRF=34)", "Balanced\n(CRF=36)", "Perf\n(CRF=38)"]
    r2_a_full = [0.7971, 0.7912, 0.9575, 0.1312, -0.1056]
    r2_a_op = [0.9718, 0.9695, 0.1040, 0.9065, 0.8925]
    r2_b = [0.9902, 0.9902, 0.7946, 0.8883, 0.9751]

    x = np.arange(len(cats))
    w = 0.26
    axes[2].bar(x - w, r2_a_full, width=w, color="#95a5a6", label="分支 A（全段 20–46）")
    axes[2].bar(x, r2_a_op, width=w, color="#3498db", label="分支 A（窄段 32–42）")
    axes[2].bar(x + w, r2_b, width=w, color="#c0392b", label="分支 B（Mallat–Falzon）")
    axes[2].axhline(0.0, color="#222", lw=0.8)
    for xi, va, vb in zip(x, r2_a_op, r2_b):
        axes[2].text(xi, max(va, 0) + 0.02, f"{va:.2f}", ha="center", va="bottom", fontsize=7.5, color="#1f618d")
        axes[2].text(xi + w, vb + 0.02, f"{vb:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#922b21")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(cats, fontsize=8.5)
    axes[2].set_ylabel("決定係數 R²", fontsize=10)
    axes[2].set_ylim(-0.20, 1.15)
    axes[2].set_title("(c) 57 筆場測全系統 R² 與單一模式穩定度", fontsize=11, fontweight="bold")
    axes[2].grid(axis="y", ls="--", alpha=0.4)
    axes[2].legend(fontsize=7.9, loc="lower left")

    fig.suptitle("Shannon 高斯指數（分支 A）vs. Mallat–Falzon 冪律（分支 B）全面比較", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig(os.path.join(FIG_DIR, "fig5_shannon_vs_mallat_falzon.png"))
    plt.close(fig)

    # Also compute R^2 of Branch B on Table 4-2 for exact reporting
    k42_b = (pp_op[0] * q42 / (1.0 - q42)) ** (1.0 / pp_op[1])
    f42_b = F_ref * (C_vid / (F_ref * k42_b)) ** (1.0 / delta_3)
    print(f"Branch B Table 4-2 R2_F = {r2_score(f42, f42_b):.5f}")


if __name__ == "__main__":
    main()
