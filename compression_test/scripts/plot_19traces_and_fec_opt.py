"""Plot 19-trace environment/L analysis and constant-L (PSR, r) optimization + r_opt vs r_sat synthesis."""

import json
import os
import re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

for fp in [
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Medium.ttc",
]:
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK TC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200
plt.rcParams["savefig.bbox"] = "tight"


def save_dual(fig, name: str):
    for d in ("compression_test/figures", "report/images"):
        os.makedirs(d, exist_ok=True)
        fig.savefig(os.path.join(d, name))
    plt.close(fig)


def parse_km(dist_str: str) -> float:
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)", dist_str)
    return float(m.group(1)) if m else 0.0


def main():
    data = json.load(open("compression_test/results/uav50_19traces_and_fec_opt.json", encoding="utf-8"))
    traces = data["real_19traces"]
    L_stats = data["L_stats"]
    L_rep = L_stats["L_rep_degraded_median"]
    r_sat = data["r_sat_5fps_g5"]
    land5 = data["landscape_5fps_g5"]
    L_sens = data["L_sensitivity"]

    # ------------------------------------------------------------------
    # Fig A: 19 Field Traces — Distance vs PSR (Env/Time impact) + PSR vs L
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.0))
    ruif = [t for t in traces if "11/29" in t["location"]]
    newl = [t for t in traces if "12/06" in t["location"]]

    axes[0].scatter([parse_km(t["distance"]) for t in ruif], [t["psr"] for t in ruif],
                    s=85, marker="^", color="#c0392b", edgecolor="#2c3e50", zorder=5, label="11/29 瑞芳海岸")
    axes[0].scatter([parse_km(t["distance"]) for t in newl], [t["psr"] for t in newl],
                    s=75, marker="o", color="#2980b9", edgecolor="#2c3e50", zorder=5, label="12/06 福隆海岸（至 12.3 km）")
    for t in ruif:
        off_xy = (-32, -16) if "1.5" in t["distance"] else (8, -6)
        axes[0].annotate(f"{t['distance']}\n({t['psr']:.1f}%)", (parse_km(t["distance"]), t["psr"]),
                         textcoords="offset points", xytext=off_xy, fontsize=8, color="#922b21")
    for idx_k, km_lbl, xy_pt in [(0, "4.9 km 仍達\n99.3%", (4.9, 99.3)), (1, "8.5 km 同點擺盪\n(45%–86%)", (8.5, 66)), (2, "12.3 km 數分鐘內\n54.8% ↔ 94.3%", (12.3, 75))]:
        axes[0].annotate(km_lbl, xy_pt, textcoords="offset points", xytext=(-18, -28 if idx_k == 0 else 8),
                         ha="center", fontsize=8, color="#1f618d",
                         bbox=dict(boxstyle="round,pad=0.22", facecolor="#ebf5fb", edgecolor="#2980b9", alpha=0.85))
    axes[0].set_xlabel("實測距離 (km)", fontsize=10.5)
    axes[0].set_ylabel("封包成功率 PSR (%)", fontsize=10.5)
    axes[0].set_title("(a) 不同測試場域下：距離與 PSR 非線性單調關係", fontsize=11, fontweight="bold")
    axes[0].set_xlim(0, 13.5)
    axes[0].set_ylim(38, 106)
    axes[0].grid(True, linestyle="--", alpha=0.45)
    axes[0].legend(fontsize=8.8, loc="lower left")

    axes[1].scatter([t["psr"] for t in ruif], [t["mean_L"] for t in ruif],
                    s=85, marker="^", color="#c0392b", edgecolor="#2c3e50", zorder=5, label="11/29 瑞芳海岸")
    axes[1].scatter([t["psr"] for t in newl], [t["mean_L"] for t in newl],
                    s=75, marker="o", color="#2980b9", edgecolor="#2c3e50", zorder=5, label="12/06 福隆海岸")
    axes[1].axvspan(98, 102, color="#2ecc71", alpha=0.10)
    axes[1].axvspan(40, 98, color="#f39c12", alpha=0.07)
    axes[1].axhline(L_rep, color="#e67e22", linestyle="--", linewidth=1.9,
                    label=f"衰減區中位平均連掉包 L = {L_rep:.2f}（均值 {L_stats['L_degraded_mean']:.2f}）")
    axes[1].axhline(L_stats["L_highpsr_mean"], color="#27ae60", linestyle=":", linewidth=1.8,
                    label=f"高成功率平台均值 L = {L_stats['L_highpsr_mean']:.2f}（近似孤立掉包）")
    axes[1].set_xlabel("封包成功率 PSR (%)", fontsize=10.5)
    axes[1].set_ylabel("平均連續掉包長度 L (packets)", fontsize=10.5)
    axes[1].set_title("(b) 19 組實測序列之 PSR 與平均連掉包長度 L 分佈特性", fontsize=11, fontweight="bold")
    axes[1].set_xlim(42, 101.5)
    axes[1].set_ylim(0, 14.2)
    axes[1].grid(True, linestyle="--", alpha=0.45)
    axes[1].legend(fontsize=8.3, loc="upper right")

    fig.suptitle("11/29 瑞芳海岸與 12/06 福隆海岸共 19 組外場實測序列：環境影響與連掉包長度 L 規律", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_dual(fig, "uav50_19traces_env_L.png")

    # ------------------------------------------------------------------
    # Fig B: Constant-L (PSR, r) Curves + L sensitivity + Constant r_sat≈50 Boost on 19 Traces
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.5))

    sel_psrs = ["0.55", "0.65", "0.75", "0.85", "0.93", "0.99"]
    p_colors = {"0.55": "#c0392b", "0.65": "#e67e22", "0.75": "#d4ac0d", "0.85": "#27ae60", "0.93": "#2980b9", "0.99": "#8e44ad"}
    for p in sel_psrs:
        r_map = land5[p]["by_r"]
        rs = sorted([int(k) for k in r_map.keys()])
        fps_r = [r_map[str(r)]["eff_rife_fps"] for r in rs]
        ropt = land5[p]["r_opt"]
        rk = land5[p]["r_knee"]
        axes[0, 0].plot(rs, fps_r, marker=".", markersize=5, linewidth=2.0, color=p_colors[p],
                        label=f"PSR={float(p)*100:.0f}% (r_knee={rk}, r_opt={ropt})")
        axes[0, 0].scatter([ropt], [r_map[str(ropt)]["eff_rife_fps"]], s=55, color=p_colors[p], edgecolor="black", zorder=6)

    axes[0, 0].axvline(r_sat, color="#145a32", linestyle="--", linewidth=2.2, label=f"實務單一定值 r_sat ≈ {r_sat:.0f} (113 - 63.2)")
    axes[0, 0].axvspan(r_sat - 6, r_sat + 6, color="#27ae60", alpha=0.10)
    axes[0, 0].text(114, 24.5, "單向傳輸無 RX 回傳\n無法動態查表 r(PSR)\n→ 改採飽和冗餘 r ≈ 50\n兼具近距無損與遠距峰值",
                    ha="center", fontsize=8.3, color="#145a32",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.92, edgecolor="#27ae60"))
    axes[0, 0].set_title(f"(a) 固定 L = {L_rep:.2f} 下各 PSR 之冗餘度 r vs RIFE 有效幀率 (GOP=5)", fontsize=11, fontweight="bold")
    axes[0, 0].set_xlabel("每個 GOP 附加 RS 冗餘封包數 r", fontsize=10)
    axes[0, 0].set_ylabel("RIFE 6× 有效輸出 FPS (上限 30)", fontsize=10)
    axes[0, 0].set_xlim(0, 162)
    axes[0, 0].set_ylim(0, 32)
    axes[0, 0].grid(True, linestyle="--", alpha=0.45)
    axes[0, 0].legend(fontsize=7.8, loc="lower right", ncol=1)

    l_colors = {"1.0": "#7f8c8d", "2.5": "#2980b9", str(L_rep): "#e67e22", "8.0": "#c0392b"}
    for lv in ["1.0", "2.5", str(L_rep), "8.0"]:
        r_map = L_sens[lv]["0.85"]["by_r"]
        rs = sorted([int(k) for k in r_map.keys()])
        ys = [r_map[str(r)]["eff_rife_fps"] for r in rs]
        ropt = L_sens[lv]["0.85"]["r_opt"]
        axes[0, 1].plot(rs, ys, linewidth=2.0, color=l_colors[lv], label=f"L = {lv} (r_opt = {ropt})")
    axes[0, 1].axvline(r_sat, color="#145a32", linestyle="--", linewidth=1.8, label=f"單一定值 r_sat ≈ {r_sat:.0f}")
    axes[0, 1].set_title("(b) 不同連掉包長度 L 對最佳化曲線之敏感度比較（PSR = 85%）", fontsize=11, fontweight="bold")
    axes[0, 1].set_xlabel("每個 GOP 附加 RS 冗餘封包數 r", fontsize=10)
    axes[0, 1].set_ylabel("RIFE 6× 有效輸出 FPS", fontsize=10)
    axes[0, 1].set_xlim(0, 125)
    axes[0, 1].set_ylim(0, 32)
    axes[0, 1].grid(True, linestyle="--", alpha=0.45)
    axes[0, 1].legend(fontsize=8.5, loc="lower right")

    # Sort all 19 real traces by PSR ascending
    tr_sorted = sorted(traces, key=lambda t: t["psr"])
    tx_idx = np.arange(len(tr_sorted))
    short_names = [f"{t['distance'].replace(' (#','#').replace(')','')} ({t['psr']:.0f}%)" for t in tr_sorted]

    y_r0 = np.array([t["fps5_g5_r0"]["rife_fps"] for t in tr_sorted])
    y_ropt = np.array([t["fps5_g5_ropt"]["rife_fps"] for t in tr_sorted])
    y_rsat = np.array([t["fps5_g5_rsat"]["rife_fps"] for t in tr_sorted])

    axes[1, 0].plot(tx_idx, y_r0, marker="x", linestyle=":", color="#7f8c8d", linewidth=1.8, label="無 FEC (r = 0)")
    axes[1, 0].plot(tx_idx, y_rsat, marker="^", markersize=6.5, color="#27ae60", linewidth=2.4, label=f"單一固定飽和 FEC (r_sat ≈ {r_sat:.0f}，無須 RX 回傳)")
    axes[1, 0].plot(tx_idx, y_ropt, marker="o", linestyle="none", markersize=6.8, markerfacecolor="none", markeredgecolor="#c0392b", markeredgewidth=1.6, label="理論上界（已知 PSR 事後最佳 r_opt）")
    axes[1, 0].set_xticks(tx_idx)
    axes[1, 0].set_xticklabels(short_names, rotation=45, ha="right", fontsize=7.5)
    axes[1, 0].set_ylabel("RIFE 6× 有效輸出 FPS", fontsize=10)
    axes[1, 0].set_ylim(0, 32.5)
    axes[1, 0].set_title("(c) 19 組實錄序列下：單一固定 FEC (r_sat ≈ 50) 與無 FEC 及理論上界比較", fontsize=11, fontweight="bold")
    axes[1, 0].grid(True, linestyle="--", alpha=0.45)
    axes[1, 0].legend(fontsize=8.2, loc="lower right")

    boost = np.maximum(0.0, y_rsat - y_r0)
    axes[1, 1].bar(tx_idx, y_r0, width=0.62, color="#bdc3c7", edgecolor="#566573", label="無 FEC 基準 FPS (r = 0)")
    axes[1, 1].bar(tx_idx, boost, bottom=y_r0, width=0.62, color="#2ecc71", edgecolor="#1e8449", label="加入固定 r ≈ 50 FEC 之淨幀率提升 (+FPS)")
    for i_b, (b0, bg, tot) in enumerate(zip(y_r0, boost, y_rsat)):
        if bg >= 5.0:
            axes[1, 1].text(i_b, tot + 0.6, f"+{bg:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#145a32")
    axes[1, 1].set_xticks(tx_idx)
    axes[1, 1].set_xticklabels(short_names, rotation=45, ha="right", fontsize=7.5)
    axes[1, 1].set_ylabel("RIFE 6× 有效輸出 FPS", fontsize=10)
    axes[1, 1].set_ylim(0, 33.5)
    axes[1, 1].set_title("(d) 固定飽和 FEC (r_sat ≈ 50) 對 19 組實測序列之幀率淨提升效果", fontsize=11, fontweight="bold")
    axes[1, 1].grid(axis="y", linestyle="--", alpha=0.45)
    axes[1, 1].legend(fontsize=8.2, loc="upper left")

    fig.suptitle("UAVdataset50 (480×270, 5 fps TX + RIFE 6×) 基於固定 L 與 PSR 之單一固定 r_sat ≈ 50 FEC 實錄驗證", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_dual(fig, "uav50_fec_psr_l_and_rsat.png")
    print("Generated uav50_19traces_env_L.png and uav50_fec_psr_l_and_rsat.png")


if __name__ == "__main__":
    main()
