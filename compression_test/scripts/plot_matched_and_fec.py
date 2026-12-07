"""Plot SSIM-matched 30fps No-FEC sweep, 5fps TX-Saturating FEC + RIFE 6x, and Theoretical QFD Adaptive GOP."""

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


def save_dual(fig, filename: str):
    for d in ("compression_test/figures", "report/images"):
        os.makedirs(d, exist_ok=True)
        fig.savefig(os.path.join(d, filename))
    plt.close(fig)


def main():
    with open("compression_test/results/uav50_matched_and_fec_results.json", "r", encoding="utf-8") as f:
        res = json.load(f)

    m30 = res["matched_30fps_nofec"]
    f5 = res["tx5fps_fec_saturation"]
    qfd = res["qfd_theoretical"]

    gops = [1, 2, 3, 5, 10, 30]
    colors = {1: "#7f8c8d", 2: "#e74c3c", 3: "#e67e22", 5: "#2ecc71", 10: "#3498db", 30: "#8e44ad"}
    markers = {1: "s", 2: "o", 3: "^", 5: "D", 10: "v", 30: "X"}

    # ------------------------------------------------------------------
    # Fig 1: Quality-Matched 30fps H.265 No-FEC (r=0) GOP Sweep + 11/29 Traces
    # ------------------------------------------------------------------
    psr_strs = sorted(m30["1"]["iid"].keys(), key=float)
    psr_pct = [float(s) * 100.0 for s in psr_strs]

    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8))
    for g in gops:
        d = m30[str(g)]
        lbl = f"GOP={g} (CRF={d['crf']}, {d['avg_bytes']:.0f}B)"
        axes[0].plot(psr_pct, [d["iid"][p]["eff_fps"] for p in psr_strs],
                     marker=markers[g], markersize=4, linewidth=2.0, color=colors[g], label=lbl)
        axes[1].plot(psr_pct, [d["gilbert_L421"][p]["eff_fps"] for p in psr_strs],
                     marker=markers[g], markersize=4, linewidth=2.0, color=colors[g], label=lbl)

    axes[0].set_title("(a) 隨機獨立掉包 (i.i.d., L=1) — 有效 FPS", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("封包成功率 PSR (%)", fontsize=10)
    axes[0].set_ylabel("有效可解碼 FPS (r=0)", fontsize=10)
    axes[0].set_ylim(0, 29)
    axes[0].set_xlim(50, 100.5)
    axes[0].grid(True, linestyle="--", alpha=0.45)

    axes[1].set_title("(b) Gilbert 突發掉包 (L=4.21) — 有效 FPS", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("封包成功率 PSR (%)", fontsize=10)
    axes[1].set_ylabel("有效可解碼 FPS (r=0)", fontsize=10)
    axes[1].set_ylim(0, 29)
    axes[1].set_xlim(50, 100.5)
    axes[1].grid(True, linestyle="--", alpha=0.45)

    gx = np.arange(len(gops))
    tr_cfg = [("0.86km", "0.86 km (PSR=99.92%)", "#27ae60", "o"),
              ("1.5km", "1.5 km (PSR=93.50%, L=7.86)", "#2980b9", "s"),
              ("3.9km", "3.9 km (PSR=58.01%, L=4.21)", "#c0392b", "^")]
    for tk, tlbl, tc, tm in tr_cfg:
        ys = [m30[str(g)]["traces"][tk]["eff_fps"] for g in gops]
        axes[2].plot(gx, ys, marker=tm, linewidth=2.2, color=tc, label=tlbl)
        for xi, yv in zip(gx, ys):
            if tk == "1.5km" and gops[xi] == 1:
                dx, dy = 14, -4
            elif tk == "1.5km" and gops[xi] in (2, 3):
                dx, dy = 0, -12
            else:
                dx, dy = 0, 6
            axes[2].annotate(f"{yv:.1f}", (xi, yv), textcoords="offset points", xytext=(dx, dy), ha="center", fontsize=8)
    axes[2].set_xticks(gx)
    axes[2].set_xticklabels([f"GOP={g}\nCRF={m30[str(g)]['crf']}" for g in gops], fontsize=8.5)
    axes[2].set_title("(c) 11/29 瑞芳實測掉包序列 (r=0)", fontsize=11, fontweight="bold")
    axes[2].set_ylabel("有效可解碼 FPS", fontsize=10)
    axes[2].set_ylim(0, 29)
    axes[2].grid(True, linestyle="--", alpha=0.45)
    axes[2].legend(fontsize=8.5, loc="upper left")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8.8, frameon=True, bbox_to_anchor=(0.35, -0.09))
    fig.suptitle("UAVdataset50 等畫質校準（Y-SSIM ≈ 0.820, 480×270, 30 fps 訊源, 無 FEC r=0）：各 GOP 抗掉包比較", fontsize=12, fontweight="bold", y=1.01)
    plt.tight_layout(rect=[0, 0.08, 1, 0.97])
    save_dual(fig, "uav50_matched_gop_nofec.png")

    # ------------------------------------------------------------------
    # Fig 2: 5 fps TX-Saturating FEC Verification (113 pkts/s -> RIFE 6x = 30 fps)
    # ------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 9.2))
    x = np.arange(len(gops))

    data_pps = [f5[str(g)]["traces_sat_fec"]["0.86km"]["avg_k_per_frame"] * 5.0 for g in gops]
    fec_pps = [f5[str(g)]["traces_sat_fec"]["0.86km"]["avg_r_per_frame"] * 5.0 for g in gops]
    b_d = axes[0, 0].bar(x, data_pps, width=0.58, color="#3498db", edgecolor="#2c3e50", label="GOP 打包後資料需求 (5 fps)")
    b_f = axes[0, 0].bar(x, fec_pps, bottom=data_pps, width=0.58, color="#2ecc71", alpha=0.85, edgecolor="#2c3e50", label="飽和填滿之 RS FEC 冗餘")
    axes[0, 0].axhline(113.0, color="#c0392b", linestyle="--", linewidth=1.8, label="鏈路傳輸上限 (113 pkts/s)")
    axes[0, 0].set_xticks(x)
    axes[0, 0].set_xticklabels([f"GOP={g}\nCRF={f5[str(g)]['crf']}" for g in gops], fontsize=8.8)
    axes[0, 0].set_ylabel("每秒封包數 (pkts/s)", fontsize=10)
    axes[0, 0].set_ylim(0, 168)
    axes[0, 0].set_title("(a) 5 fps 傳輸頻寬拆解與近距離 TX 飽和使用率", fontsize=11, fontweight="bold")
    axes[0, 0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0, 0].legend(fontsize=8.3, loc="upper right")
    for xi, dp, fp_v, g in zip(x, data_pps, fec_pps, gops):
        ov_pct = f5[str(g)]["traces_sat_fec"]["0.86km"]["fec_overhead_pct"]
        lbl = f"{dp:.1f}\n(FEC {ov_pct:.1f}%)" if g > 1 else f"{dp:.1f}\n(超載!)"
        axes[0, 0].text(xi, max(dp + fp_v, 113.0) + 2.5, lbl, ha="center", va="bottom", fontsize=8)

    w = 0.25
    for idx_t, (tk, tlbl, tc) in enumerate([("0.86km", "0.86 km", "#27ae60"), ("1.5km", "1.5 km", "#2980b9"), ("3.9km", "3.9 km", "#c0392b")]):
        y_sat = [f5[str(g)]["traces_sat_fec"][tk]["eff_rife_fps"] for g in gops]
        y_no = [f5[str(g)]["traces_nofec"][tk]["eff_rife_fps"] for g in gops]
        bars = axes[0, 1].bar(x + (idx_t - 1) * w, y_sat, width=w, color=tc, alpha=0.9, edgecolor="#2c3e50", label=f"{tlbl} (TX飽和FEC)")
        axes[0, 1].plot(x + (idx_t - 1) * w, y_no, marker="x", linestyle=":", color=tc, linewidth=1.4, label=f"{tlbl} (r=0 無FEC)" if idx_t == 2 else None)
        for rect, yv in zip(bars, y_sat):
            axes[0, 1].text(rect.get_x() + rect.get_width() / 2, yv + 0.5, f"{yv:.1f}", ha="center", va="bottom", fontsize=7.5)
    axes[0, 1].axhline(30.0, color="#7f8c8d", linestyle=":", linewidth=1.2)
    axes[0, 1].set_xticks(x)
    axes[0, 1].set_xticklabels([f"GOP={g}" for g in gops], fontsize=9)
    axes[0, 1].set_ylabel("RIFE 6× 重建有效 FPS (上限 30)", fontsize=10)
    axes[0, 1].set_ylim(0, 38)
    axes[0, 1].set_title("(b) 11/29 實測鏈路下：TX 飽和 FEC 對 RIFE 輸出幀率之提升", fontsize=11, fontweight="bold")
    axes[0, 1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0, 1].legend(fontsize=7.8, ncol=2, loc="upper left")

    psr5_strs = sorted(f5["1"]["gilbert_L421_sat_fec"].keys(), key=float)
    psr5_pct = [float(s) * 100.0 for s in psr5_strs]
    for g in gops:
        ys_g = [f5[str(g)]["gilbert_L421_sat_fec"][p]["eff_rife_fps"] for p in psr5_strs]
        axes[1, 0].plot(psr5_pct, ys_g, marker=markers[g], markersize=4.5, linewidth=2.1, color=colors[g], label=f"GOP={g}")
    axes[1, 0].set_title("(c) Gilbert (L=4.21) + TX 飽和 FEC：各 GOP 之 RIFE 輸出幀率", fontsize=11, fontweight="bold")
    axes[1, 0].set_xlabel("封包成功率 PSR (%)", fontsize=10)
    axes[1, 0].set_ylabel("RIFE 6× 有效輸出 FPS (上限 30)", fontsize=10)
    axes[1, 0].set_xlim(50, 100.5)
    axes[1, 0].set_ylim(0, 32)
    axes[1, 0].grid(True, linestyle="--", alpha=0.45)
    axes[1, 0].legend(fontsize=8.5, ncol=2, loc="lower right")

    frz_086 = [f5[str(g)]["traces_sat_fec"]["0.86km"]["avg_max_freeze_s"] for g in gops]
    frz_15 = [f5[str(g)]["traces_sat_fec"]["1.5km"]["avg_max_freeze_s"] for g in gops]
    win_s = [f5[str(g)]["traces_sat_fec"]["0.86km"]["gop_window_s"] for g in gops]
    axes[1, 1].bar(x - 0.2, win_s, width=0.25, color="#95a5a6", label="單一 GOP 緩衝延遲 (G/5 秒)")
    axes[1, 1].bar(x + 0.05, frz_086, width=0.25, color="#27ae60", label="0.86 km 最大畫面凍結 (秒)")
    axes[1, 1].bar(x + 0.30, frz_15, width=0.25, color="#2980b9", label="1.5 km 最大畫面凍結 (秒)")
    for xi, wv, f0, f1 in zip(x, win_s, frz_086, frz_15):
        axes[1, 1].text(xi - 0.2, wv + 0.2, f"{wv:.1f}s", ha="center", va="bottom", fontsize=7.5)
        axes[1, 1].text(xi + 0.30, f1 + 0.2, f"{f1:.1f}s", ha="center", va="bottom", fontsize=7.5)
    axes[1, 1].set_xticks(x)
    axes[1, 1].set_xticklabels([f"GOP={g}" for g in gops], fontsize=9)
    axes[1, 1].set_ylabel("秒 (Seconds)", fontsize=10)
    axes[1, 1].set_ylim(0, 16.5)
    axes[1, 1].set_title("(d) 長 GOP 之 MDU 延遲與凍結時間代價（說明為何近距應切回短 GOP）", fontsize=11, fontweight="bold")
    axes[1, 1].grid(axis="y", linestyle="--", alpha=0.4)
    axes[1, 1].legend(fontsize=8.5, loc="upper left")

    fig.suptitle("5 fps TX + RIFE 6× (=30 fps) 飽和 FEC 策略驗證（UAVdataset50, 480×270, 等畫質 Y-SSIM ≈ 0.821）", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_dual(fig, "uav50_5fps_tx_saturation_fec.png")

    # ------------------------------------------------------------------
    # Fig 3: Theoretical QFD RSSI/Distance/PSR & Adaptive GOP Envelope
    # ------------------------------------------------------------------
    curve = qfd["curve"]
    ds = [row["distance_m"] for row in curve]
    rssis = [row["rssi_dbm"] for row in curve]
    psrs = [row["psr_pred"] * 100.0 for row in curve]
    d_knee = qfd["params"]["d_knee_m"]
    rssi_knee = qfd["params"]["rssi_knee_dbm"]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.9))
    ax0_r = axes[0].twinx()
    l1 = axes[0].plot(ds, psrs, color="#2980b9", marker="o", linewidth=2.3, label="理論預測 PSR (%)")
    l2 = ax0_r.plot(ds, rssis, color="#c0392b", linestyle="--", marker="s", markersize=4, linewidth=1.8, label="對數路徑損耗 RSSI (dBm)")
    axes[0].axvline(d_knee, color="#27ae60", linestyle=":", linewidth=2.0)
    axes[0].axvspan(300, d_knee, color="#2ecc71", alpha=0.10, label=f"近端 100% 飽和平台 (D ≤ {d_knee:.0f}m)")
    axes[0].annotate(f"轉折點 D_knee ≈ {d_knee:.0f} m\n(RSSI_knee = {rssi_knee:.1f} dBm)",
                     xy=(d_knee, 100), xytext=(d_knee + 550, 96),
                     arrowprops=dict(arrowstyle="->", color="#27ae60"), fontsize=8.5, color="#1e8449", fontweight="bold")
    axes[0].set_xlabel("距離 D (m)", fontsize=10.5)
    axes[0].set_ylabel("理論封包成功率 PSR (%)", fontsize=10.5, color="#2980b9")
    ax0_r.set_ylabel("預測接收訊號強度 RSSI (dBm)", fontsize=10.5, color="#c0392b")
    axes[0].set_ylim(45, 108)
    ax0_r.set_ylim(-85, -25)
    axes[0].set_title("(a) 理論 QFD 分段線性路徑損耗與飽和平台模型（理論模型）", fontsize=11, fontweight="bold")
    axes[0].grid(True, linestyle="--", alpha=0.4)
    lines = l1 + l2
    axes[0].legend(lines, [l.get_label() for l in lines], loc="lower left", fontsize=8.5)

    for g in [2, 3, 5, 10, 30]:
        ys = [row["gops"][str(g)]["eff_rife_fps"] for row in curve]
        axes[1].plot(ds, ys, marker=markers[g], markersize=4.5, linewidth=2.0, color=colors[g],
                     label=f"GOP={g} (延遲 {g/5:.1f}s)")
    axes[1].axvspan(300, d_knee, color="#2ecc71", alpha=0.08)
    axes[1].axvspan(d_knee, 2500, color="#f1c40f", alpha=0.08)
    axes[1].axvspan(2500, 4200, color="#3498db", alpha=0.08)
    axes[1].text(780, 12, "近距離平台區\n建議 GOP=2–3\n(低延遲 0.4–0.6s\n28–29 RIFE fps)", ha="center", fontsize=8.2,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="#27ae60"))
    axes[1].text(1880, 12, "中距衰減帶\n建議 GOP=5\n(1.0s 視窗\nFEC 44%)", ha="center", fontsize=8.2,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="#d4ac0d"))
    axes[1].text(3350, 12, "遠距弱訊區\n切至 GOP=10\n(FEC 52% 單區塊\n維持 20–25 fps)", ha="center", fontsize=8.2,
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="#2980b9"))
    axes[1].set_xlabel("預估傳輸距離 D (m)", fontsize=10.5)
    axes[1].set_ylabel("RIFE 6× 有效輸出 FPS (上限 30)", fontsize=10.5)
    axes[1].set_ylim(0, 32)
    axes[1].set_xlim(300, 4200)
    axes[1].set_title("(b) 基於理論 QFD 距離／RSSI 之自適應 H.265 GOP 切換包絡線", fontsize=11, fontweight="bold")
    axes[1].grid(True, linestyle="--", alpha=0.45)
    axes[1].legend(fontsize=8.5, loc="lower left")

    fig.suptitle("理論 QFD 模型導引之自適應 H.265 GOP 切換架構（5 fps TX + 飽和 FEC + RIFE 6×，純理論推導）", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_dual(fig, "uav50_qfd_theoretical_adaptive_gop.png")
    print("Generated 3 updated figures in compression_test/figures/ and report/images/")


if __name__ == "__main__":
    main()
