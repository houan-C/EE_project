"""Plot UAVdataset50 Table 4-1 and Section 6.3 GOP/PSR/Gilbert/Trace results."""

import json
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

# Register Traditional Chinese fonts explicitly so Matplotlib finds glyphs inside .ttc collections
for fp in [
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Medium.ttc",
    "/usr/share/fonts/noto-cjk/NotoSerifCJK-Regular.ttc",
]:
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)

# Configure Traditional Chinese font
plt.rcParams["font.sans-serif"] = ["Noto Sans CJK TC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["figure.dpi"] = 200
plt.rcParams["savefig.bbox"] = "tight"


def main():
    with open("report/uav50_bench_results.json", "r", encoding="utf-8") as f:
        data = json.load(f)

    os.makedirs("report/images", exist_ok=True)
    t41 = data["table41"]
    gop_sweep = data["gop_sweep"]

    # ------------------------------------------------------------------
    # Figure 1: Table 4-1 visual comparison (Avg Frame Size vs MDU Size)
    # ------------------------------------------------------------------
    labels_map = {
        "WebP (Q=15)": "WebP\n(單幀, Q=15)",
        "AVIF (Q=34)": "AVIF\n(單幀, Q=34)",
        "AV1 (GOP=30, CRF=55)": "AV1 原生差分\n(GOP=30, CRF=55)",
        "CustomDiffAVIF (GOP=30, Q=35)": "自研差分 AVIF\n(GOP=30, Q=35)",
        "H.265 (GOP=1, CRF=26)": "H.265\n(GOP=1, CRF=26)",
        "H.265 (GOP=30, CRF=32)": "H.265\n(GOP=30, CRF=32)",
    }
    keys = [k for k in labels_map if k in t41]
    disp = [
        "WebP\nQ=15",
        "AVIF\nQ=34",
        "AV1 原生\nGOP=30\nCRF=55",
        "自研差分 AVIF\nGOP=30\nQ=35",
        "H.265\nGOP=1\nCRF=26",
        "H.265\nGOP=30\nCRF=32",
    ]
    avg_b = [t41[k]["avg_bytes"] for k in keys]
    mdu_b = [t41[k]["mdu_bytes"] for k in keys]
    ssims = [t41[k]["ssim"] for k in keys]
    colors = ["#7f8c8d", "#95a5a6", "#2980b9", "#e67e22", "#16a085", "#c0392b"]

    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8))
    x = np.arange(len(keys))

    b0 = axes[0].bar(x, avg_b, color=colors, edgecolor="#2c3e50", linewidth=0.7)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(disp, fontsize=9)
    axes[0].set_ylabel("平均單幀大小 (Bytes)", fontsize=10.5)
    axes[0].set_title("(a) 平均單幀編碼資料量（Y-SSIM ≈ 0.822）", fontsize=11.5, fontweight="bold")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)
    axes[0].set_ylim(0, max(avg_b) * 1.22)
    for rect, v, sm in zip(b0, avg_b, ssims):
        axes[0].text(
            rect.get_x() + rect.get_width() / 2,
            v + max(avg_b) * 0.025,
            f"{v:,.0f} B\n({sm:.3f})",
            ha="center", va="bottom", fontsize=8.5,
        )

    b1 = axes[1].bar(x, [m / 1024.0 for m in mdu_b], color=colors, edgecolor="#2c3e50", linewidth=0.7)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(disp, fontsize=9)
    axes[1].set_ylabel("最小獨立解碼單元資料量 (KB / MDU)", fontsize=10.5)
    axes[1].set_title("(b) 最小獨立解碼單元總大小（1 個 GOP 之封包依賴範圍）", fontsize=11.5, fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.4)
    max_kb = max(mdu_b) / 1024.0
    axes[1].set_ylim(0, max_kb * 1.2)
    for rect, v in zip(b1, mdu_b):
        axes[1].text(
            rect.get_x() + rect.get_width() / 2,
            (v / 1024.0) + max_kb * 0.02,
            f"{v:,.0f} B\n({v/1024.0:.1f} KB)",
            ha="center", va="bottom", fontsize=8.5,
        )

    fig.suptitle("UAVdataset50（50 部影片，480×270）各編碼演算法單幀與獨立解碼單元大小比較", fontsize=12.5, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig("report/images/uav50_table41_mdu.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 2: Section 6.3 GOP Sweep across PSR (i.i.d. vs Gilbert L=4.21)
    # ------------------------------------------------------------------
    gops = sorted([int(g) for g in gop_sweep.keys()])
    gop_colors = {
        1: "#7f8c8d",
        2: "#e74c3c",
        3: "#e67e22",
        5: "#2ecc71",
        10: "#3498db",
        30: "#8e44ad",
    }
    gop_markers = {1: "s", 2: "o", 3: "^", 5: "D", 10: "v", 30: "X"}

    psr_strs = sorted(gop_sweep[str(gops[0])]["iid"].keys(), key=lambda s: float(s))
    psr_pct = [float(s) * 100.0 for s in psr_strs]

    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8), sharex=True)

    for g in gops:
        gs = gop_sweep[str(g)]
        c = gop_colors.get(g, "#333333")
        m = gop_markers.get(g, "o")
        lw = 2.4 if g in (2, 3, 5, 30) else 1.7
        lbl = f"GOP={g} (avg {gs['avg_bytes']:.0f}B, MDU {gs['mdu_bytes']/1024:.1f}KB)"

        iid_surv = [gs["iid"][p]["survival"] * 100.0 for p in psr_strs]
        iid_fps = [gs["iid"][p]["eff_fps"] for p in psr_strs]
        gil_surv = [gs["gilbert_L421"][p]["survival"] * 100.0 for p in psr_strs]
        gil_fps = [gs["gilbert_L421"][p]["eff_fps"] for p in psr_strs]

        axes[0, 0].plot(psr_pct, iid_surv, marker=m, markersize=4.5, linewidth=lw, color=c, label=lbl)
        axes[0, 1].plot(psr_pct, iid_fps, marker=m, markersize=4.5, linewidth=lw, color=c, label=lbl)
        axes[1, 0].plot(psr_pct, gil_surv, marker=m, markersize=4.5, linewidth=lw, color=c, label=lbl)
        axes[1, 1].plot(psr_pct, gil_fps, marker=m, markersize=4.5, linewidth=lw, color=c, label=lbl)

    axes[0, 0].set_title("(a) 隨機獨立掉包 (i.i.d., L=1) — 幀存活率", fontsize=11, fontweight="bold")
    axes[0, 0].set_ylabel("可解碼幀存活率 (%)", fontsize=10.5)
    axes[0, 0].set_ylim(0, 105)

    axes[0, 1].set_title("(b) 隨機獨立掉包 (i.i.d., L=1) — 有效可解碼 FPS", fontsize=11, fontweight="bold")
    axes[0, 1].set_ylabel("有效 FPS (上限 30 fps)", fontsize=10.5)
    axes[0, 1].set_ylim(0, 32)

    axes[1, 0].set_title("(c) Gilbert 突發掉包 (L=4.21) — 幀存活率", fontsize=11, fontweight="bold")
    axes[1, 0].set_ylabel("可解碼幀存活率 (%)", fontsize=10.5)
    axes[1, 0].set_xlabel("封包成功率 PSR (%)", fontsize=10.5)
    axes[1, 0].set_ylim(0, 105)

    axes[1, 1].set_title("(d) Gilbert 突發掉包 (L=4.21) — 有效可解碼 FPS", fontsize=11, fontweight="bold")
    axes[1, 1].set_ylabel("有效 FPS (上限 30 fps)", fontsize=10.5)
    axes[1, 1].set_xlabel("封包成功率 PSR (%)", fontsize=10.5)
    axes[1, 1].set_ylim(0, 32)

    for ax in axes.flat:
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.set_xlim(50, 100.5)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=9, frameon=True, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle("UAVdataset50 H.265 (CRF=32, 480×270, 無 FEC r=0, 113 pkt/s)：GOP 長度對抗掉包存活率與有效幀率之影響", fontsize=12.5, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0.08, 1, 0.96])
    plt.savefig("report/images/uav50_gop_sweep_curves.png")
    plt.close(fig)

    # ------------------------------------------------------------------
    # Figure 3: 11/29 Real Field Trace Replay across GOP
    # ------------------------------------------------------------------
    traces = ["0.86km", "1.5km", "3.9km"]
    trace_labels = {
        "0.86km": "0.86 km 實測序列 (高成功率)",
        "1.5km": "1.5 km 實測序列 (中長距離)",
        "3.9km": "3.9 km 實測序列 (極限長距離 L≈4.21)",
    }
    trace_colors = {"0.86km": "#27ae60", "1.5km": "#2980b9", "3.9km": "#c0392b"}
    trace_markers = {"0.86km": "o", "1.5km": "s", "3.9km": "^"}

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))
    gx = np.arange(len(gops))

    for tr in traces:
        survs = [gop_sweep[str(g)]["traces"][tr]["survival"] * 100.0 for g in gops]
        fpss = [gop_sweep[str(g)]["traces"][tr]["eff_fps"] for g in gops]
        axes[0].plot(gx, fpss, marker=trace_markers[tr], linewidth=2.2, color=trace_colors[tr], label=trace_labels[tr])
        axes[1].plot(gx, survs, marker=trace_markers[tr], linewidth=2.2, color=trace_colors[tr], label=trace_labels[tr])
        for xi, fv, sv in zip(gx, fpss, survs):
            dy_fps = -13 if (tr == "1.5km" and gops[xi] in (1, 2, 3)) else 6
            dy_srv = -12 if (tr == "1.5km" and gops[xi] == 1) else 6
            axes[0].annotate(f"{fv:.1f}", (xi, fv), textcoords="offset points", xytext=(0, dy_fps), ha="center", fontsize=8)
            axes[1].annotate(f"{sv:.1f}%", (xi, sv), textcoords="offset points", xytext=(0, dy_srv), ha="center", fontsize=8)

    for ax in axes:
        ax.set_xticks(gx)
        ax.set_xticklabels([f"GOP={g}" for g in gops], fontsize=9.5)
        ax.grid(True, linestyle="--", alpha=0.45)
        ax.legend(fontsize=9)

    axes[0].set_ylabel("有效可解碼 FPS", fontsize=10.5)
    axes[0].set_title("(a) 11/29 瑞芳實測掉包序列 — 各 GOP 有效幀率", fontsize=11, fontweight="bold")
    axes[0].set_ylim(0, 34)

    axes[1].set_ylabel("可解碼幀存活率 (%)", fontsize=10.5)
    axes[1].set_title("(b) 11/29 瑞芳實測掉包序列 — 各 GOP 幀存活率", fontsize=11, fontweight="bold")
    axes[1].set_ylim(0, 108)

    fig.suptitle("UAVdataset50 於 11/29 瑞芳實測鏈路下不同 GOP 之傳輸效能比較（無 FEC r=0）", fontsize=12, fontweight="bold", y=1.02)
    plt.tight_layout()
    plt.savefig("report/images/uav50_1129_traces_gop.png")
    plt.close(fig)
    print("Generated 3 figures in report/images/")


if __name__ == "__main__":
    main()
