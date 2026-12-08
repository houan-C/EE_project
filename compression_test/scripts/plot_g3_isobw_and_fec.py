"""Plot Section 4.2 Iso-Bandwidth (CRF, FPS) curve, 3-preset visual strip, and Section 6.5 GOP=3 FEC results."""

import json
import os
import subprocess
import tempfile

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

from compression_test.scripts.bench_uav50 import H, W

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


def plot_isobw_curve(data: dict):
    curve = data["iso_bw_curve"]
    presets_d = data["int_crf_presets"]
    q_pt = presets_d["quality"]
    b_pt = presets_d["balanced"]
    p_pt = presets_d["performance"]

    # Merge curve + exact integer CRF points sorted by CRF
    pts_all = sorted(
        [c for c in curve if abs(c["crf"] - 36.0) > 0.01] + [q_pt, b_pt, p_pt],
        key=lambda x: x["crf"],
    )
    crfs = [c["crf"] for c in pts_all]
    fps_y = [c["tx_fps"] for c in pts_all]
    ssims = [c["y_ssim"] for c in pts_all]

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.2))

    # Panel (a): CRF (controlled X) -> Resulting TX FPS (left Y) & Y-SSIM (right Y)
    ax1 = axes[0]
    ax2 = ax1.twinx()
    l1, = ax1.plot(crfs, fps_y, marker="o", linewidth=2.2, color="#2980b9", label="等頻寬 TX 幀率（左軸，×6 為 RIFE 輸出）")
    l2, = ax2.plot(crfs, ssims, marker="s", linestyle="--", linewidth=2.0, color="#c0392b", label="平均 Y-SSIM（右軸）")

    presets_ann = [
        ("高畫質 Quality\nCRF = 34", q_pt, "#8e44ad", (0.65, 2.8)),
        ("平衡預設 Balanced\nCRF = 36", b_pt, "#27ae60", (0.55, -2.7)),
        ("高流暢 Performance\nCRF = 38", p_pt, "#e67e22", (-1.15, -1.25)),
    ]
    for label, pt, col, dxy in presets_ann:
        ax1.axvline(pt["crf"], color=col, linestyle=":", linewidth=1.2, alpha=0.55)
        ax1.scatter([pt["crf"]], [pt["tx_fps"]], s=105, color=col, edgecolor="black", zorder=7)
        ax1.annotate(
            f"{label}\n{pt['tx_fps']:.2f}→{pt['rife_6x_fps']:.1f} fps | SSIM {pt['y_ssim']:.3f}",
            xy=(pt["crf"], pt["tx_fps"]),
            xytext=(pt["crf"] + dxy[0], pt["tx_fps"] + dxy[1]),
            ha="center",
            fontsize=7.8,
            color=col,
            fontweight="bold",
            arrowprops=dict(arrowstyle="->", color=col, lw=1.2, shrinkA=0, shrinkB=5),
            bbox=dict(boxstyle="round,pad=0.25", facecolor="white", alpha=0.94, edgecolor=col),
        )

    ax1.set_xlabel("TX 控制參數：x265 整數 CRF（GOP=3，固定影像酬載 ≈ 74.6 pps）", fontsize=10)
    ax1.set_ylabel("結果 TX 傳送幀率 FPS（RX RIFE 6×：12–60 fps）", fontsize=10, color="#2980b9")
    ax2.set_ylabel("資料集平均亮度結構相似性 Y-SSIM", fontsize=10, color="#c0392b")
    ax1.set_xlim(33.0, 38.4)
    ax1.set_ylim(1.0, 11.4)
    ax2.set_ylim(0.73, 0.90)
    ax1.set_xticks([33, 34, 35, 36, 37, 38])
    ax1.grid(True, linestyle="--", alpha=0.45)
    ax1.set_title("(a) 固定頻寬佔比下之整數 CRF → FPS／SSIM 權衡關係", fontsize=11, fontweight="bold")
    ax1.legend([l1, l2], [l1.get_label(), l2.get_label()], fontsize=8.3, loc="lower left")

    # Panel (b): Constant Bandwidth Allocation across Quality (CRF34) / Balanced (CRF36) / Performance (CRF38)
    p_rows = [q_pt, b_pt, p_pt]
    names = [
        f"Quality 高畫質 (CRF 34)\n2.45 → 14.7 fps",
        f"Balanced 平衡預設 (CRF 36)\n5.00 → 30.0 fps",
        f"Performance 高流暢 (CRF 38)\n9.80 → 58.8 fps",
    ]
    pay = np.array([r["payload_pps"] for r in p_rows])
    fec = np.maximum(0.0, 113.0 - pay)
    xs = np.arange(3)
    axes[1].bar(xs, pay, width=0.52, color="#3498db", edgecolor="#2c3e50", label="影像酬載佔比（66.0%–66.1% ≈ 74.6 pps）")
    axes[1].bar(xs, fec, bottom=pay, width=0.52, color="#2ecc71", edgecolor="#1e8449", label="飽和 RS FEC 保護（~34% ≈ 38.4 pps）")
    axes[1].axhline(113.0, color="#c0392b", linestyle="--", linewidth=1.6, label="923 MHz 實體速率上限 (113 pps)")
    for idx_x, (p_v, f_v, row) in enumerate(zip(pay, fec, p_rows)):
        axes[1].text(idx_x, p_v / 2, f"{p_v:.2f} pps\n({row['bw_pct_of_113']:.1f}%)\nSSIM {row['y_ssim']:.4f}",
                     ha="center", va="center", color="white", fontsize=8.3, fontweight="bold")
        axes[1].text(idx_x, p_v + f_v / 2, f"+{f_v:.2f} pps FEC\n({row['fec_overhead_pct']:.1f}%)",
                     ha="center", va="center", color="#145a32", fontsize=8.3, fontweight="bold")
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(names, fontsize=8.8)
    axes[1].set_ylabel("每秒封包配置速率 (packets / s)", fontsize=10)
    axes[1].set_ylim(0, 128)
    axes[1].set_title("(b) 三種整數 CRF 模式之等頻寬分配（保持相同 FEC 預算）", fontsize=11, fontweight="bold")
    axes[1].grid(axis="y", linestyle="--", alpha=0.45)
    axes[1].legend(fontsize=8.3, loc="upper right")

    fig.suptitle("UAVdataset50 (480×270, GOP=3) 固定頻寬佔比下整數 CRF (34/36/38) 對 FPS 與畫質之控制關係", fontsize=12.0, fontweight="bold", y=1.02)
    plt.tight_layout()
    save_dual(fig, "uav50_isobw_crf_fps.png")


def encode_single_frame_sample(vp: str, frame_idx: int, crf: float, label_fps: float) -> np.ndarray:
    cap = cv2.VideoCapture(vp)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
    ret, f = cap.read()
    cap.release()
    assert ret, f"Failed to read frame {frame_idx} of {vp}"
    lr = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)

    # Encode 3-frame GOP=3 chunk around frame_idx
    cap = cv2.VideoCapture(vp)
    cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, frame_idx))
    chunk = []
    for _ in range(3):
        r0, f0 = cap.read()
        chunk.append(cv2.resize(f0, (W, H), interpolation=cv2.INTER_AREA) if r0 else lr)
    cap.release()

    with tempfile.TemporaryDirectory() as td:
        y4m = os.path.join(td, "in.y4m")
        mp4 = os.path.join(td, "out.mp4")
        p = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{W}x{H}", "-r", f"{label_fps:g}", "-i", "-", "-pix_fmt", "yuv420p", y4m],
            stdin=subprocess.PIPE,
        )
        for fr in chunk:
            p.stdin.write(fr.tobytes())
        p.stdin.close()
        p.wait()
        subprocess.run(
            ["ffmpeg", "-y", "-loglevel", "error", "-i", y4m, "-c:v", "libx265",
             "-preset", "ultrafast", "-tune", "zerolatency", "-crf", f"{crf:.2f}",
             "-g", "3", "-x265-params", "keyint=3:min-keyint=3:scenecut=0:bframes=0:info=0", mp4],
            check=True,
        )
        c2 = cv2.VideoCapture(mp4)
        _, rec = c2.read()
        c2.release()
    return rec


def plot_visual_presets(data: dict):
    presets_d = data["int_crf_presets"]
    q_pt = presets_d["quality"]
    b_pt = presets_d["balanced"]
    p_pt = presets_d["performance"]
    q_crf, b_crf, p_crf = q_pt["crf"], b_pt["crf"], p_pt["crf"]

    clips = [("UAVdataset50/01.mp4", 90), ("UAVdataset50/20.mp4", 90)]
    cols = [
        f"未壓縮參考 ({W}×{H})",
        f"高畫質 Quality\n(CRF {q_crf}, {q_pt['tx_fps']:.2f}→{q_pt['rife_6x_fps']:.1f} fps)",
        f"平衡預設 Balanced\n(CRF {b_crf}, {b_pt['tx_fps']:.2f}→{b_pt['rife_6x_fps']:.1f} fps)",
        f"高流暢 Performance\n(CRF {p_crf}, {p_pt['tx_fps']:.2f}→{p_pt['rife_6x_fps']:.1f} fps)",
    ]
    rows_imgs = []
    for vp, fidx in clips:
        cap = cv2.VideoCapture(vp)
        cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
        _, raw = cap.read()
        cap.release()
        ref = cv2.resize(raw, (W, H), interpolation=cv2.INTER_AREA)
        img_q = encode_single_frame_sample(vp, fidx, q_crf, q_pt["tx_fps"])
        img_b = encode_single_frame_sample(vp, fidx, b_crf, b_pt["tx_fps"])
        img_p = encode_single_frame_sample(vp, fidx, p_crf, p_pt["tx_fps"])
        rows_imgs.append([cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in (ref, img_q, img_b, img_p)])

    # Add 3rd row: zoomed crop from UAVdataset50/20
    crop_row = [im[60:210, 120:360] for im in rows_imgs[1]]
    rows_imgs.append(crop_row)

    fig, axes = plt.subplots(3, 4, figsize=(13.6, 6.9))
    for r_i in range(3):
        for c_i in range(4):
            axes[r_i, c_i].imshow(rows_imgs[r_i][c_i])
            axes[r_i, c_i].set_xticks([])
            axes[r_i, c_i].set_yticks([])
            if r_i == 0:
                axes[r_i, c_i].set_title(cols[c_i], fontsize=9.8, fontweight="bold")
    fig.subplots_adjust(wspace=0.04, hspace=0.06)
    save_dual(fig, "uav50_modes_visual.png")


def plot_fec_g3(data: dict):
    L_rep = data["L_rep"]
    r_sat = data["r_sat_g3_bal"]
    land = data["landscape_g3"]
    L_sens = data["L_sensitivity"]
    traces = data["real_19traces"]

    fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.5))

    sel_psrs = ["0.55", "0.65", "0.75", "0.85", "0.93", "0.99"]
    p_colors = {"0.55": "#c0392b", "0.65": "#e67e22", "0.75": "#d4ac0d", "0.85": "#27ae60", "0.93": "#2980b9", "0.99": "#8e44ad"}
    for p in sel_psrs:
        r_map = land[p]["by_r"]
        rs = sorted([int(k) for k in r_map.keys()])
        fps_r = [r_map[str(r)]["eff_rife_fps"] for r in rs]
        ropt = land[p]["r_opt"]
        rk = land[p]["r_knee"]
        axes[0, 0].plot(rs, fps_r, marker=".", markersize=5, linewidth=2.0, color=p_colors[p],
                        label=f"PSR={float(p)*100:.0f}% (r_knee={rk}, r_opt={ropt})")
        axes[0, 0].scatter([ropt], [r_map[str(ropt)]["eff_rife_fps"]], s=55, color=p_colors[p], edgecolor="black", zorder=6)

    axes[0, 0].axvline(r_sat, color="#145a32", linestyle="--", linewidth=2.2, label=f"實務飽和冗餘 r_sat ≈ {r_sat:.0f} (34.5%, GOP=3)")
    axes[0, 0].axvspan(r_sat - 3.5, r_sat + 3.5, color="#27ae60", alpha=0.12)
    axes[0, 0].text(66, 25.0, "單向傳輸無 RX 回傳\n無法即時查表 r(PSR)\n→ 採固定飽和冗餘 r_sat ≈ 24\n填滿剩餘 ~34.5% 通道時槽",
                    ha="center", fontsize=8.3, color="#145a32",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.92, edgecolor="#27ae60"))
    axes[0, 0].set_title(f"(a) 固定 L = {L_rep:.2f} 下各 PSR 之冗餘度 r vs RIFE 有效幀率 (GOP=3)", fontsize=11, fontweight="bold")
    axes[0, 0].set_xlabel("每個 GOP=3 區塊附加 RS 冗餘封包數 r", fontsize=10)
    axes[0, 0].set_ylabel("RIFE 6× 有效輸出 FPS (上限 30)", fontsize=10)
    axes[0, 0].set_xlim(0, 94)
    axes[0, 0].set_ylim(0, 32)
    axes[0, 0].grid(True, linestyle="--", alpha=0.45)
    axes[0, 0].legend(fontsize=7.8, loc="lower right", ncol=1)

    l_colors = {"1.0": "#7f8c8d", "2.5": "#2980b9", str(L_rep): "#e67e22", "8.0": "#c0392b"}
    for lv in ["1.0", "2.5", str(L_rep), "8.0"]:
        r_map = L_sens[lv]["by_r"]
        rs = sorted([int(k) for k in r_map.keys()])
        ys = [r_map[str(r)]["eff_rife_fps"] for r in rs]
        ropt = L_sens[lv]["r_opt"]
        axes[0, 1].plot(rs, ys, linewidth=2.0, color=l_colors[lv], label=f"L = {lv} (r_opt = {ropt})")
    axes[0, 1].axvline(r_sat, color="#145a32", linestyle="--", linewidth=1.8, label=f"飽和冗餘 r_sat ≈ {r_sat:.0f}")
    axes[0, 1].set_title("(b) 不同連掉包長度 L 對最佳化曲線之敏感度比較（PSR = 85%）", fontsize=11, fontweight="bold")
    axes[0, 1].set_xlabel("每個 GOP=3 區塊附加 RS 冗餘封包數 r", fontsize=10)
    axes[0, 1].set_ylabel("RIFE 6× 有效輸出 FPS", fontsize=10)
    axes[0, 1].set_xlim(0, 80)
    axes[0, 1].set_ylim(0, 32)
    axes[0, 1].grid(True, linestyle="--", alpha=0.45)
    axes[0, 1].legend(fontsize=8.5, loc="lower right")

    tr_sorted = sorted(traces, key=lambda t: t["psr"])
    tx_idx = np.arange(len(tr_sorted))
    short_names = [f"{t['distance'].replace(' (#','#').replace(')','')} ({t['psr']:.0f}%)" for t in tr_sorted]

    y_r0 = np.array([t["r0"]["rife_fps"] for t in tr_sorted])
    y_ropt = np.array([t["ropt"]["rife_fps"] for t in tr_sorted])
    y_rsat = np.array([t["rsat"]["rife_fps"] for t in tr_sorted])

    axes[1, 0].plot(tx_idx, y_r0, marker="x", linestyle=":", color="#7f8c8d", linewidth=1.8, label="無 FEC (r = 0)")
    axes[1, 0].plot(tx_idx, y_rsat, marker="^", markersize=6.5, color="#27ae60", linewidth=2.4, label=f"單一定值飽和 FEC (r_sat ≈ {r_sat:.0f}，無須 RX 回傳)")
    axes[1, 0].plot(tx_idx, y_ropt, marker="o", linestyle="none", markersize=6.8, markerfacecolor="none", markeredgecolor="#c0392b", markeredgewidth=1.6, label="理論上界（已知 PSR 事後最佳 r_opt）")
    axes[1, 0].set_xticks(tx_idx)
    axes[1, 0].set_xticklabels(short_names, rotation=45, ha="right", fontsize=7.5)
    axes[1, 0].set_ylabel("RIFE 6× 有效輸出 FPS", fontsize=10)
    axes[1, 0].set_ylim(0, 32.5)
    axes[1, 0].set_title("(c) 19 組實錄序列下：固定飽和 FEC (r_sat ≈ 24) vs 無 FEC 與理論上界", fontsize=11, fontweight="bold")
    axes[1, 0].grid(True, linestyle="--", alpha=0.45)
    axes[1, 0].legend(fontsize=8.2, loc="lower right")

    boost = np.maximum(0.0, y_rsat - y_r0)
    axes[1, 1].bar(tx_idx, y_r0, width=0.62, color="#bdc3c7", edgecolor="#566573", label="無 FEC 基準 FPS (r = 0)")
    axes[1, 1].bar(tx_idx, boost, bottom=y_r0, width=0.62, color="#2ecc71", edgecolor="#1e8449", label="加入固定飽和 FEC (r ≈ 24) 之淨幀率提升 (+FPS)")
    for i_b, (b0, bg, tot) in enumerate(zip(y_r0, boost, y_rsat)):
        if bg >= 3.5:
            axes[1, 1].text(i_b, tot + 0.6, f"+{bg:.1f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold", color="#145a32")
    axes[1, 1].set_xticks(tx_idx)
    axes[1, 1].set_xticklabels(short_names, rotation=45, ha="right", fontsize=7.5)
    axes[1, 1].set_ylabel("RIFE 6× 有效輸出 FPS", fontsize=10)
    axes[1, 1].set_ylim(0, 33.5)
    axes[1, 1].set_title("(d) GOP=3 固定飽和 FEC (r_sat ≈ 24) 對 19 組實測序列之幀率淨提升", fontsize=11, fontweight="bold")
    axes[1, 1].grid(axis="y", linestyle="--", alpha=0.45)
    axes[1, 1].legend(fontsize=8.2, loc="upper left")

    fig.suptitle("UAVdataset50 (480×270, 5 fps GOP=3 CRF=36 + RIFE 6×) 固定 L=4.31 與定值飽和 FEC 實錄驗證", fontsize=12.3, fontweight="bold", y=0.99)
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    save_dual(fig, "uav50_fec_psr_l_and_rsat.png")


def main():
    data = json.load(open("compression_test/results/uav50_g3_isobw_and_fec.json", encoding="utf-8"))
    plot_isobw_curve(data)
    plot_visual_presets(data)
    plot_fec_g3(data)
    print("Generated uav50_isobw_crf_fps.png, uav50_modes_visual.png, uav50_fec_psr_l_and_rsat.png")


if __name__ == "__main__":
    main()
