#!/usr/bin/env python3
"""
Generate figures for QFD/QFD_Verification_Report.md
"""
import csv
import json
import math
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from scipy.optimize import curve_fit

for fpath in [
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Medium.ttc",
]:
    if os.path.exists(fpath):
        font_manager.fontManager.addfont(fpath)

plt.rcParams["font.sans-serif"] = ["Noto Sans CJK TC", "Noto Sans CJK JP", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

LEGACY_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = LEGACY_DIR
DATA_DIR = os.path.abspath(os.path.join(LEGACY_DIR, "..", "data"))
RESULTS_DIR = os.path.abspath(os.path.join(LEGACY_DIR, "..", "..", "..", "results"))
FIG_DIR = os.path.abspath(os.path.join(LEGACY_DIR, "..", "..", "figures"))
os.makedirs(FIG_DIR, exist_ok=True)

with open(os.path.join(DATA_DIR, "encoding_summary.json")) as f:
    enc_sum = json.load(f)
with open(os.path.join(OUT_DIR, "qfd_verification_results.json")) as f:
    ver_res = json.load(f)


def logistic_q(k, beta, gamma):
    return 1.0 / (1.0 + gamma * np.exp(-beta * k))


def sigm(x):
    return 1.0 / (1.0 + np.exp(-x))


def logit(p):
    return math.log(p / (1.0 - p))


def binom_pdec(k, p, r=2):
    n = k + r
    q = 1.0 - p
    tot = np.zeros_like(p, dtype=float)
    for j in range(r + 1):
        tot += math.comb(n, j) * (q ** j) * (p ** (n - j))
    return tot


# =========================================================================
# Figure 1: Q(k) Fit for GOP=1 & GOP=2
# =========================================================================
g1 = enc_sum["gop1"]
g2 = enc_sum["gop2"]

k1 = np.array([r["pkts_mean"] for r in g1])
qy1 = np.array([r["ssim_y_mean"] for r in g1])
qa1 = np.array([r["ssim_all_mean"] for r in g1])
crf1 = [r["crf"] for r in g1]

k2 = np.array([r["pkts_mean"] for r in g2])
qy2 = np.array([r["ssim_y_mean"] for r in g2])

# Active range CRF <= 38
act = [r for r in g1 if r["crf"] <= 38]
k1_act = np.array([r["pkts_mean"] for r in act])
qy1_act = np.array([r["ssim_y_mean"] for r in act])
qa1_act = np.array([r["ssim_all_mean"] for r in act])
popt_y, _ = curve_fit(logistic_q, k1_act, qy1_act, p0=[0.08, 2.0], maxfev=10000)
popt_a, _ = curve_fit(logistic_q, k1_act, qa1_act, p0=[0.06, 1.0], maxfev=10000)

act2 = [r for r in g2 if r["crf"] <= 42]
k2_act = np.array([r["pkts_mean"] for r in act2])
qy2_act = np.array([r["ssim_y_mean"] for r in act2])
popt_y2, _ = curve_fit(logistic_q, k2_act, qy2_act, p0=[0.08, 2.0], maxfev=10000)

fig, ax = plt.subplots(figsize=(8.2, 5.2))
k_grid = np.linspace(5, 70, 300)
ax.plot(k1[:6], qy1[:6], "o", color="#1f77b4", ms=7, label="H.265 GOP=1 實測 Y-SSIM (CRF 18–38)")
ax.plot(k1[6:], qy1[6:], "o", color="#1f77b4", mfc="white", ms=7, mew=1.8, label="GOP=1 QP=51 飽和區 (CRF 42–50)")
ax.plot(k_grid, logistic_q(k_grid, *popt_y), "-", color="#1f77b4", lw=2,
        label=f"GOP=1 Q(k) 擬合: β={popt_y[0]:.4f}, γ={popt_y[1]:.3f}")

ax.plot(k2[:7], qy2[:7], "s", color="#d62728", ms=6.5, label="H.265 GOP=2 實測 Y-SSIM (CRF 18–42)")
ax.plot(k2[7:], qy2[7:], "s", color="#d62728", mfc="white", ms=6.5, mew=1.8, label="GOP=2 QP=51 飽和區 (CRF 46–50)")
ax.plot(k_grid, logistic_q(k_grid, *popt_y2), "--", color="#d62728", lw=1.8,
        label=f"GOP=2 Q(k_avg) 擬合: β={popt_y2[0]:.4f}, γ={popt_y2[1]:.3f}")

# Highlight CRF=34 on both
r34_1 = next(r for r in g1 if r["crf"] == 34)
r34_2 = next(r for r in g2 if r["crf"] == 34)
ax.annotate(f"GOP=1, CRF=34\n({r34_1['pkts_mean']:.2f} pkts, Q={r34_1['ssim_y_mean']:.4f})",
            xy=(r34_1["pkts_mean"], r34_1["ssim_y_mean"]),
            xytext=(r34_1["pkts_mean"] + 7, r34_1["ssim_y_mean"] - 0.08),
            arrowprops=dict(arrowstyle="->", color="#1f77b4", lw=1.2), fontsize=9, color="#1f77b4",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#1f77b4", alpha=0.9))
ax.annotate(f"GOP=2, CRF=34\n(k_avg={r34_2['pkts_mean']:.2f} pkts, Q={r34_2['ssim_y_mean']:.4f})",
            xy=(r34_2["pkts_mean"], r34_2["ssim_y_mean"]),
            xytext=(r34_2["pkts_mean"] - 6.5, r34_2["ssim_y_mean"] + 0.12),
            arrowprops=dict(arrowstyle="->", color="#d62728", lw=1.2), fontsize=9, color="#d62728",
            bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#d62728", alpha=0.9))

ax.set_xlabel("平均每幀資料封包數 k（222 bytes/pkt）", fontsize=11)
ax.set_ylabel("結構相似性畫質 Q（Y-SSIM）", fontsize=11)
ax.set_title("QFD 感知畫質模型驗證：H.265 320×180（test_footage.MP4, 6280 幀）", fontsize=12)
ax.set_xlim(5, 70)
ax.set_ylim(0.45, 1.02)
ax.grid(True, alpha=0.3)
ax.legend(fontsize=8.5, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig1_qk_fit.png"), dpi=160)
plt.close(fig)

# =========================================================================
# Figure 2: Log-Distance RSSI Decay & Piecewise-Linear Knee vs Logistic PSR
# =========================================================================
pts = {
    "930m":  (930.0,  -55.5, 2.15, 0.999174, "083055"),
    "1.5km": (1500.0, -58.4, 4.91, 0.935044, "085313"),
    "3.8km": (3800.0, -74.8, 3.46, 0.580059, "090802"),
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.2))

d_grid = np.logspace(np.log10(700), np.log10(5000), 200)
# Errorbars of measured RSSI
ds = [pts[k][0] for k in ["930m", "1.5km", "3.8km"]]
rs = [pts[k][1] for k in ["930m", "1.5km", "3.8km"]]
stds = [pts[k][2] for k in ["930m", "1.5km", "3.8km"]]
ax1.errorbar(ds, rs, yerr=stds, fmt="ko", ms=7, capsize=5, zorder=5, label="11/29 實測 RSSI (平均 ± σ)")

# Linear knee point from (1.5km, 3.8km)
d2, r2, _, p2, _ = pts["1.5km"]
d3, r3, _, p3, _ = pts["3.8km"]
n_23 = (r2 - r3) / (10.0 * math.log10(d3 / d2))
m_lin = (p2 - p3) / (r2 - r3)
r_knee = r2 + (1.0 - p2) / m_lin
d_knee = d2 * (10.0 ** ((r2 - r_knee) / (10.0 * n_23)))

pair_styles = [
    ("1.5km", "3.8km", "-",  "#d62728", "衰減區兩點擬合 (1.5km+3.8km)"),
    ("930m",  "3.8km", "--", "#2ca02c", "跨區兩點擬合 (930m+3.8km)"),
    ("930m",  "1.5km", ":",  "#7f7f7f", "無效近端擬合 (930m飽和平台+1.5km)"),
]
for k1, k2, ls, col, lbl in pair_styles:
    d1, r1 = pts[k1][0], pts[k1][1]
    d2_, r2_ = pts[k2][0], pts[k2][1]
    n_pl = (r1 - r2_) / (10.0 * math.log10(d2_ / d1))
    r_line = r1 - 10.0 * n_pl * np.log10(d_grid / d1)
    ax1.plot(d_grid, r_line, ls=ls, color=col, lw=2, label=f"{lbl}: n={n_pl:.2f}")

ax1.axvline(d_knee, color="#d62728", ls="-.", lw=1.2, alpha=0.8)
ax1.plot(d_knee, r_knee, "r^", ms=9, zorder=6, label=f"線性反推 100% 轉折點 ({d_knee:.0f} m, {r_knee:.1f} dBm)")

ax1.set_xscale("log")
ax1.set_xticks([930, 1265, 1500, 2500, 3800])
ax1.xaxis.set_major_formatter(matplotlib.ticker.ScalarFormatter())
ax1.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax1.set_xlabel("傳輸距離 D (m, 對數刻度)", fontsize=11)
ax1.set_ylabel("接收訊號強度 RSSI (dBm)", fontsize=11)
ax1.set_title("(a) 對數距離路徑損耗與 100% 轉折點 (Knee Point)", fontsize=11.5)
ax1.grid(True, which="both", alpha=0.3)
ax1.legend(fontsize=8.0, loc="lower left")

# Panel (b): Per-second scatter + Piecewise Linear vs Logistic
colors_t = {"083055": ("#1f77b4", "930m (083055, 平台區)"),
            "085313": ("#ff7f0e", "1.5km (085313, 衰減區)"),
            "090802": ("#9467bd", "3.8km (090802, 衰減區)")}
rx_38, py_38 = [], []
for tag, (col, lbl) in colors_t.items():
    p_csv = os.path.join(RESULTS_DIR, f"test_20261129_{tag}", "per_second.csv")
    rx, py = [], []
    with open(p_csv, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            if row["rssi_mean"]:
                rx.append(float(row["rssi_mean"]))
                py.append(float(row["psr_percent"]))
    if tag == "090802":
        rx_38, py_38 = np.array(rx), np.array(py)
    ax2.scatter(rx, py, s=16, alpha=0.42, color=col, label=f"每秒實測: {lbl}")

r_grid = np.linspace(-86, -48, 300)
# Piecewise linear from (1.5km, 3.8km)
psr_lin = np.clip(p2 + m_lin * (r_grid - r2), 0.0, 1.0) * 100.0
ax2.plot(r_grid, psr_lin, "-", color="#d62728", lw=2.5,
         label=f"分段線性 (1.5km+3.8km): 斜率 {m_lin*100:.2f}%/dB, 轉折 {r_knee:.1f} dBm")

# Per-second linear fit in 090802 (3.8km)
m_38, b_38 = np.polyfit(rx_38, py_38 / 100.0, 1)
r_knee_38 = (1.0 - b_38) / m_38
psr_lin_38 = np.clip(m_38 * r_grid + b_38, 0.0, 1.0) * 100.0
ax2.plot(r_grid, psr_lin_38, "-.", color="#8c564b", lw=2.0,
         label=f"3.8km 秒級線性陡坡: {m_38*100:.2f}%/dB, 轉折 {r_knee_38:.1f} dBm")

# Logistic (930m+3.8km) for comparison
r1, p1 = pts["930m"][1], pts["930m"][3]
a_93 = (logit(p1) - logit(p3)) / (r1 - r3)
r50_93 = r1 - logit(p1) / a_93
ax2.plot(r_grid, 100.0 * sigm(a_93 * (r_grid - r50_93)), "--", color="#2ca02c", lw=1.8,
         label=f"連續 Logistic (930m+3.8km): RSSI_50={r50_93:.1f} dBm")

ax2.plot(r_knee, 100.0, "r^", ms=9, zorder=7)
for k, (d, r, _, p, _) in pts.items():
    ax2.plot(r, p * 100.0, "k*", ms=11, zorder=6)

ax2.set_xlabel("RSSI (dBm)", fontsize=11)
ax2.set_ylabel("封包成功率 PSR (%)", fontsize=11)
ax2.set_title("(b) 分段線性（含 100% 飽和平台）vs 連續 Logistic 模型", fontsize=11.5)
ax2.set_xlim(-86, -48)
ax2.set_ylim(-3, 106)
ax2.grid(True, alpha=0.3)
ax2.legend(fontsize=7.8, loc="lower right")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig2_rssi_psr_field.png"), dpi=160)
plt.close(fig)

# =========================================================================
# Figure 3: P_dec & Effective FPS Comparison across 3 Distances
# =========================================================================
dists_lbl = ["930m\n(083055)", "1.5km\n(085313)", "3.8km\n(090802)"]
names = ["930m", "1.5km", "3.8km"]
x_idx = np.arange(len(names))

tr_r2 = [ver_res["sim_results"][k]["gop1"]["sweep_p_dec"] * 100 for k in names]
tr_r0 = [ver_res["sim_results"][k]["gop1"]["sweep_p_dec_nofec"] * 100 for k in names]
iid_r2 = [ver_res["sim_results"][k]["iid_p_dec_fec2"] * 100 for k in names]
gil_r2 = [100.0, 85.39, 8.98]  # from earlier Gilbert run
# Quasi-static shadowing (sigma = 2.15, 4.91, 3.46) using (930m+3.8km) logistic
a_93, r50_93 = 0.35107, -75.721
z = np.linspace(-5, 5, 2001)
w = np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi); w /= w.sum()
shad_r2 = []
for k in names:
    s = ver_res["sim_results"][k]
    rg = s["rssi_mean"] + s["rssi_std"] * z
    pg = sigm(a_93 * (rg - r50_93))
    shad_r2.append(float(np.sum(w * binom_pdec(17, pg, 2))) * 100)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 5.0))
bw = 0.19
ax1.bar(x_idx - 1.5*bw, tr_r2,  bw, label="實測序列 Trace (FEC r=2)", color="#1f77b4")
ax1.bar(x_idx - 0.5*bw, tr_r0,  bw, label="實測序列 Trace (無 FEC r=0)", color="#aec7e8")
ax1.bar(x_idx + 0.5*bw, shad_r2, bw, label="QFD 慢衰落修正 (r=2, σ_RSSI)", color="#2ca02c")
ax1.bar(x_idx + 1.5*bw, iid_r2, bw, label="QFD 靜態 i.i.d. (r=2)", color="#ff7f0e")

for bars in ax1.containers:
    ax1.bar_label(bars, fmt="%.1f", fontsize=7.5, padding=2)

ax1.set_xticks(x_idx)
ax1.set_xticklabels(dists_lbl, fontsize=10)
ax1.set_ylabel("單幀解碼成功率 P_dec (%)", fontsize=11)
ax1.set_ylim(0, 114)
ax1.set_title("(a) 不同通道模型下之幀解碼成功率（GOP=1, CRF=34, r=2）", fontsize=11)
ax1.grid(True, axis="y", alpha=0.3)
ax1.legend(fontsize=8.2, loc="upper right")

# Panel (b): Effective FPS (GOP1 FEC r=2, GOP1 NoFEC, GOP2 Causal vs Naive)
f_g1_r2 = [ver_res["sim_results"][k]["gop1"]["sweep_f_eff"] for k in names]
f_g1_r0 = [ver_res["sim_results"][k]["gop1"]["sweep_f_eff_nofec"] for k in names]
f_g2_causal = [ver_res["sim_results"][k]["gop2"]["f_eff"] for k in names]
f_g2_naive = [
    ver_res["sim_results"][k]["gop2"]["f_tx"] * 0.5 * (
        ver_res["sim_results"][k]["gop2"]["p_i"] + ver_res["sim_results"][k]["gop2"]["p_p_indep"]
    ) for k in names
]

ax2.bar(x_idx - 1.5*bw, f_g1_r2,    bw, label="GOP=1 實測 (FEC r=2, Q_Y=0.684)", color="#1f77b4")
ax2.bar(x_idx - 0.5*bw, f_g1_r0,    bw, label="GOP=1 實測 (無 FEC r=0)", color="#aec7e8")
ax2.bar(x_idx + 0.5*bw, f_g2_causal, bw, label="GOP=2 實測因果解碼 (r=2, Q_Y=0.793)", color="#d62728")
ax2.bar(x_idx + 1.5*bw, f_g2_naive, bw, label="GOP=2 誤用單幀獨立假設 (高估)", color="#ff9896", hatch="//", edgecolor="#d62728")

for bars in ax2.containers:
    ax2.bar_label(bars, fmt="%.2f", fontsize=7.5, padding=2)

ax2.set_xticks(x_idx)
ax2.set_xticklabels(dists_lbl, fontsize=10)
ax2.set_ylabel("有效解碼幀率 F_eff (fps)", fontsize=11)
ax2.set_ylim(0, 8.6)
ax2.set_title("(b) 有效 FPS：GOP=1 vs GOP=2（含因果相依修正對比）", fontsize=11)
ax2.grid(True, axis="y", alpha=0.3)
ax2.legend(fontsize=8.2, loc="upper right")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig3_fec_trace_vs_model.png"), dpi=160)
plt.close(fig)

# =========================================================================
# Figure 4: Per-second Timeline at 1.5km & 3.8km
# =========================================================================
fig, axes = plt.subplots(2, 1, figsize=(11.5, 6.2), sharex=True)
for ax, name, title in [
    (axes[0], "1.5km", "1.5 km（test_20261129_085313）：多數時段穩定於 5–7 fps，第 5–12 秒遭遇突發掉包"),
    (axes[1], "3.8km", "3.8 km（test_20261129_090802）：慢衰落導致每秒解碼幀率於 0–6 fps 間劇烈波動"),
]:
    s = ver_res["sim_results"][name]["gop1"]
    sec_dec = np.array(s["sec_decoded"], dtype=float)
    sec_tx = np.array(s["sec_tx"], dtype=float)
    t_sec = np.arange(len(sec_dec))

    p_csv = os.path.join(RESULTS_DIR, f"test_20261129_{ver_res['sim_results'][name]['tag']}", "per_second.csv")
    psr_sec = []
    with open(p_csv, encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            psr_sec.append(float(row["psr_percent"]))

    ax.fill_between(t_sec, 0, sec_dec, alpha=0.35, color="#1f77b4", label="實測模擬有效解碼幀數 / 秒 (FEC r=2)")
    ax.plot(t_sec, sec_dec, "-", color="#1f77b4", lw=1.2)
    ax.axhline(s["paced_f_eff"], color="#1f77b4", ls="--", lw=1.4, label=f"全程平均 F_eff = {s['paced_f_eff']:.2f} fps")

    ax_r = ax.twinx()
    ax_r.plot(t_sec, psr_sec, color="#ff7f0e", alpha=0.65, lw=1.1, label="通道每秒 PSR (%)")
    ax_r.set_ylabel("PSR (%)", color="#ff7f0e", fontsize=10)
    ax_r.set_ylim(-5, 108)

    ax.set_ylabel("每秒解碼幀數 (fps)", fontsize=10)
    ax.set_ylim(0, 7.5)
    ax.set_title(title, fontsize=11)
    ax.grid(True, alpha=0.25)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax_r.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, fontsize=8.5, loc="lower right")

axes[1].set_xlabel("測試時間 (秒)", fontsize=11)
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "fig4_trace_timeline.png"), dpi=160)
plt.close(fig)

print("Generated 4 figures in", FIG_DIR)
