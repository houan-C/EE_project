"""Verify the Q-vs-F_eff cross-section of the separable Q-F-G-PSR conservation law.

Fix G=3, saturating FEC ratio (1+rho ~ 1.514, C_vid = 74.65 pps), all calibrated parameters
(c0_I=1.6784, alpha=0.6172, eta_P=0.3181, delta_3=0.8520, gamma_ch=1.2351), and multiple fixed
real RF field channel traces (PSR = 99.9%, 93.5%, 85.7%, 65.9%, 58.0%).
Sweep Q across all 8 iso-BW bitstreams (CRF 33.30..38.04, Q=0.761..0.882) on UAVdataset50 (50 videos)
and compare simulated effective TX FPS F_eff against the closed-form Q-F-G-PSR theory.
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
from concurrent.futures import ProcessPoolExecutor
import glob
import json
import math
import time

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
import matplotlib.pyplot as plt
import numpy as np

for fp in [
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/noto-cjk/NotoSansCJK-Medium.ttc",
]:
    if os.path.exists(fp):
        font_manager.fontManager.addfont(fp)

from compression_test.scripts.bench_iso_bw_and_fec_g3 import _encode_all_strides_for_video, payload_pps_stats
from compression_test.scripts.analyze_19traces_and_fec_opt import (
    build_fixed_r_schedule, eval_schedule_on_traces, load_field_trace,
)

# Independently calibrated Q-F-G-PSR parameters (zero refitting)
C_PKTS = 113.0
RHO_PLUS_1 = 113.0 / 74.646  # ~1.5138
C_VID = C_PKTS / RHO_PLUS_1
F_REF = 5.0
G_FIXED = 3
C0_I = 1.6784
ALPHA = 0.6172
ETA_P = 0.3181
DELTA_3 = 0.8520
GAMMA_CH = 1.2351

SLICE_TRACES = [
    ("11/29 0.86 km", "results/test_20261129_083055"),
    ("11/29 1.5 km",  "results/test_20261129_085313"),
    ("12/06 8.5 km #2", "results/test_20261206_013914"),
    ("12/06 8.5 km #1", "results/test_20261206_013615"),
    ("11/29 3.9 km",  "results/test_20261129_090802"),
]


def theory_ftx(q: np.ndarray | float) -> np.ndarray | float:
    gop_factor = G_FIXED / (1.0 + (G_FIXED - 1) * ETA_P)
    inner = (C_VID / F_REF) * gop_factor * ((1.0 - q) / (C0_I * q)) ** (1.0 / ALPHA)
    return F_REF * (inner ** (1.0 / DELTA_3))


def theory_feff(q: np.ndarray | float, psr: float) -> np.ndarray | float:
    return theory_ftx(q) * (psr ** GAMMA_CH)


def plot_from_summary(summary: dict):
    records = summary["records"]
    rmse_pure = summary["rmse_pure_tx_fps"]
    r2_pure = summary["r2_pure"]
    rmse_norm = summary["rmse_norm_collapse_tx_fps"]
    r2_norm = summary["r2_norm_collapse"]

    plt.rcParams["font.sans-serif"] = ["Noto Sans CJK TC", "Noto Sans CJK JP", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.5), dpi=180)
    q_grid = np.linspace(0.750, 0.892, 200)
    colors = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728", "#7f3c8d"]

    trace_psrs = []
    seen = set()
    for r in records:
        if r["trace_label"] not in seen:
            seen.add(r["trace_label"])
            trace_psrs.append((r["trace_label"], r["psr"]))

    for (label, psr), col in zip(trace_psrs, colors):
        f_th = theory_feff(q_grid, psr)
        pts = [r for r in records if r["trace_label"] == label]
        qs = [r["q_meas"] for r in pts]
        fs = [r["feff_meas"] for r in pts]
        psr_pct = psr * 100.0
        slice_rmse = float(np.sqrt(np.mean([(r["feff_meas"] - r["feff_pred_pure"]) ** 2 for r in pts])))
        ax1.plot(q_grid, f_th, "-", color=col, lw=2.0, alpha=0.9,
                 label=f"{label} (PSR {psr_pct:.1f}%, RMSE={slice_rmse:.2f})")
        ax1.scatter(qs, fs, s=46, color=col, edgecolor="white", linewidth=0.9, zorder=5)

    ax1.set_title("(a) 固定通道 PSR 與飽和 FEC：改變 Q 對應實測 F_eff vs. 理論曲線", fontsize=11.3, fontweight="bold")
    ax1.set_xlabel("目標結構相似性 Y-SSIM (Q)", fontsize=10.5)
    ax1.set_ylabel("有效解碼 TX 幀率 F_eff (fps)", fontsize=10.5)
    ax1.set_xlim(0.750, 0.892)
    ax1.set_ylim(0.0, 11.2)
    ax1.grid(True, ls="--", alpha=0.35)
    ax1.legend(loc="upper right", fontsize=8.3, framealpha=0.92)
    ax1.text(0.03, 0.05,
             f"40 點跨 (Q, PSR) 零重擬合總誤差:\nRMSE = {rmse_pure:.3f} TX fps | R² = {r2_pure:.4f}",
             transform=ax1.transAxes, fontsize=8.8, bbox=dict(boxstyle="round,pad=0.35", fc="#fff8e7", ec="#d4a017", alpha=0.95))

    ax1_r = ax1.twinx()
    ax1_r.set_ylim(0.0 * 6, 11.2 * 6)
    ax1_r.set_ylabel("RIFE 6× 重建顯示幀率 (fps)", fontsize=10)

    ax2.plot(q_grid, theory_ftx(q_grid), "-", color="#b22222", lw=2.4,
             label="對數可分離理論主幹 F_tx(Q, G=3)")
    markers = ["o", "s", "^", "D", "v"]
    for (label, psr), col, mk in zip(trace_psrs, colors, markers):
        pts = [r for r in records if r["trace_label"] == label]
        ax2.scatter([r["q_meas"] for r in pts], [r["norm_meas"] for r in pts],
                    s=46, marker=mk, color=col, edgecolor="white", linewidth=0.8, alpha=0.9,
                    label=f"實測除回 PSR^{GAMMA_CH:.2f}: {label}")

    ax2.set_title("(b) 通道因子歸一化坍縮：F_eff / PSR^1.24 重合單一 Q–F 關係", fontsize=11.3, fontweight="bold")
    ax2.set_xlabel("目標結構相似性 Y-SSIM (Q)", fontsize=10.5)
    ax2.set_ylabel("通道歸一化無損等效幀率 F_eff / PSR^1.235 (fps)", fontsize=10.5)
    ax2.set_xlim(0.750, 0.892)
    ax2.set_ylim(1.0, 11.2)
    ax2.grid(True, ls="--", alpha=0.35)
    ax2.legend(loc="upper right", fontsize=8.2, framealpha=0.92)
    ax2.text(0.04, 0.06,
             f"歸一化坍縮全 40 點:\nRMSE = {rmse_norm:.3f} TX fps | R² = {r2_norm:.4f}\n驗證 Q–F 與 PSR 可完全獨立分離",
             transform=ax2.transAxes, fontsize=8.8, bbox=dict(boxstyle="round,pad=0.35", fc="#eef6ff", ec="#4682b4", alpha=0.95))

    fig.suptitle("Q–F–G–PSR 方程式固定條件切片檢驗：固定 G=3、飽和 FEC 與各 PSR 下改變 Q 對 F_eff 之實測",
                 fontsize=12.6, fontweight="bold", y=0.98)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.87, bottom=0.12, wspace=0.30)

    for p_out in ("QFD/figures/fig6_qf_slice_verify.png", "report/images/fig6_qf_slice_verify.png"):
        fig.savefig(p_out, dpi=180, bbox_inches="tight")
        print(f"Saved {p_out}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plot-only", action="store_true")
    args = parser.parse_args()
    out_json = "compression_test/results/qfpsr_qf_slice_verify.json"
    if args.plot_only and os.path.exists(out_json):
        summary = json.load(open(out_json, encoding="utf-8"))
        plot_from_summary(summary)
        return

    t0 = time.perf_counter()
    vids = sorted(glob.glob("UAVdataset50/*.mp4"))
    assert len(vids) == 50

    base = json.load(open("compression_test/results/uav50_g3_isobw_and_fec.json", encoding="utf-8"))
    iso_pts = base["iso_bw_curve"]
    cache = json.load(open("compression_test/results/uav50_matched_raw_cache.json", encoding="utf-8"))
    g3_bal_entries = cache["matched_5"]["3"]

    stride_crf = {p["stride"]: p["crf"] for p in iso_pts if p["stride"] != 6}
    stride_data = {
        6: {
            "sz": [d["sizes"] for d in g3_bal_entries],
            "ssim": float(np.mean([d["ssim"] for d in g3_bal_entries])),
            "tx_fps": 5.0,
            "crf": 36.0,
        }
    }
    for p in iso_pts:
        if p["stride"] != 6:
            stride_data[p["stride"]] = {
                "sz": [None] * 50,
                "ssims": [0.0] * 50,
                "tx_fps": float(p["tx_fps"]),
                "crf": float(p["crf"]),
            }

    print(f"Encoding 50 UAVdataset50 videos across {len(stride_crf)} CRFs...", flush=True)
    with ProcessPoolExecutor(max_workers=6) as ex:
        for vp, res_dict in ex.map(_encode_all_strides_for_video, [(vp, stride_crf) for vp in vids]):
            vi = vids.index(vp)
            for s, (sz, sm) in res_dict.items():
                stride_data[s]["sz"][vi] = sz
                stride_data[s]["ssims"][vi] = sm

    for s in stride_crf:
        stride_data[s]["ssim"] = float(np.mean(stride_data[s]["ssims"]))

    # Load 5 real RF channel traces
    traces = []
    for label, td in SLICE_TRACES:
        info, arr = load_field_trace(td)
        traces.append((label, info["psr"] / 100.0, info, arr))

    records = []
    strides_ordered = [15, 12, 10, 8, 6, 5, 4, 3]
    for s in strides_ordered:
        d = stride_data[s]
        tx_fps = d["tx_fps"]
        q_meas = d["ssim"]
        st = payload_pps_stats(d["sz"], gop=3, tx_fps=tx_fps)
        sched = build_fixed_r_schedule(d["sz"], gop=3, tx_fps=tx_fps, r_per_gop=None, saturate=True)
        ftx_sched = sched["n_sent_blocks"] * 3 / 150.0
        for label, psr, info, arr in traces:
            surv, eff_fps, frz = eval_schedule_on_traces(sched, [arr], n_shifts=30)
            pred_pure = float(theory_feff(q_meas, psr))
            pred_cap = float(ftx_sched * (psr ** GAMMA_CH))
            records.append({
                "stride": s,
                "crf": d["crf"],
                "tx_fps_nom": tx_fps,
                "tx_fps_sched": round(ftx_sched, 4),
                "q_meas": round(q_meas, 4),
                "payload_pps": round(st["payload_pps"], 3),
                "fec_pct": round(st["fec_overhead_pct"], 2),
                "trace_label": label,
                "psr": round(psr, 5),
                "survival_meas": round(surv, 4),
                "feff_meas": round(eff_fps, 4),
                "feff_pred_pure": round(pred_pure, 4),
                "feff_pred_sched": round(pred_cap, 4),
                "norm_meas": round(eff_fps / (psr ** GAMMA_CH), 4),
                "ftx_theory": round(float(theory_ftx(q_meas)), 4),
            })

    y_meas = np.array([r["feff_meas"] for r in records])
    y_pure = np.array([r["feff_pred_pure"] for r in records])
    rmse_pure = float(np.sqrt(np.mean((y_meas - y_pure) ** 2)))
    r2_pure = float(1.0 - np.sum((y_meas - y_pure) ** 2) / np.sum((y_meas - y_meas.mean()) ** 2))
    mae_pure = float(np.mean(np.abs(y_meas - y_pure)))

    # Norm collapse against F_tx_theory(Q)
    n_meas = np.array([r["norm_meas"] for r in records])
    n_theo = np.array([r["ftx_theory"] for r in records])
    rmse_norm = float(np.sqrt(np.mean((n_meas - n_theo) ** 2)))
    r2_norm = float(1.0 - np.sum((n_meas - n_theo) ** 2) / np.sum((n_meas - n_meas.mean()) ** 2))

    summary = {
        "params": {
            "G": G_FIXED, "c0_I": C0_I, "alpha": ALPHA, "eta_P": ETA_P,
            "delta_3": DELTA_3, "gamma_ch": GAMMA_CH, "C_vid": round(C_VID, 3),
        },
        "n_points": len(records),
        "rmse_pure_tx_fps": round(rmse_pure, 4),
        "mae_pure_tx_fps": round(mae_pure, 4),
        "r2_pure": round(r2_pure, 4),
        "rmse_norm_collapse_tx_fps": round(rmse_norm, 4),
        "r2_norm_collapse": round(r2_norm, 4),
        "records": records,
    }
    out_json = "compression_test/results/qfpsr_qf_slice_verify.json"
    json.dump(summary, open(out_json, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
    print(f"\nDone in {time.perf_counter()-t0:.1f}s | n={len(records)} pts | pure Q-F-G-PSR RMSE={rmse_pure:.3f} TX fps, R^2={r2_pure:.4f} | collapse RMSE={rmse_norm:.3f}, R^2={r2_norm:.4f}")
    plot_from_summary(summary)


if __name__ == "__main__":
    main()
