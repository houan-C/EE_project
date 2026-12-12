#!/usr/bin/env python3
"""
Step 1: Encode /tmp/ref_320x180.y4m with libx265 (GOP=1 and GOP=2) across CRFs,
extract per-frame sizes and SSIM, and fit Q(k) = 1 / (1 + gamma_c * exp(-beta_c * k)).
"""
import csv
import json
import math
import os
import re
import subprocess
import numpy as np
from scipy.optimize import curve_fit

LEGACY_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.abspath(os.path.join(LEGACY_DIR, "..", "data"))
REF_Y4M = "/tmp/ref_320x180.y4m"
OUT_DIR = LEGACY_DIR
os.makedirs(DATA_DIR, exist_ok=True)

PAYLOAD_BYTES = 222  # 230 B RF packet - 8 B FEC/frame header (per fec_sim.py)
CRFS = [18, 22, 26, 30, 34, 38, 42, 46, 50]


def encode_and_measure(crf, gop=1, preset="ultrafast", tune="zerolatency"):
    tag = f"crf{crf}_gop{gop}_{preset}"
    hevc_path = f"/tmp/{tag}.hevc"
    ssim_log = f"/tmp/{tag}_ssim.log"

    x265_params = f"keyint={gop}:min-keyint={gop}:scenecut=0:bframes=0"
    cmd = [
        "ffmpeg", "-v", "error", "-y",
        "-i", REF_Y4M,
        "-c:v", "libx265",
        "-preset", preset,
    ]
    if tune:
        cmd += ["-tune", tune]
    cmd += [
        "-x265-params", x265_params,
        "-crf", str(crf),
        "-f", "hevc",
        hevc_path,
    ]
    subprocess.run(cmd, check=True)

    # Extract per-frame packet sizes from raw HEVC stream
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "packet=size,flags", "-of", "csv=p=0", hevc_path],
        capture_output=True, text=True, check=True
    )
    sizes = []
    flags = []
    for line in probe.stdout.strip().splitlines():
        parts = line.strip().split(",")
        if len(parts) >= 2:
            sizes.append(int(parts[0]))
            flags.append(parts[1])

    # Compute per-frame SSIM using ffmpeg ssim filter against REF_Y4M
    # Decode raw hevc at same fps (30000/1001)
    cmd_ssim = [
        "ffmpeg", "-v", "error", "-y",
        "-r", "30000/1001", "-i", hevc_path,
        "-i", REF_Y4M,
        "-lavfi", f"ssim=stats_file={ssim_log}",
        "-f", "null", "-"
    ]
    res_ssim = subprocess.run(cmd_ssim, capture_output=True, text=True, check=True)

    y_ssims = []
    all_ssims = []
    with open(ssim_log) as f:
        for line in f:
            m_y = re.search(r"Y:([0-9.]+)", line)
            m_a = re.search(r"All:([0-9.]+)", line)
            if m_y:
                y_ssims.append(float(m_y.group(1)))
            if m_a:
                all_ssims.append(float(m_a.group(1)))

    sizes_arr = np.array(sizes, dtype=np.int64)
    pkts_arr = np.ceil(sizes_arr / PAYLOAD_BYTES).astype(np.int64)
    y_arr = np.array(y_ssims, dtype=np.float64)
    all_arr = np.array(all_ssims, dtype=np.float64)

    # Save per-frame data for CRF 34 (GOP1 & GOP2)
    if crf == 34:
        csv_path = os.path.join(OUT_DIR, f"frames_{tag}.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["frame_idx", "flags", "bytes", "pkts_222B", "ssim_y", "ssim_all"])
            for idx in range(len(sizes_arr)):
                w.writerow([idx, flags[idx], int(sizes_arr[idx]), int(pkts_arr[idx]),
                            f"{y_arr[idx]:.6f}", f"{all_arr[idx]:.6f}"])

    return {
        "crf": crf,
        "gop": gop,
        "preset": preset,
        "n_frames": len(sizes_arr),
        "bytes_mean": float(sizes_arr.mean()),
        "bytes_std": float(sizes_arr.std()),
        "bytes_min": int(sizes_arr.min()),
        "bytes_max": int(sizes_arr.max()),
        "pkts_mean": float(pkts_arr.mean()),
        "pkts_std": float(pkts_arr.std()),
        "pkts_median": float(np.median(pkts_arr)),
        "pkts_min": int(pkts_arr.min()),
        "pkts_max": int(pkts_arr.max()),
        "ssim_y_mean": float(y_arr.mean()),
        "ssim_y_std": float(y_arr.std()),
        "ssim_all_mean": float(all_arr.mean()),
        "ssim_all_std": float(all_arr.std()),
        "i_bytes_mean": float(sizes_arr[0::gop].mean()) if gop > 1 else float(sizes_arr.mean()),
        "p_bytes_mean": float(sizes_arr[1::gop].mean()) if gop > 1 else 0.0,
        "i_pkts_mean": float(pkts_arr[0::gop].mean()) if gop > 1 else float(pkts_arr.mean()),
        "p_pkts_mean": float(pkts_arr[1::gop].mean()) if gop > 1 else 0.0,
    }


def logistic_q(k, beta, gamma):
    return 1.0 / (1.0 + gamma * np.exp(-beta * k))


def main():
    rows_gop1 = []
    print("=== H.265 GOP=1, 320x180, ultrafast+zerolatency ===")
    for crf in CRFS:
        r = encode_and_measure(crf, gop=1, preset="ultrafast", tune="zerolatency")
        rows_gop1.append(r)
        print(f"CRF={crf:2d} | bytes={r['bytes_mean']:7.1f}±{r['bytes_std']:5.1f} "
              f"| pkts={r['pkts_mean']:5.2f} (med {r['pkts_median']:.0f}, [{r['pkts_min']},{r['pkts_max']}]) "
              f"| SSIM_Y={r['ssim_y_mean']:.4f} | SSIM_All={r['ssim_all_mean']:.4f}")

    # Fit Q(k) = 1 / (1 + gamma * exp(-beta * k))
    ks = np.array([r["pkts_mean"] for r in rows_gop1])
    qs_y = np.array([r["ssim_y_mean"] for r in rows_gop1])
    qs_all = np.array([r["ssim_all_mean"] for r in rows_gop1])

    popt_y, _ = curve_fit(logistic_q, ks, qs_y, p0=[0.1, 1.0], maxfev=10000)
    popt_all, _ = curve_fit(logistic_q, ks, qs_all, p0=[0.1, 1.0], maxfev=10000)

    pred_y = logistic_q(ks, *popt_y)
    pred_all = logistic_q(ks, *popt_all)
    rmse_y = float(np.sqrt(np.mean((qs_y - pred_y) ** 2)))
    rmse_all = float(np.sqrt(np.mean((qs_all - pred_all) ** 2)))

    # Also test linearized log-odds regression: ln((1-Q)/Q) = ln(gamma) - beta * k
    logit_y = np.log((1.0 - qs_y) / qs_y)
    slope_y, intercept_y = np.polyfit(ks, logit_y, 1)
    beta_lin_y, gamma_lin_y = -slope_y, float(np.exp(intercept_y))

    print("\n--- Q(k) Fit (GOP=1, Y-SSIM) ---")
    print(f"Nonlinear LS: beta_c={popt_y[0]:.6f}, gamma_c={popt_y[1]:.6f}, RMSE={rmse_y:.5f}")
    print(f"Logit Linear: beta_c={beta_lin_y:.6f}, gamma_c={gamma_lin_y:.6f}")
    print("--- Q(k) Fit (GOP=1, All-SSIM) ---")
    print(f"Nonlinear LS: beta_c={popt_all[0]:.6f}, gamma_c={popt_all[1]:.6f}, RMSE={rmse_all:.5f}")

    # Also measure GOP=2 across CRFs for comparison & updated QFD verification
    rows_gop2 = []
    print("\n=== H.265 GOP=2, 320x180, ultrafast+zerolatency ===")
    for crf in CRFS:
        r = encode_and_measure(crf, gop=2, preset="ultrafast", tune="zerolatency")
        rows_gop2.append(r)
        print(f"CRF={crf:2d} | avg_bytes={r['bytes_mean']:7.1f} (I={r['i_bytes_mean']:.0f}, P={r['p_bytes_mean']:.0f}) "
              f"| avg_pkts={r['pkts_mean']:5.2f} (I={r['i_pkts_mean']:.2f}, P={r['p_pkts_mean']:.2f}) "
              f"| SSIM_Y={r['ssim_y_mean']:.4f} | SSIM_All={r['ssim_all_mean']:.4f}")

    # Also check GOP=1 CRF=34 with preset=fast for comparison
    r_fast = encode_and_measure(34, gop=1, preset="fast", tune=None)
    print(f"\n[Reference preset=fast CRF=34 GOP=1] bytes={r_fast['bytes_mean']:.1f}, "
          f"pkts={r_fast['pkts_mean']:.2f}, SSIM_Y={r_fast['ssim_y_mean']:.4f}, SSIM_All={r_fast['ssim_all_mean']:.4f}")

    out_json = {
        "gop1": rows_gop1,
        "gop2": rows_gop2,
        "gop1_crf34_fast": r_fast,
        "fit_gop1_ssim_y": {"beta_c": float(popt_y[0]), "gamma_c": float(popt_y[1]), "rmse": rmse_y,
                            "beta_c_logit": float(beta_lin_y), "gamma_c_logit": float(gamma_lin_y)},
        "fit_gop1_ssim_all": {"beta_c": float(popt_all[0]), "gamma_c": float(popt_all[1]), "rmse": rmse_all},
    }
    with open(os.path.join(DATA_DIR, "encoding_summary.json"), "w") as f:
        json.dump(out_json, f, indent=2)
    print("\nSaved encoding_summary.json")


if __name__ == "__main__":
    main()
