#!/usr/bin/env python3
"""
Step 2 & 3:
- Fit Q(k) cleanly (both full CRF range and active non-saturated CRF range 18..38/42)
- Simulate H.265 GOP=1 and GOP=2 (CRF 34, 320x180, 222B/pkt, r=2 FEC packets/frame)
  over the 3 field test traces (083055=930m, 085313=1.5km, 090802=3.8km).
- Perform 2-point leave-one-out QFD verification using Log-Distance RSSI + Logistic PSR(RSSI).
"""
import csv
import json
import math
import os
import numpy as np
from scipy.optimize import curve_fit

LEGACY_DIR = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = LEGACY_DIR
DATA_DIR = os.path.abspath(os.path.join(LEGACY_DIR, "..", "data"))
RESULTS_DIR = os.path.abspath(os.path.join(LEGACY_DIR, "..", "..", "..", "results"))
C_PKTS = 113.0  # packets/sec from 11_29_test
SRC_FPS = 30000.0 / 1001.0  # 29.97003
FEC_R = 2  # redundant packets per frame

TESTS = [
    {"name": "930m",  "dist_m": 930.0,  "tag": "083055", "folder": "test_20261129_083055"},
    {"name": "1.5km", "dist_m": 1500.0, "tag": "085313", "folder": "test_20261129_085313"},
    {"name": "3.8km", "dist_m": 3800.0, "tag": "090802", "folder": "test_20261129_090802"},
]


def load_trace(folder):
    tp = os.path.join(RESULTS_DIR, folder, "trace_r1_s0_113pps.txt")
    sj = os.path.join(RESULTS_DIR, folder, "summary.json")
    with open(tp) as f:
        s = f.read().strip()
    mask = (np.frombuffer(s.encode(), dtype=np.uint8) - ord("0")).astype(np.uint8)
    with open(sj, encoding="utf-8") as f:
        summ = json.load(f)
    seg = summ["segments"][0]
    return mask, seg


def load_frames_csv(filename):
    path = os.path.join(OUT_DIR, filename)
    pkts, ssim_y, ssim_all, flags = [], [], [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            flags.append(row["flags"])
            pkts.append(int(row["pkts_222B"]))
            ssim_y.append(float(row["ssim_y"]))
            ssim_all.append(float(row["ssim_all"]))
    return np.array(pkts, dtype=np.int64), np.array(ssim_y), np.array(ssim_all), flags


def simulate_gop1_on_trace(mask, frame_pkts, frame_ssims, r_fec=2, n_offsets=None):
    """
    Simulate frame-by-frame packet transmission over the empirical loss mask.
    1) Direct single-pass simulation starting at packet 0 of the 16,950-pkt trace,
       sampling frames from the 30fps source as TX becomes idle (TX_H265_Video.py behavior)
       AND consecutive-frame streaming.
    2) Stationary multi-offset sweep over all starting packet positions in the trace
       (wrapping trace circularly? No, stopping before end of trace so only real contiguous trace slices are used,
       averaged over evenly spaced offsets or all offsets).
    """
    N = len(mask)
    M = len(frame_pkts)

    # --- A. Realistic TX-paced single-pass simulation (0..16950) ---
    # TX sends at C_PKTS = 113 pps; source produces frames at SRC_FPS = 29.97 fps.
    # When TX finishes sending a frame (x_i + r_fec packets), it grabs the latest source frame:
    # src_idx = int(round(pkt_cursor / C_PKTS * SRC_FPS)) % M
    pkt_cursor = 0
    tx_frames_paced = []
    ok_paced = []
    ssim_paced = []
    # Also track per-second decoded frames (150 seconds)
    sec_decoded = np.zeros(N // 113, dtype=np.int64)
    sec_tx = np.zeros(N // 113, dtype=np.int64)

    while True:
        src_idx = int(pkt_cursor / C_PKTS * SRC_FPS) % M
        x = int(frame_pkts[src_idx])
        n_send = x + r_fec
        if pkt_cursor + n_send > N:
            break
        lost = int(mask[pkt_cursor:pkt_cursor + n_send].sum())
        dec = (lost <= r_fec)
        tx_frames_paced.append(n_send)
        ok_paced.append(dec)
        if dec:
            ssim_paced.append(float(frame_ssims[src_idx]))
        sec_idx = min(len(sec_tx) - 1, (pkt_cursor + n_send - 1) // 113)
        sec_tx[sec_idx] += 1
        if dec:
            sec_decoded[sec_idx] += 1
        pkt_cursor += n_send

    # Also compute without FEC (r=0) on the exact same paced TX schedule for comparison
    pkt_cursor0 = 0
    ok_paced_nofec = []
    while True:
        src_idx = int(pkt_cursor0 / C_PKTS * SRC_FPS) % M
        x = int(frame_pkts[src_idx])
        if pkt_cursor0 + x > N:
            break
        lost = int(mask[pkt_cursor0:pkt_cursor0 + x].sum())
        ok_paced_nofec.append(lost == 0)
        pkt_cursor0 += x

    # --- B. Stationary sweep across starting offsets (non-circular contiguous trace) ---
    # Use e.g. 200 evenly spaced starting offsets across 0..N//2? Better: start at each offset and run 1 pass?
    # Wait: if we start at offset `off` in [0, 500) and run consecutive frames until end of trace:
    # Even simpler and exact: test every frame i=0..M-1 placed at evenly-spaced positions across the trace!
    # Specifically, tile or shift: for offset in range(0, 113, 1) (every phase within 1 second = 113 offsets),
    # run contiguous trace from `offset` to `N`.
    all_ok = []
    all_ok_nofec = []
    for off in range(0, 113, 3):  # 38 phase offsets across 1 second
        cur = off
        f_idx = 0
        while cur + int(frame_pkts[f_idx % M]) + r_fec <= N:
            n_send = int(frame_pkts[f_idx % M]) + r_fec
            lost = int(mask[cur:cur + n_send].sum())
            all_ok.append(lost <= r_fec)
            cur += n_send
            f_idx += 1

        cur0 = off
        f_idx0 = 0
        while cur0 + int(frame_pkts[f_idx0 % M]) <= N:
            x0 = int(frame_pkts[f_idx0 % M])
            lost0 = int(mask[cur0:cur0 + x0].sum())
            all_ok_nofec.append(lost0 == 0)
            cur0 += x0
            f_idx0 += 1

    dur_sec = N / C_PKTS
    p_dec_paced = float(np.mean(ok_paced))
    f_tx_paced = len(ok_paced) / dur_sec
    f_eff_paced = float(np.sum(ok_paced)) / dur_sec

    p_dec_sweep = float(np.mean(all_ok))
    avg_n_send = float(frame_pkts.mean() + r_fec)
    f_tx_mean = min(SRC_FPS, C_PKTS / avg_n_send)
    f_eff_sweep = f_tx_mean * p_dec_sweep

    p_dec_nofec = float(np.mean(all_ok_nofec))
    f_tx_nofec = min(SRC_FPS, C_PKTS / float(frame_pkts.mean()))
    f_eff_nofec = f_tx_nofec * p_dec_nofec

    return {
        "paced_tx_frames": len(ok_paced),
        "paced_dec_frames": int(np.sum(ok_paced)),
        "paced_p_dec": p_dec_paced,
        "paced_f_tx": f_tx_paced,
        "paced_f_eff": f_eff_paced,
        "paced_ssim_mean": float(np.mean(ssim_paced)) if ssim_paced else 0.0,
        "paced_p_dec_nofec": float(np.mean(ok_paced_nofec)),
        "paced_f_eff_nofec": float(np.sum(ok_paced_nofec)) / dur_sec,
        "sweep_p_dec": p_dec_sweep,
        "sweep_f_tx": f_tx_mean,
        "sweep_f_eff": f_eff_sweep,
        "sweep_p_dec_nofec": p_dec_nofec,
        "sweep_f_eff_nofec": f_eff_nofec,
        "sec_decoded": sec_decoded.tolist(),
        "sec_tx": sec_tx.tolist(),
    }


def simulate_gop2_on_trace(mask, frame_pkts, r_fec=2):
    """
    Simulate GOP=2 (I-frame + P-frame) on the empirical trace.
    Frame 2g is I-frame; frame 2g+1 is P-frame (decodes ONLY if I-frame also decoded).
    """
    N = len(mask)
    M = len(frame_pkts)
    num_gops = M // 2

    all_i_ok = []
    all_p_indep_ok = []
    all_p_causal_ok = []
    all_dec = []

    for off in range(0, 113, 3):
        cur = off
        g = 0
        while True:
            idx_i = (2 * g) % (2 * num_gops)
            idx_p = idx_i + 1
            ni = int(frame_pkts[idx_i]) + r_fec
            np_ = int(frame_pkts[idx_p]) + r_fec
            if cur + ni + np_ > N:
                break
            i_ok = (int(mask[cur:cur + ni].sum()) <= r_fec)
            p_indep_ok = (int(mask[cur + ni:cur + ni + np_].sum()) <= r_fec)
            p_causal_ok = i_ok and p_indep_ok
            all_i_ok.append(i_ok)
            all_p_indep_ok.append(p_indep_ok)
            all_p_causal_ok.append(p_causal_ok)
            all_dec.append(i_ok)
            all_dec.append(p_causal_ok)
            cur += ni + np_
            g += 1

    avg_n_send = float(frame_pkts[:2 * num_gops].mean() + r_fec)
    f_tx = min(SRC_FPS, C_PKTS / avg_n_send)
    p_dec = float(np.mean(all_dec))
    return {
        "p_i": float(np.mean(all_i_ok)),
        "p_p_indep": float(np.mean(all_p_indep_ok)),
        "p_p_causal": float(np.mean(all_p_causal_ok)),
        "p_dec_gop2": p_dec,
        "f_tx": f_tx,
        "f_eff": f_tx * p_dec,
    }


def binom_p_dec(k, p_succ, r_fec):
    """Exact i.i.d. binomial probability that <= r_fec out of k+r_fec packets are lost."""
    n = int(round(k)) + r_fec
    q_loss = 1.0 - p_succ
    total = 0.0
    for j in range(0, min(r_fec, n) + 1):
        total += math.comb(n, j) * (q_loss ** j) * (p_succ ** (n - j))
    return total


def expected_p_dec_dist(frame_pkts, p_succ, r_fec):
    """Average i.i.d. P_dec over the empirical per-frame packet size distribution."""
    vals, counts = np.unique(frame_pkts, return_counts=True)
    probs = np.array([binom_p_dec(int(v), p_succ, r_fec) for v in vals])
    return float(np.sum(probs * counts) / np.sum(counts))


def logistic_q(k, beta, gamma):
    return 1.0 / (1.0 + gamma * np.exp(-beta * k))


def main():
    with open(os.path.join(DATA_DIR, "encoding_summary.json")) as f:
        enc_sum = json.load(f)

    # 1. Refit Q(k) on active range CRF 18..38 (and 18..42) to show saturation behavior clearly
    gop1_rows = enc_sum["gop1"]
    active = [r for r in gop1_rows if r["crf"] <= 38]
    ks_act = np.array([r["pkts_mean"] for r in active])
    qs_act_y = np.array([r["ssim_y_mean"] for r in active])
    qs_act_all = np.array([r["ssim_all_mean"] for r in active])

    popt_act_y, _ = curve_fit(logistic_q, ks_act, qs_act_y, p0=[0.1, 3.0], maxfev=10000)
    popt_act_all, _ = curve_fit(logistic_q, ks_act, qs_act_all, p0=[0.1, 1.5], maxfev=10000)
    rmse_act_y = float(np.sqrt(np.mean((qs_act_y - logistic_q(ks_act, *popt_act_y)) ** 2)))
    rmse_act_all = float(np.sqrt(np.mean((qs_act_all - logistic_q(ks_act, *popt_act_all)) ** 2)))

    # Check inversion k(Q) at CRF 34
    r34 = next(r for r in gop1_rows if r["crf"] == 34)
    q34_y = r34["ssim_y_mean"]
    q34_all = r34["ssim_all_mean"]
    k_inv_y = (1.0 / popt_act_y[0]) * math.log(popt_act_y[1] * q34_y / (1.0 - q34_y))
    k_inv_all = (1.0 / popt_act_all[0]) * math.log(popt_act_all[1] * q34_all / (1.0 - q34_all))

    print("=== Step 1 Refit Q(k) on active CRF 18..38 ===")
    print(f"Y-SSIM:   beta_c={popt_act_y[0]:.5f}, gamma_c={popt_act_y[1]:.4f}, RMSE={rmse_act_y:.5f}")
    print(f"  At CRF=34 (Q_Y={q34_y:.4f}, actual k={r34['pkts_mean']:.2f}): k_inv(Q)={k_inv_y:.2f} pkts (err {k_inv_y - r34['pkts_mean']:+.2f})")
    print(f"All-SSIM: beta_c={popt_act_all[0]:.5f}, gamma_c={popt_act_all[1]:.4f}, RMSE={rmse_act_all:.5f}")
    print(f"  At CRF=34 (Q_All={q34_all:.4f}, actual k={r34['pkts_mean']:.2f}): k_inv(Q)={k_inv_all:.2f} pkts (err {k_inv_all - r34['pkts_mean']:+.2f})")

    # 2. Load CRF=34 GOP=1 and GOP=2 frame sequences
    pkts_g1, ssim_y_g1, ssim_all_g1, _ = load_frames_csv("frames_crf34_gop1_ultrafast.csv")
    pkts_g2, ssim_y_g2, ssim_all_g2, _ = load_frames_csv("frames_crf34_gop2_ultrafast.csv")

    print("\n=== Step 2: Trace Simulation Results (H.265 CRF=34, 320x180, 222B/pkt, FEC r=2) ===")
    sim_results = {}
    for t in TESTS:
        mask, seg = load_trace(t["folder"])
        res1 = simulate_gop1_on_trace(mask, pkts_g1, ssim_y_g1, r_fec=FEC_R)
        res2 = simulate_gop2_on_trace(mask, pkts_g2, r_fec=FEC_R)

        p_emp = 1.0 - float(mask.mean())
        p_dec_iid = expected_p_dec_dist(pkts_g1, p_emp, FEC_R)
        p_dec_iid_nofec = expected_p_dec_dist(pkts_g1, p_emp, 0)
        f_tx_g1 = min(SRC_FPS, C_PKTS / (float(pkts_g1.mean()) + FEC_R))

        # Also Gilbert Monte Carlo with empirical (p_loss, L)
        L = float(seg["mean_burst_L"])
        p_loss = 1.0 - p_emp
        sim_results[t["name"]] = {
            "dist_m": t["dist_m"],
            "tag": t["tag"],
            "rssi_mean": float(seg["rssi_mean"]),
            "rssi_median": float(seg["rssi_median"]),
            "rssi_std": float(seg["rssi_std"]),
            "psr": p_emp,
            "p_loss": p_loss,
            "mean_burst_L": L,
            "burst_max": int(seg["burst_max"]),
            "gop1": res1,
            "gop2": res2,
            "iid_p_dec_fec2": p_dec_iid,
            "iid_f_eff_fec2": f_tx_g1 * p_dec_iid,
            "iid_p_dec_nofec": p_dec_iid_nofec,
        }
        print(f"[{t['name']:5s} | {t['tag']}] RSSI={seg['rssi_mean']:5.1f} dBm, PSR={p_emp*100:6.2f}%, L={L:4.2f}")
        print(f"  GOP1 (r=2):  Trace P_dec={res1['sweep_p_dec']*100:6.2f}% (paced {res1['paced_p_dec']*100:6.2f}%), "
              f"F_tx={res1['sweep_f_tx']:.2f}, F_eff={res1['sweep_f_eff']:.2f} fps (paced {res1['paced_f_eff']:.2f})")
        print(f"  GOP1 (r=0):  Trace P_dec={res1['sweep_p_dec_nofec']*100:6.2f}%, F_eff={res1['sweep_f_eff_nofec']:.2f} fps")
        print(f"  GOP1 (iid):  Binom P_dec={p_dec_iid*100:6.2f}%, F_eff={f_tx_g1*p_dec_iid:.2f} fps")
        print(f"  GOP2 (r=2):  Trace P_I={res2['p_i']*100:5.2f}%, P_P_ind={res2['p_p_indep']*100:5.2f}%, "
              f"P_dec_GOP2={res2['p_dec_gop2']*100:5.2f}%, F_tx={res2['f_tx']:.2f}, F_eff={res2['f_eff']:.2f} fps")

    # 3. Step 3: Two-point leave-one-out QFD predictions
    print("\n=== Step 3: Two-Point QFD Predictions (Leave-One-Out) ===")
    def logit(p):
        return math.log(p / (1.0 - p))

    def sigm(x):
        return 1.0 / (1.0 + math.exp(-x))

    # Also test using k_mean = 17.07 (or k_inv_y) in QFD equation
    k_actual = float(pkts_g1.mean())
    f_tx_actual = C_PKTS / (k_actual + FEC_R)
    f_tx_k_inv = C_PKTS / (k_inv_y + FEC_R)

    loo_results = []
    pairs = [("930m", "1.5km", "3.8km"), ("930m", "3.8km", "1.5km"), ("1.5km", "3.8km", "930m")]
    for a_name, b_name, c_name in pairs:
        A, B, C = sim_results[a_name], sim_results[b_name], sim_results[c_name]
        # 1) Log-distance RSSI decay -> path-loss exponent n
        n_pl = (A["rssi_mean"] - B["rssi_mean"]) / (10.0 * math.log10(B["dist_m"] / A["dist_m"]))
        rssi_c_pred = A["rssi_mean"] - 10.0 * n_pl * math.log10(C["dist_m"] / A["dist_m"])

        # 2) Logistic RSSI -> PSR
        slope_a = (logit(A["psr"]) - logit(B["psr"])) / (A["rssi_mean"] - B["rssi_mean"])
        rssi_50 = A["rssi_mean"] - logit(A["psr"]) / slope_a
        psr_c_pred = sigm(slope_a * (rssi_c_pred - rssi_50))

        # 3) QFD P_dec from predicted PSR (both binomial over frame dist and scalar k_actual / k_inv)
        p_dec_c_pred_dist = expected_p_dec_dist(pkts_g1, psr_c_pred, FEC_R)
        p_dec_c_pred_k17 = binom_p_dec(round(k_actual), psr_c_pred, FEC_R)
        f_eff_c_pred_dist = f_tx_actual * p_dec_c_pred_dist
        f_eff_c_pred_k17 = f_tx_actual * p_dec_c_pred_k17

        # 4) Also direct 2-point logistic on P_dec(RSSI) directly? Let's check what that gives too!
        # Wait: at 930m trace P_dec = 1.0000! You can't take logit(1.0) without clipping, whereas PSR < 1.0 (0.999174) IS finite!
        # That's a great reason why fitting PSR(RSSI) from packet telemetry and feeding into P_dec(k, p(D), r) works!

        # 5) Also Rayleigh 1-param outage model calibrated on mean threshold of the 2 points
        r_th_a = A["rssi_mean"] + 10.0 * math.log10(-math.log(A["psr"]))
        r_th_b = B["rssi_mean"] + 10.0 * math.log10(-math.log(B["psr"]))
        r_th_mean = 0.5 * (r_th_a + r_th_b)
        psr_c_ray = math.exp(-(10.0 ** ((r_th_mean - rssi_c_pred) / 10.0)))
        p_dec_c_ray = expected_p_dec_dist(pkts_g1, psr_c_ray, FEC_R)
        f_eff_c_ray = f_tx_actual * p_dec_c_ray

        row = {
            "fit_pair": f"{a_name} + {b_name}",
            "target": c_name,
            "path_loss_n": n_pl,
            "rssi_pred": rssi_c_pred,
            "rssi_actual": C["rssi_mean"],
            "logistic_a": slope_a,
            "logistic_rssi50": rssi_50,
            "psr_pred_logistic": psr_c_pred,
            "psr_pred_rayleigh": psr_c_ray,
            "psr_actual": C["psr"],
            "p_dec_pred_logistic": p_dec_c_pred_dist,
            "p_dec_pred_rayleigh": p_dec_c_ray,
            "p_dec_actual_trace": C["gop1"]["sweep_p_dec"],
            "p_dec_actual_iid": C["iid_p_dec_fec2"],
            "f_eff_pred_logistic": f_eff_c_pred_dist,
            "f_eff_pred_rayleigh": f_eff_c_ray,
            "f_eff_actual_trace": C["gop1"]["sweep_f_eff"],
            "f_eff_actual_paced": C["gop1"]["paced_f_eff"],
        }
        loo_results.append(row)

        print(f"Fit ({a_name} + {b_name}) -> Predict {c_name}:")
        print(f"  n = {n_pl:.3f}, RSSI pred = {rssi_c_pred:.2f} vs actual {C['rssi_mean']:.2f} dBm")
        print(f"  Logistic PSR pred = {psr_c_pred*100:.2f}% (Rayleigh {psr_c_ray*100:.2f}%) vs actual {C['psr']*100:.2f}%")
        print(f"  QFD P_dec pred = {p_dec_c_pred_dist*100:.2f}% (Rayleigh {p_dec_c_ray*100:.2f}%) vs Trace {C['gop1']['sweep_p_dec']*100:.2f}% (i.i.d. {C['iid_p_dec_fec2']*100:.2f}%)")
        print(f"  QFD F_eff pred = {f_eff_c_pred_dist:.2f} fps (Rayleigh {f_eff_c_ray:.2f}) vs Trace {C['gop1']['sweep_f_eff']:.2f} fps (paced {C['gop1']['paced_f_eff']:.2f})")

    # 4. Also check QFD Log-Conservation Balance at all 3 distances (using actual trace vs i.i.d.)
    print("\n=== QFD Log-Conservation Balance Check (CRF=34, GOP=1, r=2, C_pkts=113) ===")
    print(f"ln(C_pkts) = {math.log(C_PKTS):.4f}")
    for name in ["930m", "1.5km", "3.8km"]:
        s = sim_results[name]
        f_eff = s["gop1"]["sweep_f_eff"]
        p_dec = s["gop1"]["sweep_p_dec"]
        rho_eff = FEC_R / k_actual
        lhs = math.log(f_eff) + math.log(k_actual) + math.log(1.0 + rho_eff) - math.log(p_dec)
        # Also with k_inv(Q)
        rho_inv = FEC_R / k_inv_y
        f_eff_inv = (C_PKTS / (k_inv_y + FEC_R)) * p_dec
        lhs_inv = math.log(f_eff_inv) + math.log(k_inv_y) + math.log(1.0 + rho_inv) - math.log(p_dec)
        print(f"  {name:5s}: ln(F)={math.log(f_eff):+.4f} + ln(k)={math.log(k_actual):.4f} + ln(1+rho)={math.log(1+rho_eff):.4f} - ln(P_dec)={-math.log(p_dec):+.4f} = {lhs:.4f} (vs ln C={math.log(C_PKTS):.4f})")

    # 5. Also verify QFD GOP=2 equation at the 3 distances!
    print("\n=== Updated QFD Equation Check for GOP=2 (CRF=34, r=2, C_pkts=113) ===")
    k_i_mean = float(pkts_g2[0::2].mean())
    k_p_mean = float(pkts_g2[1::2].mean())
    k_bar_g2 = 0.5 * (k_i_mean + k_p_mean)
    rho_g2 = FEC_R / k_bar_g2
    f_tx_g2 = min(SRC_FPS, C_PKTS / (k_bar_g2 + FEC_R))
    for name in ["930m", "1.5km", "3.8km"]:
        s = sim_results[name]
        p_emp = s["psr"]
        p_i_iid = expected_p_dec_dist(pkts_g2[0::2], p_emp, FEC_R)
        p_p_iid = expected_p_dec_dist(pkts_g2[1::2], p_emp, FEC_R)
        p_dec_g2_iid = 0.5 * p_i_iid * (1.0 + p_p_iid)
        p_dec_g2_trace = s["gop2"]["p_dec_gop2"]
        print(f"  {name:5s}: k_I={k_i_mean:.2f}, k_P={k_p_mean:.2f}, k_bar={k_bar_g2:.2f}, F_tx={f_tx_g2:.2f} | "
              f"P_dec_GOP2(iid)={p_dec_g2_iid*100:.2f}% -> F_eff={f_tx_g2*p_dec_g2_iid:.2f} | "
              f"P_dec_GOP2(Trace)={p_dec_g2_trace*100:.2f}% -> F_eff={s['gop2']['f_eff']:.2f}")

    out_all = {
        "q_fit_active_18_38": {
            "y_ssim": {"beta_c": float(popt_act_y[0]), "gamma_c": float(popt_act_y[1]), "rmse": rmse_act_y, "k_inv_crf34": k_inv_y},
            "all_ssim": {"beta_c": float(popt_act_all[0]), "gamma_c": float(popt_act_all[1]), "rmse": rmse_act_all, "k_inv_crf34": k_inv_all},
        },
        "k_actual_crf34_gop1": k_actual,
        "k_i_crf34_gop2": k_i_mean,
        "k_p_crf34_gop2": k_p_mean,
        "sim_results": sim_results,
        "loo_results": loo_results,
    }
    with open(os.path.join(OUT_DIR, "qfd_verification_results.json"), "w") as f:
        json.dump(out_all, f, indent=2)
    print("\nSaved qfd_verification_results.json")


if __name__ == "__main__":
    main()
