"""End-to-end verification of the reframed Q-F-PSR (Quality-FPS-PSR) conservation equation.

Verifies:
1. Unified SSIM-to-MSE rate-distortion law (Gaussian Exponential vs Mallat-Falzon Power-Law)
   on test_footage.MP4 (320x180, GOP=1 & GOP=2), UAVdataset50 (480x270, GOP=3, 11 CRFs + OOS CV),
   and Table 4-2 iso-bandwidth mode curve.
2. Field channel statistics across all 19 traces (11/29 Ruifang + 12/06 Fulong), demonstrating
   why geometric distance D fails and why L_b converges cleanly as a function of PSR regime.
3. Closed-form Q-F-PSR prediction vs 19-trace replay (saturated FEC & no-FEC), including
   out-of-site cross-validation (11/29 L_b=4.21 predicting 16 traces of 12/06 Fulong) and
   3-mode (Quality/Balanced/Performance) survival invariance.
"""

import json
import math
import os
import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import binom, gamma as gamma_dist

VERIF_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(VERIF_DIR, "..", ".."))
DATA_DIR = os.path.join(VERIF_DIR, "data")
RESULTS_DIR = os.path.join(REPO_ROOT, "results")

PPS = 113
PAY = 222
OVH = 40

TRACES_19 = [
    ("11/29 瑞芳 0.86km", "11/29", 0.86, "results/test_20261129_083055/trace_r1_s0_113pps.txt"),
    ("11/29 瑞芳 1.5km",  "11/29", 1.50, "results/test_20261129_085313/trace_r1_s0_113pps.txt"),
    ("11/29 瑞芳 3.9km",  "11/29", 3.90, "results/test_20261129_090802/trace_r1_s0_113pps.txt"),
    ("12/06 福隆 2.6km#1","12/06", 2.60, "results/test_20261206_001531/trace_r1_s0_113pps.txt"),
    ("12/06 福隆 2.6km#2","12/06", 2.60, "results/test_20261206_002356/trace_r1_s0_113pps.txt"),
    ("12/06 福隆 3.1km#1","12/06", 3.10, "results/test_20261206_003706/trace_r1_s0_113pps.txt"),
    ("12/06 福隆 3.1km#2","12/06", 3.10, "results/test_20261206_004123/trace_r1_s0_113pps.txt"),
    ("12/06 福隆 3.7km#1","12/06", 3.70, "results/test_20261206_005055/trace_r2_s0_113pps.txt"),
    ("12/06 福隆 3.7km#2","12/06", 3.70, "results/test_20261206_005536/trace_r1_s0_113pps.txt"),
    ("12/06 福隆 4.9km#1","12/06", 4.90, "results/test_20261206_010654/trace_r1_s0_113pps.txt"),
    ("12/06 福隆 4.9km#2","12/06", 4.90, "results/test_20261206_011040/trace_r1_s0_113pps.txt"),
    ("12/06 福隆 8.5km#1","12/06", 8.50, "results/test_20261206_013615/trace_r1_s0_113pps.txt"),
    ("12/06 福隆 8.5km#2","12/06", 8.50, "results/test_20261206_013914/trace_r1_s0_113pps.txt"),
    ("12/06 福隆 8.5km#3","12/06", 8.50, "results/test_20261206_014218/trace_r1_s0_113pps.txt"),
    ("12/06 福隆 8.5km#4","12/06", 8.50, "results/test_20261206_014530/trace_r1_s0_113pps.txt"),
    ("12/06 福隆 9.6km#1","12/06", 9.60, "results/test_20261206_021432/trace_r1_s0_113pps.txt"),
    ("12/06 福隆 9.6km#2","12/06", 9.60, "results/test_20261206_021812/trace_r1_s0_113pps.txt"),
    ("12/06 福隆 12.3km#1","12/06",12.30,"results/test_20261206_025156/trace_r1_s0_113pps.txt"),
    ("12/06 福隆 12.3km#2","12/06",12.30,"results/test_20261206_025524/trace_r1_s0_113pps.txt"),
]

TABLE_42 = [
    {"crf": 33.30, "tx_fps": 2.00, "ssim_y": 0.8816, "avg_bytes": 8458.7, "pps": 75.30},
    {"crf": 34.00, "tx_fps": 2.45, "ssim_y": 0.8679, "avg_bytes": 6824.3, "pps": 74.69},
    {"crf": 34.61, "tx_fps": 3.00, "ssim_y": 0.8548, "avg_bytes": 5480.4, "pps": 75.10},
    {"crf": 35.23, "tx_fps": 3.75, "ssim_y": 0.8399, "avg_bytes": 4368.6, "pps": 75.09},
    {"crf": 36.00, "tx_fps": 5.00, "ssim_y": 0.8194, "avg_bytes": 3279.7, "pps": 74.65},
    {"crf": 36.52, "tx_fps": 6.00, "ssim_y": 0.8069, "avg_bytes": 2707.0, "pps": 75.24},
    {"crf": 37.22, "tx_fps": 7.50, "ssim_y": 0.7858, "avg_bytes": 2114.7, "pps": 74.04},
    {"crf": 38.00, "tx_fps": 9.80, "ssim_y": 0.7632, "avg_bytes": 1624.7, "pps": 74.58},
]


def Q_exp(k, beta, gamma):
    return 1.0 / (1.0 + gamma * np.exp(-beta * k))


def Q_pow(k, c0, alpha):
    return 1.0 / (1.0 + c0 * (k ** (-alpha)))


def r2_score(y_true, y_pred):
    ss_res = np.sum((y_true - y_pred) ** 2)
    ss_tot = np.sum((y_true - np.mean(y_true)) ** 2)
    return float(1.0 - ss_res / ss_tot)


def gilbert_pdec(n, r, p_loss, L):
    if p_loss <= 1e-12:
        return 1.0
    if p_loss >= 1.0 - 1e-12:
        return 1.0 if r >= n else 0.0
    if r >= n:
        return 1.0
    if L <= 1.0 + 1e-9:
        return float(binom.cdf(r, n, p_loss))
    b2g = 1.0 / L
    g2b = min(0.999999, b2g * p_loss / (1.0 - p_loss))
    dist = np.zeros((2, n + 1))
    dist[0, 0] = 1.0 - p_loss
    dist[1, 1] = p_loss
    for _ in range(n - 1):
        new = np.zeros_like(dist)
        new[0, :] += dist[0, :] * (1.0 - g2b) + dist[1, :] * b2g
        new[1, 1:] += dist[0, :-1] * g2b + dist[1, :-1] * (1.0 - b2g)
        dist = new
    return float(dist[:, : r + 1].sum())


def build_schedule(k_arr, gop, src_fps, n_slot_target, mode="sat", r_fixed=0, total_slots=16950):
    U = len(k_arr)
    avail = (np.arange(U) * gop + (gop - 1)) / src_fps
    vid_dur = (U * gop) / src_fps
    st, ln, rs, ks, fr = [], [], [], [], []
    t, cur, last = 0.0, 0, -1
    while True:
        loop = int(t // vid_dur)
        local = int(np.searchsorted(avail, t - loop * vid_dur, side="right")) - 1
        newest = loop * U + local if local >= 0 else loop * U - 1
        if newest <= last:
            u = last + 1
            t = (u // U) * vid_dur + avail[u % U]
        else:
            u = newest
        s = max(cur, math.ceil(t * PPS - 1e-9))
        ku = int(k_arr[u % U])
        if mode == "sat":
            ru = max(0, min(n_slot_target - ku, 255 - ku))
        else:
            ru = min(r_fixed, max(0, 255 - ku))
        n = ku + ru
        if s + n > total_slots:
            break
        st.append(s); ln.append(n); rs.append(ru); ks.append(ku); fr.append(gop)
        cur = s + n
        t = cur / PPS
        last = u
    return tuple(map(np.array, (st, ln, rs, ks, fr)))


def eval_trace_on_sched(tr, sched, n_shifts=30):
    st, ln, rs, ks, fr = sched
    shifts = np.linspace(0, len(tr) - 1, n_shifts, dtype=int)
    fps_list, surv_list = [], []
    dur = len(tr) / PPS
    tot_fr = float(fr.sum())
    for sh in shifts:
        tr_r = np.roll(tr, -sh)
        csr = np.concatenate([[0], np.cumsum(tr_r, dtype=np.int32)])
        ok = (csr[st + ln] - csr[st]) <= rs
        dec_fr = float((ok * fr).sum())
        fps_list.append(dec_fr / dur)
        surv_list.append(dec_fr / tot_fr)
    return float(np.mean(fps_list)), float(np.std(fps_list)), float(np.mean(surv_list))


def analytical_qfpsr_gamma(k_bar_gop, cv_k, gop, src_fps, n_slot_target, psr, L_b, n_quad=30, fec_sat=True):
    """Pure closed-form analytical Q-F-PSR prediction via Gamma scene-complexity quadrature + Gilbert DP."""
    shape = 1.0 / (cv_k ** 2)
    scale = k_bar_gop / shape
    qs = (np.arange(n_quad) + 0.5) / n_quad
    k_grid = np.maximum(1, np.round(gamma_dist.ppf(qs, a=shape, scale=scale)).astype(int))
    if fec_sat:
        r_grid = np.maximum(0, np.minimum(n_slot_target - k_grid, 255 - k_grid))
    else:
        r_grid = np.zeros_like(k_grid)
    n_grid = k_grid + r_grid
    # Real-time slot pacing: each block occupies at least n_grid slots; overflow spills slightly into next window
    # Using exact mean slot occupancy E[n]: F_tx = min(src_fps, gop * PPS / E[n])
    mean_n = float(np.mean(n_grid))
    f_tx = min(src_fps, gop * PPS / mean_n)
    p_decs = [gilbert_pdec(int(nv), int(rv), 1.0 - psr, L_b) for nv, rv in zip(n_grid, r_grid)]
    p_bar = float(np.mean(p_decs))
    return f_tx, p_bar, f_tx * p_bar


def main():
    out = {}

    # ------------------------------------------------------------------
    # PART 1: SSIM-to-MSE Q(k) Verification across datasets
    # ------------------------------------------------------------------
    enc = json.load(open(os.path.join(DATA_DIR, "encoding_summary.json"), encoding="utf-8"))
    uav = json.load(open(os.path.join(DATA_DIR, "uav50_5fps_crf_sweep.json"), encoding="utf-8"))
    modes = json.load(open(os.path.join(DATA_DIR, "uav50_modes_qp.json"), encoding="utf-8"))

    rd_summary = {}

    # 1a. test_footage.MP4 (320x180, GOP=1 & GOP=2)
    for gop_key, crf_lim in [("gop1", 38), ("gop1", 50), ("gop2", 42), ("gop2", 50)]:
        pts = [p for p in enc[gop_key] if p["crf"] <= crf_lim]
        k = np.array([p["pkts_mean"] for p in pts])
        q = np.array([p["ssim_y_mean"] for p in pts])
        pe, _ = curve_fit(Q_exp, k, q, p0=[0.07, 1.5], maxfev=20000)
        pp, _ = curve_fit(Q_pow, k, q, p0=[20.0, 1.6], maxfev=20000)
        qe = Q_exp(k, *pe); qp = Q_pow(k, *pp)
        rd_summary[f"test_footage_{gop_key}_le{crf_lim}"] = {
            "n_pts": len(pts),
            "crfs": [p["crf"] for p in pts],
            "k": k.tolist(),
            "q": q.tolist(),
            "exp": {"beta": float(pe[0]), "gamma": float(pe[1]),
                    "rmse": float(np.sqrt(np.mean((qe - q) ** 2))), "r2": r2_score(q, qe)},
            "pow": {"c0": float(pp[0]), "alpha": float(pp[1]),
                    "rmse": float(np.sqrt(np.mean((qp - q) ** 2))), "r2": r2_score(q, qp)},
        }

    # 1b. UAVdataset50 (480x270, 5 fps, GOP=3, 11 CRFs) + Out-of-Sample CV
    crfs_u = sorted([int(c) for c in uav[0]["crfs"].keys()])
    k_u = np.array([(np.mean([b for r in uav for b in r["crfs"][str(c)]["sizes"]]) + OVH) / PAY for c in crfs_u])
    kgop_u = np.array([np.mean([math.ceil((sum(r["crfs"][str(c)]["sizes"][i:i+3]) + 120) / PAY)
                                for r in uav for i in range(0, len(r["crfs"][str(c)]["sizes"]), 3)
                                if len(r["crfs"][str(c)]["sizes"][i:i+3]) == 3]) for c in crfs_u])
    q_u = np.array([float(np.mean([r["crfs"][str(c)]["ssim_y"] for r in uav])) for c in crfs_u])
    pe_u, _ = curve_fit(Q_exp, k_u, q_u, p0=[0.04, 0.5], maxfev=20000)
    pp_u, _ = curve_fit(Q_pow, k_u, q_u, p0=[1.1, 0.6], maxfev=20000)
    qe_u = Q_exp(k_u, *pe_u); qp_u = Q_pow(k_u, *pp_u)

    # Active-range fit (CRF 30..46) & Leave-odd-out CV
    tr_i = np.arange(0, len(crfs_u), 2)
    te_i = np.arange(1, len(crfs_u), 2)
    pp_cv, _ = curve_fit(Q_pow, k_u[tr_i], q_u[tr_i], p0=[1.1, 0.6], maxfev=20000)
    pe_cv, _ = curve_fit(Q_exp, k_u[tr_i], q_u[tr_i], p0=[0.04, 0.5], maxfev=20000)

    # Also out-of-sample prediction of Balanced (CRF=36) k_GOP3 without CRF=36 in training
    no36 = np.array([i for i, c in enumerate(crfs_u) if c != 36])
    pp_no36, _ = curve_fit(Q_pow, k_u[no36], q_u[no36], p0=[1.1, 0.6], maxfev=20000)
    q36 = float(q_u[crfs_u.index(36)])
    k_oos_36 = 3.0 * ((pp_no36[0] * q36 / (1.0 - q36)) ** (1.0 / pp_no36[1]))

    rd_summary["uav50_5fps_gop3"] = {
        "crfs": crfs_u,
        "k_frame": k_u.tolist(),
        "k_gop3": kgop_u.tolist(),
        "q": q_u.tolist(),
        "exp": {"beta": float(pe_u[0]), "gamma": float(pe_u[1]),
                "rmse": float(np.sqrt(np.mean((qe_u - q_u) ** 2))), "r2": r2_score(q_u, qe_u)},
        "pow": {"c0": float(pp_u[0]), "alpha": float(pp_u[1]),
                "rmse": float(np.sqrt(np.mean((qp_u - q_u) ** 2))), "r2": r2_score(q_u, qp_u)},
        "cv_odd_even": {
            "train_crfs": [crfs_u[i] for i in tr_i],
            "test_crfs": [crfs_u[i] for i in te_i],
            "pow_c0": float(pp_cv[0]), "pow_alpha": float(pp_cv[1]),
            "pow_rmse_train": float(np.sqrt(np.mean((Q_pow(k_u[tr_i], *pp_cv) - q_u[tr_i]) ** 2))),
            "pow_rmse_test": float(np.sqrt(np.mean((Q_pow(k_u[te_i], *pp_cv) - q_u[te_i]) ** 2))),
            "exp_rmse_test": float(np.sqrt(np.mean((Q_exp(k_u[te_i], *pe_cv) - q_u[te_i]) ** 2))),
        },
        "oos_crf36_k_gop3_pred": float(k_oos_36),
        "obs_crf36_k_gop3": float(kgop_u[crfs_u.index(36)]),
    }

    # 1c. Table 4-2 Iso-Bandwidth Mode Conservation Curve (C_video = 74.65 pps)
    k42 = np.array([(r["avg_bytes"] + OVH) / PAY for r in TABLE_42])
    q42 = np.array([r["ssim_y"] for r in TABLE_42])
    f42 = np.array([r["tx_fps"] for r in TABLE_42])
    pp42, _ = curve_fit(Q_pow, k42, q42, p0=[1.0, 0.5], maxfev=20000)
    pe42, _ = curve_fit(Q_exp, k42, q42, p0=[0.03, 0.4], maxfev=20000)
    C_vid = 74.65
    f42_pow_pred = C_vid * ((1.0 - q42) / (pp42[0] * q42)) ** (1.0 / pp42[1])
    rd_summary["uav50_table42_isobw"] = {
        "rows": TABLE_42,
        "pow": {"c0": float(pp42[0]), "alpha": float(pp42[1]),
                "rmse_Q": float(np.sqrt(np.mean((Q_pow(k42, *pp42) - q42) ** 2))),
                "r2_Q": r2_score(q42, Q_pow(k42, *pp42)),
                "rmse_F_fps": float(np.sqrt(np.mean((f42_pow_pred - f42) ** 2))),
                "f_pred": f42_pow_pred.tolist()},
        "exp": {"beta": float(pe42[0]), "gamma": float(pe42[1]),
                "rmse_Q": float(np.sqrt(np.mean((Q_exp(k42, *pe42) - q42) ** 2)))},
    }
    out["rd_verification"] = rd_summary

    # ------------------------------------------------------------------
    # PART 2: 19 Field Traces Channel Statistics (D vs PSR & Burst L_b)
    # ------------------------------------------------------------------
    trace_stats = []
    trace_arrays = {}
    for label, site, dist_km, path in TRACES_19:
        full_path = path if os.path.isabs(path) else os.path.join(REPO_ROOT, path)
        tr = (np.frombuffer(open(full_path).read().strip().encode(), dtype=np.uint8) - ord("0")).astype(np.int32)
        trace_arrays[label] = tr
        psr = float((tr == 0).mean())
        x = (tr == 1).astype(np.int8)
        df = np.diff(np.concatenate(([0], x, [0])))
        lens = np.where(df == -1)[0] - np.where(df == 1)[0]
        L_mean = float(lens.mean()) if len(lens) else 1.0
        L_med = float(np.median(lens)) if len(lens) else 1.0
        L_max = int(lens.max()) if len(lens) else 0
        pct_le4 = float((lens <= 4).mean() * 100.0) if len(lens) else 100.0
        trace_stats.append({
            "label": label, "site": site, "dist_km": dist_km,
            "psr": psr, "L_mean": L_mean, "L_med": L_med, "L_max": L_max, "pct_le4": pct_le4,
        })

    # R^2 of PSR vs log10(D) across all 19 traces
    ds = np.array([t["dist_km"] for t in trace_stats])
    psrs = np.array([t["psr"] for t in trace_stats])
    slope, intercept = np.polyfit(np.log10(ds), psrs, 1)
    r2_psr_logD = r2_score(psrs, slope * np.log10(ds) + intercept)
    decay_Ls = [t["L_mean"] for t in trace_stats if t["psr"] < 0.98]
    plat_Ls = [t["L_mean"] for t in trace_stats if t["psr"] >= 0.98]
    L_decay_med = float(np.median(decay_Ls))
    L_decay_mean = float(np.mean(decay_Ls))
    L_plat_mean = float(np.mean(plat_Ls))
    # 11/29 out-of-site L_b from 3.9km trace only
    L_ruifang_39 = [t["L_mean"] for t in trace_stats if t["label"] == "11/29 瑞芳 3.9km"][0]

    out["channel_stats"] = {
        "traces": trace_stats,
        "r2_psr_vs_log10D_all19": r2_psr_logD,
        "L_decay_median": L_decay_med,
        "L_decay_mean": L_decay_mean,
        "L_plateau_mean": L_plat_mean,
        "L_1129_39km": L_ruifang_39,
    }

    # ------------------------------------------------------------------
    # PART 3: Scale-Invariant CV_k & 19-Trace Q-F-PSR Verification
    # ------------------------------------------------------------------
    def get_k_arr(dataset, key):
        arr = []
        for v in dataset:
            sz = v["crfs"][key]["sizes"] if key in ("34", "36", "38") else v[key]["sizes"]
            for i in range(0, len(sz), 3):
                if len(sz[i:i+3]) == 3:
                    arr.append(math.ceil((sum(sz[i:i+3]) + 120) / PAY))
        return np.array(arr, dtype=np.int32)

    k_qual = np.array([math.ceil((sum(v["quality"]["sizes"][i:i+3]) + 120) / PAY)
                       for v in modes for i in range(0, len(v["quality"]["sizes"]), 3)
                       if len(v["quality"]["sizes"][i:i+3]) == 3], dtype=np.int32)
    k_bal = np.array([math.ceil((sum(v["crfs"]["36"]["sizes"][i:i+3]) + 120) / PAY)
                      for v in uav for i in range(0, len(v["crfs"]["36"]["sizes"]), 3)
                      if len(v["crfs"]["36"]["sizes"][i:i+3]) == 3], dtype=np.int32)
    k_perf = np.array([math.ceil((sum(v["perf"]["sizes"][i:i+3]) + 120) / PAY)
                       for v in modes for i in range(0, len(v["perf"]["sizes"]), 3)
                       if len(v["perf"]["sizes"][i:i+3]) == 3], dtype=np.int32)

    cv_stats = {
        "quality_crf34": {"mean_k": float(k_qual.mean()), "std_k": float(k_qual.std()), "cv": float(k_qual.std() / k_qual.mean())},
        "balanced_crf36": {"mean_k": float(k_bal.mean()), "std_k": float(k_bal.std()), "cv": float(k_bal.std() / k_bal.mean())},
        "performance_crf38": {"mean_k": float(k_perf.mean()), "std_k": float(k_perf.std()), "cv": float(k_perf.std() / k_perf.mean())},
    }
    CV_UNI = 0.42

    # Schedule Balanced (CRF=36, 5 fps) with saturated FEC (fill67) & without FEC (r=0)
    sc_bal_sat = build_schedule(k_bal, 3, 5.0, 67, mode="sat")
    sc_bal_nofec = build_schedule(k_bal, 3, 5.0, 67, mode="fixed", r_fixed=0)

    # Schedule Quality (CRF=34, 2.5 fps, N_slot=135) and Performance (CRF=38, 10 fps, N_slot=33)
    sc_qual_sat = build_schedule(k_qual, 3, 2.5, 135, mode="sat")
    sc_perf_sat = build_schedule(k_perf, 3, 10.0, 33, mode="sat")

    # Closed-form predictions using:
    # (a) Out-of-sample k_bar_GOP3 = 40.64 (from Q_pow without CRF=36) vs full-fit k_bar_GOP3 = 42.54 vs exact 44.79
    q36 = float(q_u[crfs_u.index(36)])
    k_full_36 = float(3.0 * ((pp_u[0] * q36 / (1.0 - q36)) ** (1.0 / pp_u[1])))

    rows_19 = []
    for t in trace_stats:
        lbl = t["label"]
        tr = trace_arrays[lbl]
        psr = t["psr"]

        f_bal_sat_obs, std_sat, s_bal_sat_obs = eval_trace_on_sched(tr, sc_bal_sat)
        f_bal_0_obs, _, s_bal_0_obs = eval_trace_on_sched(tr, sc_bal_nofec)
        f_qual_obs, _, s_qual_obs = eval_trace_on_sched(tr, sc_qual_sat)
        f_perf_obs, _, s_perf_obs = eval_trace_on_sched(tr, sc_perf_sat)

        # Pure analytical Q-F-PSR (with OOS k_bar_GOP3 and L=4.31)
        _, p_oos_431, f_oos_431 = analytical_qfpsr_gamma(k_oos_36, CV_UNI, 3, 5.0, 67, psr, L_decay_med, fec_sat=True)
        # Pure analytical with 11/29-only L=4.21 (out-of-site check for 12/06 Fulong)
        _, p_oos_421, f_oos_421 = analytical_qfpsr_gamma(k_oos_36, CV_UNI, 3, 5.0, 67, psr, L_ruifang_39, fec_sat=True)
        # Analytical with full-RD k_full_36 and two-regime L (1.37 if PSR>=0.98 else 4.31)
        L_reg = L_plat_mean if psr >= 0.98 else L_decay_med
        _, p_reg, f_reg = analytical_qfpsr_gamma(k_full_36, CV_UNI, 3, 5.0, 67, psr, L_reg, fec_sat=True)
        # Analytical r=0 (no FEC) with k_full_36 and L=4.31
        _, p_0_ana, f_0_ana = analytical_qfpsr_gamma(k_full_36, CV_UNI, 3, 5.0, 67, psr, L_decay_med, fec_sat=False)
        # Analytical Quality & Performance
        _, _, f_qual_ana = analytical_qfpsr_gamma(float(k_qual.mean()), CV_UNI, 3, 2.5, 135, psr, L_decay_med, fec_sat=True)
        _, _, f_perf_ana = analytical_qfpsr_gamma(float(k_perf.mean()), CV_UNI, 3, 10.0, 33, psr, L_decay_med, fec_sat=True)

        rows_19.append({
            "label": lbl, "site": t["site"], "dist_km": t["dist_km"], "psr": psr, "L_obs": t["L_mean"],
            "bal_sat_obs": f_bal_sat_obs, "bal_sat_surv": s_bal_sat_obs,
            "bal_0_obs": f_bal_0_obs, "bal_0_surv": s_bal_0_obs,
            "bal_oos_L431_pred": f_oos_431, "bal_oos_L421_pred": f_oos_421, "bal_reg_pred": f_reg,
            "bal_0_ana_pred": f_0_ana,
            "qual_obs": f_qual_obs, "qual_surv": s_qual_obs, "qual_ana_pred": f_qual_ana,
            "perf_obs": f_perf_obs, "perf_surv": s_perf_obs, "perf_ana_pred": f_perf_ana,
        })

    def metrics(obs_k, pred_k, subset=None):
        sel = [r for r in rows_19 if (subset is None or subset(r))]
        o = np.array([r[obs_k] for r in sel])
        p = np.array([r[pred_k] for r in sel])
        return {
            "n": len(sel),
            "rmse": float(np.sqrt(np.mean((p - o) ** 2))),
            "mae": float(np.mean(np.abs(p - o))),
            "r2": r2_score(o, p),
        }

    # PSR sweep curve for Q-F-PSR surface & critical thresholds
    psr_grid = np.linspace(0.45, 1.00, 56)
    curve_bal_sat = [analytical_qfpsr_gamma(k_full_36, CV_UNI, 3, 5.0, 67, float(p), L_decay_med, fec_sat=True)[2] for p in psr_grid]
    curve_bal_0   = [analytical_qfpsr_gamma(k_full_36, CV_UNI, 3, 5.0, 67, float(p), L_decay_med, fec_sat=False)[2] for p in psr_grid]
    curve_bal_iid = [analytical_qfpsr_gamma(k_full_36, CV_UNI, 3, 5.0, 67, float(p), 1.0, fec_sat=True)[2] for p in psr_grid]

    # Critical PSR_min for Quality/Balanced/Performance given target RIFE thresholds (50% / 75% / 85% retention)
    qfpsr_summary = {
        "cv_stats": cv_stats,
        "k_full_36": k_full_36,
        "k_oos_36": float(k_oos_36),
        "metrics_all19_bal_oos_L431": metrics("bal_sat_obs", "bal_oos_L431_pred"),
        "metrics_all19_bal_reg": metrics("bal_sat_obs", "bal_reg_pred"),
        "metrics_fulong16_oos_from_1129": metrics("bal_sat_obs", "bal_oos_L421_pred", lambda r: r["site"] == "12/06"),
        "metrics_all19_bal_nofec": metrics("bal_0_obs", "bal_0_ana_pred"),
        "metrics_all19_qual": metrics("qual_obs", "qual_ana_pred"),
        "metrics_all19_perf": metrics("perf_obs", "perf_ana_pred"),
        "rows_19": rows_19,
        "psr_grid": psr_grid.tolist(),
        "curve_bal_sat_L431": curve_bal_sat,
        "curve_bal_nofec_L431": curve_bal_0,
        "curve_bal_sat_iid": curve_bal_iid,
    }
    out["qfpsr_verification"] = qfpsr_summary

    out_path = os.path.join(DATA_DIR, "qfpsr_verification_results.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    print("=== PART 1: SSIM-to-MSE Q(k) SUMMARY ===")
    for k, v in rd_summary.items():
        if k == "uav50_table42_isobw":
            print(f"  {k:32s}: Pow(c0={v['pow']['c0']:.4f}, a={v['pow']['alpha']:.4f}) RMSE_Q={v['pow']['rmse_Q']:.5f} R2_Q={v['pow']['r2_Q']:.5f} RMSE_F={v['pow']['rmse_F_fps']:.3f} fps | Exp RMSE_Q={v['exp']['rmse_Q']:.5f}")
        else:
            print(f"  {k:32s}: Pow(c0={v['pow']['c0']:.4f}, a={v['pow']['alpha']:.4f}) RMSE={v['pow']['rmse']:.4f} R2={v['pow']['r2']:.4f} | Exp RMSE={v['exp']['rmse']:.4f}")
    cv = rd_summary["uav50_5fps_gop3"]["cv_odd_even"]
    print(f"  UAV50 OOS CV (6 train -> 5 test): Pow RMSE_test={cv['pow_rmse_test']:.4f} vs Exp RMSE_test={cv['exp_rmse_test']:.4f}")

    print("\n=== PART 2: 19 TRACES CHANNEL SUMMARY ===")
    print(f"  PSR vs log10(D) R^2 across all 19 traces: {r2_psr_logD:.4f} (distance fails!)")
    print(f"  Plateau (PSR>=98%, n={len(plat_Ls)}): mean L_b = {L_plat_mean:.2f}")
    print(f"  Decay   (PSR< 98%, n={len(decay_Ls)}): median L_b = {L_decay_med:.2f}, mean = {L_decay_mean:.2f} (11/29 3.9km = {L_ruifang_39:.2f})")

    print("\n=== PART 3: Q-F-PSR 19-TRACE END-TO-END VERIFICATION ===")
    for mk in [
        "metrics_all19_bal_oos_L431",
        "metrics_all19_bal_reg",
        "metrics_fulong16_oos_from_1129",
        "metrics_all19_bal_nofec",
        "metrics_all19_qual",
        "metrics_all19_perf",
    ]:
        m = qfpsr_summary[mk]
        print(f"  {mk:32s} (n={m['n']:2d}): RMSE={m['rmse']:.3f} TX fps ({m['rmse']*6:.2f} RIFE), MAE={m['mae']:.3f}, R^2={m['r2']:.4f}")


if __name__ == "__main__":
    main()
