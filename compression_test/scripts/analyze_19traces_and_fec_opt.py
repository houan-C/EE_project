"""Analyze 19 real field traces (11/29 + 12/06), constant-L (PSR, r) FEC landscape, and r_opt vs r_sat on UAVdataset50."""

import glob
import json
import math
import os
import time
import numpy as np

from compression_test.scripts.bench_uav50 import (
    CHAN_PKTS_PER_SEC, FRAME_AES_HDR_BYTES, PAYLOAD_BYTES_PER_PKT,
)
from compression_test.scripts.run_matched_uav50_and_fec import (
    RIFE_MULT, RS_MAX_N, TARGET_TX_FPS, gen_gilbert_trace,
)

FIELD_TRACES = [
    ("11/29 瑞芳海岸", "0.86 km", "results/test_20261129_083055"),
    ("11/29 瑞芳海岸", "1.5 km",  "results/test_20261129_085313"),
    ("11/29 瑞芳海岸", "3.9 km",  "results/test_20261129_090802"),
    ("12/06 新測試場", "2.6 km (#1)", "results/test_20261206_001531"),
    ("12/06 新測試場", "2.6 km (#2)", "results/test_20261206_002356"),
    ("12/06 新測試場", "3.1 km (#1)", "results/test_20261206_003706"),
    ("12/06 新測試場", "3.1 km (#2)", "results/test_20261206_004123"),
    ("12/06 新測試場", "3.7 km (#1)", "results/test_20261206_005055"),
    ("12/06 新測試場", "3.7 km (#2)", "results/test_20261206_005536"),
    ("12/06 新測試場", "4.9 km (#1)", "results/test_20261206_010654"),
    ("12/06 新測試場", "4.9 km (#2)", "results/test_20261206_011040"),
    ("12/06 新測試場", "8.5 km (#1)", "results/test_20261206_013615"),
    ("12/06 新測試場", "8.5 km (#2)", "results/test_20261206_013914"),
    ("12/06 新測試場", "8.5 km (#3)", "results/test_20261206_014218"),
    ("12/06 新測試場", "8.5 km (#4)", "results/test_20261206_014530"),
    ("12/06 新測試場", "9.6 km (#1)", "results/test_20261206_021432"),
    ("12/06 新測試場", "9.6 km (#2)", "results/test_20261206_021812"),
    ("12/06 新測試場", "12.3 km (#1)", "results/test_20261206_025156"),
    ("12/06 新測試場", "12.3 km (#2)", "results/test_20261206_025524"),
]


def load_field_trace(td: str) -> tuple[dict, np.ndarray]:
    sj = json.load(open(os.path.join(td, "summary.json"), encoding="utf-8"))
    seg = [s for s in sj["segments"] if s.get("planned", 0) > 0][-1]
    tp = sorted(glob.glob(os.path.join(td, "trace_r*_s0_113pps.txt")))[-1]
    s = open(tp, encoding="utf-8").read().strip()
    arr = np.array([int(ch) for ch in s if ch in ("0", "1")], dtype=np.uint8)
    d = np.diff(np.concatenate(([0], arr.astype(np.int32), [0])))
    blens = np.where(d == -1)[0] - np.where(d == 1)[0]
    info = {
        "name": os.path.basename(td),
        "psr": float(seg["psr_percent"]),
        "rssi_mean": float(seg["rssi_mean"]),
        "mean_L": float(seg["mean_burst_L"]),
        "med_L": float(np.median(blens)) if len(blens) else 0.0,
        "p90_L": float(np.percentile(blens, 90)) if len(blens) else 0.0,
        "max_L": int(seg["burst_max"]),
        "len1_pct": float(100.0 * np.mean(blens == 1)) if len(blens) else 100.0,
        "le4_pct": float(100.0 * np.mean(blens <= 4)) if len(blens) else 100.0,
        "psr_std": float(seg["psr_per_sec_std"]),
        "bursts": int(len(blens)),
    }
    return info, arr


def build_fixed_r_schedule(sz_lists: list[list[int]], gop: int, tx_fps: float, r_per_gop: int | None, saturate: bool = False):
    """Build deterministic GOP schedule (either fixed r_per_gop or TX-saturating n_target = floor(113 * G / tx_fps))."""
    unit_k, unit_n, unit_r = [], [], []
    target_n = int(math.floor(CHAN_PKTS_PER_SEC * gop / tx_fps))
    for sz in sz_lists:
        for i in range(0, len(sz) - gop + 1, gop):
            kb = math.ceil((sum(sz[i : i + gop]) + gop * FRAME_AES_HDR_BYTES) / PAYLOAD_BYTES_PER_PKT)
            if saturate:
                nb = max(kb, target_n)
                rb = max(0, nb - kb)
            else:
                rb = int(r_per_gop or 0)
                # Cap total block size at RS GF(2^8) 255
                rb = min(rb, max(0, RS_MAX_N - kb))
                nb = kb + rb
            unit_k.append(kb)
            unit_n.append(nb)
            unit_r.append(rb)

    unit_k = np.array(unit_k, dtype=np.int32)
    unit_n = np.array(unit_n, dtype=np.int32)
    unit_r = np.array(unit_r, dtype=np.int32)
    U = len(unit_k)

    trace_len = 16950
    gop_dt = gop / tx_fps
    starts, u_idxs = [], []
    t_now, slot_cur, last_u = 0.0, 0, -1
    while slot_cur < trace_len:
        newest = int(math.floor(t_now / gop_dt + 1e-9)) - 1
        if newest <= last_u:
            u = last_u + 1
            t_avail = (u + 1) * gop_dt
        else:
            u = newest
            t_avail = t_now
        s_slot = max(slot_cur, int(math.ceil(t_avail * CHAN_PKTS_PER_SEC - 1e-9)))
        if s_slot >= trace_len:
            break
        uid = u % U
        npkts = int(unit_n[uid])
        if s_slot + npkts > trace_len:
            break
        starts.append(s_slot)
        u_idxs.append(uid)
        slot_cur = s_slot + npkts
        t_now = slot_cur / CHAN_PKTS_PER_SEC
        last_u = u

    return {
        "gop": gop,
        "tx_fps": tx_fps,
        "unit_k": unit_k,
        "unit_n": unit_n,
        "unit_r": unit_r,
        "starts": np.array(starts, dtype=np.int32),
        "u_idxs": np.array(u_idxs, dtype=np.int32),
        "n_sent_blocks": len(starts),
        "avg_k": float(np.mean(unit_k)),
        "avg_r": float(np.mean(unit_r)),
    }


def eval_schedule_on_traces(sched: dict, traces: list[np.ndarray], n_shifts: int = 30) -> tuple[float, float, float]:
    """Return (mean_survival, mean_eff_tx_fps, mean_max_freeze_s) averaged over traces & circular shifts."""
    gop = sched["gop"]
    starts = sched["starts"]
    u_idxs = sched["u_idxs"]
    if len(starts) == 0:
        return 0.0, 0.0, 150.0
    ns_arr = sched["unit_n"][u_idxs]
    rs_arr = sched["unit_r"][u_idxs]
    tx_frames = len(starts) * gop

    survs, fpss, frzs = [], [], []
    for tr in traces:
        trace_len = len(tr)
        dur_s = trace_len / CHAN_PKTS_PER_SEC
        tr2 = np.concatenate([tr, tr]).astype(np.int32)
        pref = np.concatenate(([0], np.cumsum(tr2)))
        shift_step = max(1, trace_len // n_shifts)
        for s_idx in range(n_shifts):
            off = (s_idx * shift_step) % trace_len
            losses = pref[off + starts + ns_arr] - pref[off + starts]
            ok_mask = losses <= rs_arr
            ok_frames = int(np.sum(ok_mask)) * gop
            ok_ends = (starts[ok_mask] + ns_arr[ok_mask]) / CHAN_PKTS_PER_SEC
            ts = np.concatenate(([0.0], ok_ends, [dur_s]))
            frzs.append(float(np.max(np.diff(ts))))
            survs.append(ok_frames / tx_frames)
            fpss.append(ok_frames / dur_s)
    return float(np.mean(survs)), float(np.mean(fpss)), float(np.mean(frzs))


def main():
    t0 = time.perf_counter()
    cache = json.load(open("compression_test/results/uav50_matched_raw_cache.json"))
    g2_30_qual = [d["sizes"] for d in cache["matched_30"]["2"]]
    g5_5_qual = [d["sizes"] for d in cache["matched_5"]["5"]]
    g2_5_qual = [d["sizes"] for d in cache["matched_5"]["2"]]

    g2_30_smooth = []
    if os.path.exists("compression_test/results/uav50_gop2_crf36_smooth.json"):
        sm_d = json.load(open("compression_test/results/uav50_gop2_crf36_smooth.json"))
        g2_30_smooth = [d["sizes"] for d in sm_d["videos"]]

    # 1. Analyze all 19 traces
    print("=== 1) ALL 19 REAL FIELD TRACES (11/29 + 12/06) ===", flush=True)
    trace_objs = []
    for loc, dist, td in FIELD_TRACES:
        info, arr = load_field_trace(td)
        info["location"] = loc
        info["distance"] = dist
        trace_objs.append((info, arr))
        print(
            f"  {info['name']} | {loc:10s} | {dist:11s} | PSR={info['psr']:6.2f}% | RSSI={info['rssi_mean']:5.1f} dBm | "
            f"mean_L={info['mean_L']:5.2f} | med_L={info['med_L']:3.1f} | L<=4={info['le4_pct']:5.1f}% | std={info['psr_std']:5.1f}%",
            flush=True,
        )

    Ls_all = [x[0]["mean_L"] for x in trace_objs]
    Ls_deg = [x[0]["mean_L"] for x in trace_objs if x[0]["psr"] < 98.0]
    Ls_hi = [x[0]["mean_L"] for x in trace_objs if x[0]["psr"] >= 98.0]
    L_REP = round(float(np.median(Ls_deg)), 2)  # representative degraded burst length (~4.31)
    print(f"\n  Summary: All 19 mean_L={np.mean(Ls_all):.2f} (med={np.median(Ls_all):.2f}) | "
          f"PSR<98% (n={len(Ls_deg)}): mean={np.mean(Ls_deg):.2f}, median={L_REP:.2f} | "
          f"PSR>=98% (n={len(Ls_hi)}): mean={np.mean(Ls_hi):.2f}, median={np.median(Ls_hi):.2f}", flush=True)

    # 2. Constant-L (L_REP ~ 4.31) sweep of (PSR, r) on UAVdataset50
    print(f"\n=== 2) CONSTANT-L (L={L_REP}) PSR vs FEC r SWEEP ON UAVdataset50 ===", flush=True)
    rng = np.random.default_rng(20261207)
    psr_grid = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99, 1.00]
    # 5 fps GOP=5: avg k ~ 56.3, N_budget at 113 pps = 113 -> r_sat ~ 57
    r_grid_5g5 = [0, 2, 4, 6, 8, 10, 14, 18, 24, 30, 38, 46, 54, 64, 76, 90, 110, 135, 160]
    # 30 fps GOP=2: avg k ~ 30.1 (CRF 31.3) or ~18.1 (CRF 36)
    r_grid_30g2 = [0, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 18, 22, 26, 30, 36]

    sched_5g5 = {r: build_fixed_r_schedule(g5_5_qual, 5, 5.0, r) for r in r_grid_5g5}
    sched_5g5_sat = build_fixed_r_schedule(g5_5_qual, 5, 5.0, None, saturate=True)
    sched_30g2 = {r: build_fixed_r_schedule(g2_30_qual, 2, 30.0, r) for r in r_grid_30g2}
    sched_30g2_sm = {r: build_fixed_r_schedule(g2_30_smooth, 2, 30.0, r) for r in r_grid_30g2} if g2_30_smooth else {}

    r_sat_mean = sched_5g5_sat["avg_r"]
    print(f"  5fps GOP=5 baseline: avg_k={sched_5g5_sat['avg_k']:.1f} pkts/GOP | r_sat (113pps)={r_sat_mean:.1f} pkts/GOP", flush=True)

    mc_traces_L = {}
    for p in psr_grid:
        mc_traces_L[p] = [gen_gilbert_trace(16950, p, L_REP, rng) for _ in range(10)]

    landscape_5g5 = {}
    landscape_30g2 = {}
    landscape_30g2_sm = {}
    for p in psr_grid:
        trs = mc_traces_L[p]
        row5 = {}
        best_r5, best_f5 = 0, -1.0
        for r in r_grid_5g5:
            sv, fp, fz = eval_schedule_on_traces(sched_5g5[r], trs, n_shifts=3)
            row5[str(r)] = {"survival": sv, "eff_tx_fps": fp, "eff_rife_fps": fp * RIFE_MULT, "max_freeze": fz}
            if fp > best_f5:
                best_f5, best_r5 = fp, r
        # Knee r: smallest r reaching >= 98% of max FPS (avoids flat plateau ties pushing r too high at 99-100%)
        knee_r5 = next(r for r in r_grid_5g5 if row5[str(r)]["eff_tx_fps"] >= 0.98 * best_f5)
        landscape_5g5[str(p)] = {"by_r": row5, "r_opt": best_r5, "r_knee": knee_r5, "max_tx_fps": best_f5}

        row30 = {}
        best_r30, best_f30 = 0, -1.0
        for r in r_grid_30g2:
            sv, fp, fz = eval_schedule_on_traces(sched_30g2[r], trs, n_shifts=3)
            row30[str(r)] = {"survival": sv, "eff_fps": fp, "max_freeze": fz}
            if fp > best_f30:
                best_f30, best_r30 = fp, r
        landscape_30g2[str(p)] = {"by_r": row30, "r_opt": best_r30, "max_fps": best_f30}

        if sched_30g2_sm:
            row_sm = {}
            best_rsm, best_fsm = 0, -1.0
            for r in r_grid_30g2:
                sv, fp, fz = eval_schedule_on_traces(sched_30g2_sm[r], trs, n_shifts=3)
                row_sm[str(r)] = {"survival": sv, "eff_fps": fp}
                if fp > best_fsm:
                    best_fsm, best_rsm = fp, r
            landscape_30g2_sm[str(p)] = {"by_r": row_sm, "r_opt": best_rsm, "max_fps": best_fsm}

        print(
            f"  PSR={p*100:5.1f}% (L={L_REP}) | 5fps-G5: r_knee={knee_r5:3d}, r_opt={best_r5:3d} (vs r_sat={r_sat_mean:.0f}) -> {best_f5:.2f}->{best_f5*6:.1f} RIFE | "
            f"30fps-G2 Qual: r_opt={best_r30:2d} -> {best_f30:.2f} fps",
            flush=True,
        )

    # Sensitivity to L across L in {1.0, 2.5, 4.31, 8.0} at PSR=0.80 and 0.90
    L_sens = {}
    for L_val in [1.0, 2.5, L_REP, 8.0]:
        L_sens[str(L_val)] = {}
        for p in [0.75, 0.85, 0.93]:
            trs = [gen_gilbert_trace(16950, p, L_val, rng) for _ in range(10)]
            by_r = {}
            best_r, best_f = 0, -1.0
            for r in r_grid_5g5:
                sv, fp, _ = eval_schedule_on_traces(sched_5g5[r], trs, n_shifts=3)
                by_r[str(r)] = {"survival": sv, "eff_tx_fps": fp, "eff_rife_fps": fp * RIFE_MULT}
                if fp > best_f:
                    best_f, best_r = fp, r
            L_sens[str(L_val)][str(p)] = {"by_r": by_r, "r_opt": best_r, "max_tx_fps": best_f}

    # 3. Apply optimization to all 19 real traces & compare r_opt vs r_sat
    print("\n=== 3) REAL 19 TRACES REPLAY: r=0 vs r_model(PSR,L=4.3) vs r_opt vs r_sat (5fps GOP=5) ===", flush=True)
    real_eval = []
    for info, arr in trace_objs:
        sv0, fp0, fz0 = eval_schedule_on_traces(sched_5g5[0], [arr], n_shifts=30)
        svs, fps, fzs = eval_schedule_on_traces(sched_5g5_sat, [arr], n_shifts=30)

        best_r, best_sv, best_fp, best_fz = 0, sv0, fp0, fz0
        for r in r_grid_5g5:
            sv_r, fp_r, fz_r = eval_schedule_on_traces(sched_5g5[r], [arr], n_shifts=30)
            if fp_r > best_fp:
                best_r, best_sv, best_fp, best_fz = r, sv_r, fp_r, fz_r
        # Minimal sufficient r (>= 98% of empirical best FPS)
        r_suff = next(
            r for r in r_grid_5g5
            if eval_schedule_on_traces(sched_5g5[r], [arr], n_shifts=15)[1] >= 0.98 * best_fp
        )

        # Model lookup using ONLY trace's PSR and constant L_REP=4.31 (use PSR<=0.99 bucket whenever trace has any drops)
        cand_psrs = [x for x in psr_grid if (x < 0.999 or info["psr"] >= 99.99)]
        p_near = min(cand_psrs, key=lambda x: abs(x * 100.0 - info["psr"]))
        r_mod = landscape_5g5[str(p_near)]["r_knee"]
        sv_m, fp_m, fz_m = eval_schedule_on_traces(sched_5g5[r_mod], [arr], n_shifts=30)

        # 30 fps GOP=2 Quality vs Smooth on same trace
        _, fp30_0, _ = eval_schedule_on_traces(sched_30g2[0], [arr], n_shifts=15)
        best30_r, best30_fp = 0, fp30_0
        for r in r_grid_30g2:
            _, fp_r, _ = eval_schedule_on_traces(sched_30g2[r], [arr], n_shifts=15)
            if fp_r > best30_fp:
                best30_r, best30_fp = r, fp_r
        best_sm_r, best_sm_fp = 0, 0.0
        if sched_30g2_sm:
            for r in r_grid_30g2:
                _, fp_r, _ = eval_schedule_on_traces(sched_30g2_sm[r], [arr], n_shifts=15)
                if fp_r > best_sm_fp:
                    best_sm_r, best_sm_fp = r, fp_r

        regime = "r_opt < r_sat (可提升畫質)" if r_suff < r_sat_mean else "r_opt ≥ r_sat (頻寬瓶頸)"
        rec = {
            **info,
            "fps5_g5_r0": {"surv": sv0, "tx_fps": fp0, "rife_fps": fp0 * 6, "freeze": fz0},
            "fps5_g5_rsat": {"r_sat": r_sat_mean, "surv": svs, "tx_fps": fps, "rife_fps": fps * 6, "freeze": fzs},
            "fps5_g5_ropt": {"r_opt": best_r, "r_suff": r_suff, "surv": best_sv, "tx_fps": best_fp, "rife_fps": best_fp * 6, "freeze": best_fz},
            "fps5_g5_rmodel": {"r_model": r_mod, "surv": sv_m, "tx_fps": fp_m, "rife_fps": fp_m * 6},
            "fps30_g2_qual": {"r0_fps": fp30_0, "r_opt": best30_r, "opt_fps": best30_fp},
            "fps30_g2_smooth": {"r_opt": best_sm_r, "opt_fps": best_sm_fp},
            "regime": regime,
        }
        real_eval.append(rec)
        print(
            f"  {info['name']} ({info['distance']:11s}, PSR={info['psr']:5.1f}%, L={info['mean_L']:4.2f}): "
            f"r=0->{fp0:.2f}({fp0*6:4.1f}) | r_mod({r_mod:2d})->{fp_m:.2f}({fp_m*6:4.1f}) | "
            f"r_suff={r_suff:3d}/r_opt={best_r:3d}->{best_fp:.2f}({best_fp*6:4.1f}) | r_sat({r_sat_mean:.0f})->{fps:.2f}({fps*6:4.1f}) | {regime}",
            flush=True,
        )

    out_path = "compression_test/results/uav50_19traces_and_fec_opt.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "L_stats": {
                    "L_rep_degraded_median": L_REP,
                    "L_degraded_mean": float(np.mean(Ls_deg)),
                    "L_highpsr_mean": float(np.mean(Ls_hi)),
                    "L_all_mean": float(np.mean(Ls_all)),
                },
                "r_sat_5fps_g5": r_sat_mean,
                "avg_k_5fps_g5": sched_5g5_sat["avg_k"],
                "landscape_5fps_g5": landscape_5g5,
                "landscape_30fps_g2_qual": landscape_30g2,
                "landscape_30fps_g2_smooth": landscape_30g2_sm,
                "L_sensitivity": L_sens,
                "real_19traces": real_eval,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
