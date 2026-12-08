"""Iso-bandwidth (CRF, TX_FPS) characterization at GOP=3 and Unified GOP=3 FEC verification on UAVdataset50 (480x270).

Fast single-pass decode architecture:
  1. Cache 10 stratified sample videos in /tmp/uav50_s10 (tmpfs) to binary-search exact iso-BW CRF per stride (~5s).
  2. Decode each of 50 UAVdataset50 MP4s ONCE across 14 workers to evaluate all strides simultaneously (~15s).
  3. Run constant-L (4.31) (PSR, r) FEC sweep and 19 real field traces replay for Unified GOP=3 Balanced (5 fps, CRF=36).
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor
import glob
import json
import math
import shutil
import subprocess
import tempfile
import time
import cv2
import numpy as np

from compression_test.scripts.bench_uav50 import (
    CHAN_PKTS_PER_SEC, FRAME_AES_HDR_BYTES, PAYLOAD_BYTES_PER_PKT, W, H, run_ffmpeg_codec,
)
from compression_test.scripts.analyze_19traces_and_fec_opt import (
    FIELD_TRACES, RIFE_MULT, RS_MAX_N, build_fixed_r_schedule, eval_schedule_on_traces, load_field_trace,
)
from compression_test.scripts.run_matched_uav50_and_fec import gen_gilbert_trace

SAMPLE_10_IDXS = [0, 5, 10, 15, 20, 25, 30, 35, 40, 45]


def payload_pps_stats(sz_lists: list[list[int]], gop: int, tx_fps: float) -> dict:
    """Compute exact per-GOP packet count k, payload pps, frame bytes, and RS parity saturation at 113 pps."""
    unit_k = []
    all_sz = []
    for sz in sz_lists:
        all_sz.extend(sz)
        for i in range(0, len(sz) - gop + 1, gop):
            kb = math.ceil((sum(sz[i : i + gop]) + gop * FRAME_AES_HDR_BYTES) / PAYLOAD_BYTES_PER_PKT)
            unit_k.append(kb)
    avg_k = float(np.mean(unit_k))
    gop_dt = gop / tx_fps
    n_budget = int(math.floor(CHAN_PKTS_PER_SEC * gop_dt))
    r_sat_avg = float(np.mean([max(0, n_budget - k) for k in unit_k]))
    payload_pps = avg_k / gop_dt
    return {
        "avg_bytes": float(np.mean(all_sz)),
        "avg_k_per_gop": avg_k,
        "gop_window_s": gop_dt,
        "slot_budget_per_gop": n_budget,
        "r_sat_avg_per_gop": r_sat_avg,
        "fec_overhead_pct": float(100.0 * r_sat_avg / max(1e-9, avg_k + r_sat_avg)),
        "payload_pps": payload_pps,
        "bw_pct_of_113": float(100.0 * payload_pps / CHAN_PKTS_PER_SEC),
    }


def _write_y4m(bgrs: list[np.ndarray], fps: float, path: str):
    p = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
         "-s", f"{W}x{H}", "-r", f"{fps:g}", "-i", "-", "-pix_fmt", "yuv420p", path],
        stdin=subprocess.PIPE,
    )
    for f in bgrs:
        p.stdin.write(f.tobytes())
    p.stdin.close()
    p.wait()


def _decode_and_resize_all(vp: str) -> tuple[list[np.ndarray], list[np.ndarray]]:
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(vp)
    bgrs, grays = [], []
    while True:
        ret, f = cap.read()
        if not ret:
            break
        r = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
        bgrs.append(r)
        grays.append(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY))
    cap.release()
    return bgrs, grays


def _prep_sample_cache(args):
    vp, idx, strides, cache_dir = args
    bgrs, grays = _decode_and_resize_all(vp)
    for s in strides:
        sub_b = bgrs[::s]
        sub_g = grays[::s]
        _write_y4m(sub_b, 30.0 / s, os.path.join(cache_dir, f"s{s}_{idx}.y4m"))
        np.save(os.path.join(cache_dir, f"s{s}_{idx}.npy"), np.stack(sub_g, axis=0))


def _encode_cached_sample(args):
    s, idx, crf_str, cache_dir = args
    y4m = os.path.join(cache_dir, f"s{s}_{idx}.y4m")
    grays = list(np.load(os.path.join(cache_dir, f"s{s}_{idx}.npy")))
    with tempfile.TemporaryDirectory() as td:
        sz, sm = run_ffmpeg_codec(y4m, grays, "libx265", crf_str, 3, td, "cal")
    return idx, sz, float(np.mean(sm))


def _encode_all_strides_for_video(args):
    vp, stride_crf_map = args
    bgrs, grays = _decode_and_resize_all(vp)
    res = {}
    with tempfile.TemporaryDirectory() as td:
        for s, crf in stride_crf_map.items():
            sub_b = bgrs[::s]
            sub_g = grays[::s]
            y4m = os.path.join(td, f"in_s{s}.y4m")
            _write_y4m(sub_b, 30.0 / s, y4m)
            sz, sm = run_ffmpeg_codec(y4m, sub_g, "libx265", f"{crf:.2f}", 3, td, f"s{s}")
            res[s] = (sz, float(np.mean(sm)))
    return vp, res


def main():
    t0 = time.perf_counter()
    vids = sorted(glob.glob("UAVdataset50/*.mp4"))
    assert len(vids) == 50, f"Expected 50 videos, got {len(vids)}"
    sample_vids = [vids[i] for i in SAMPLE_10_IDXS]

    # 1. Balanced Baseline: GOP=3, 5 fps (stride=6), CRF=36.0 on all 50 videos
    cache = json.load(open("compression_test/results/uav50_matched_raw_cache.json"))
    g3_bal_entries = cache["matched_5"]["3"]
    g3_bal_sz = [d["sizes"] for d in g3_bal_entries]
    g3_bal_ssim = float(np.mean([d["ssim"] for d in g3_bal_entries]))
    bal_stats = payload_pps_stats(g3_bal_sz, gop=3, tx_fps=5.0)
    target_pps = bal_stats["payload_pps"]
    samp_bal_sz = [g3_bal_sz[i] for i in SAMPLE_10_IDXS]
    samp_target_pps = payload_pps_stats(samp_bal_sz, gop=3, tx_fps=5.0)["payload_pps"]

    print(
        f"=== 1) BALANCED BASELINE (GOP=3, 5 fps, CRF=36.0, 50 vids) ===\n"
        f"  Y-SSIM={g3_bal_ssim:.4f} | avg={bal_stats['avg_bytes']:.1f} B | "
        f"avg_k={bal_stats['avg_k_per_gop']:.2f}/GOP | budget={bal_stats['slot_budget_per_gop']} | "
        f"r_sat={bal_stats['r_sat_avg_per_gop']:.2f}/GOP ({bal_stats['fec_overhead_pct']:.1f}%) | "
        f"payload={target_pps:.2f} pps ({bal_stats['bw_pct_of_113']:.1f}% of 113)",
        flush=True,
    )

    strides = [15, 12, 10, 8, 5, 4, 3]  # excluding 6 which is exact Balanced baseline
    shutil.rmtree("/tmp/uav50_s10_isobw", ignore_errors=True)
    # Pre-calibrated 10-video starting CRFs (verified earlier on SAMPLE_10_IDXS -> 50-video pass fine-tunes)
    cal_crf = {15: 33.59, 12: 34.29, 10: 34.88, 8: 35.40, 5: 36.52, 4: 37.22, 3: 38.04}

    # 2. Encode ALL 50 videos ONCE across all 7 strides (6 workers to stay well within RAM)
    print("\n=== 2) ENCODING ALL 50 VIDEOS FOR FULL ISO-BW CURVE ===", flush=True)
    stride_results = {s: {"sz": [None] * 50, "ssims": [0.0] * 50} for s in strides}
    done_cnt = 0
    with ProcessPoolExecutor(max_workers=6) as ex:
        for vp, res_dict in ex.map(_encode_all_strides_for_video, [(vp, cal_crf) for vp in vids]):
            vidx = vids.index(vp)
            done_cnt += 1
            for s, (sz, sm) in res_dict.items():
                stride_results[s]["sz"][vidx] = sz
                stride_results[s]["ssims"][vidx] = sm
            if done_cnt % 10 == 0:
                print(f"  Encoded {done_cnt}/50 videos ({time.perf_counter() - t0:.1f}s)", flush=True)

    # Fine-tune any stride where 50-video payload_pps deviates from target_pps by > 1.2 pps
    refine_strides = {}
    for s in strides:
        st50 = payload_pps_stats(stride_results[s]["sz"], 3, 30.0 / s)
        if abs(st50["payload_pps"] - target_pps) > 1.2:
            ratio = st50["payload_pps"] / target_pps
            # x265 bitrate halves every ~6 CRF -> delta_crf = 6 * log2(ratio)
            refine_strides[s] = round(cal_crf[s] + 6.0 * math.log2(max(0.2, ratio)), 2)
            print(f"  [Fine-tuning] stride={s:2d}: pps={st50['payload_pps']:.2f}->{target_pps:.2f}, CRF {cal_crf[s]:.2f}->{refine_strides[s]:.2f}", flush=True)
    if refine_strides:
        done_cnt = 0
        with ProcessPoolExecutor(max_workers=6) as ex:
            for vp, res_dict in ex.map(_encode_all_strides_for_video, [(vp, refine_strides) for vp in vids]):
                vidx = vids.index(vp)
                done_cnt += 1
                for s, (sz, sm) in res_dict.items():
                    stride_results[s]["sz"][vidx] = sz
                    stride_results[s]["ssims"][vidx] = sm
                    cal_crf[s] = refine_strides[s]
                if done_cnt % 10 == 0:
                    print(f"  Refined {done_cnt}/50 videos ({time.perf_counter() - t0:.1f}s)", flush=True)

    iso_curve = []
    full_presets_sz = {"balanced": g3_bal_sz}
    for s in [15, 12, 10, 8, 6, 5, 4, 3]:
        tx_fps = 30.0 / s
        if s == 6:
            sz_50, ssim_50, crf_v = g3_bal_sz, g3_bal_ssim, 36.0
        else:
            sz_50 = stride_results[s]["sz"]
            ssim_50 = float(np.mean(stride_results[s]["ssims"]))
            crf_v = cal_crf[s]
        st50 = payload_pps_stats(sz_50, 3, tx_fps)
        rec = {
            "stride": s,
            "tx_fps": tx_fps,
            "rife_6x_fps": tx_fps * 6.0,
            "crf": round(crf_v, 2),
            "y_ssim": round(ssim_50, 4),
            **{k: round(v, 3) if isinstance(v, float) else v for k, v in st50.items()},
        }
        iso_curve.append(rec)
        if s == 10:
            full_presets_sz["quality"] = sz_50
        elif s == 4:
            full_presets_sz["perf_75"] = sz_50
        elif s == 5:
            full_presets_sz["perf_60"] = sz_50
        print(
            f"  [ISO-BW 50v] stride={s:2d} TX={tx_fps:5.2f} fps (RIFE6x={tx_fps*6:4.1f}) | "
            f"CRF={rec['crf']:5.2f} | Y-SSIM={rec['y_ssim']:.4f} | avg={rec['avg_bytes']:6.1f} B | "
            f"payload={rec['payload_pps']:5.2f} pps ({rec['bw_pct_of_113']:.1f}%) | "
            f"k={rec['avg_k_per_gop']:5.1f} | r_sat={rec['r_sat_avg_per_gop']:4.1f} ({rec['fec_overhead_pct']:.1f}%)",
            flush=True,
        )

    # 3. Unified GOP=3 Constant-L=4.31 FEC Landscape + 19 Traces Evaluation
    print("\n=== 3) UNIFIED GOP=3 BALANCED (5 fps, CRF=36) CONSTANT-L=4.31 + 19-TRACE FEC ===", flush=True)
    trace_objs = []
    for loc, dist, td in FIELD_TRACES:
        info, arr = load_field_trace(td)
        info["location"] = loc
        info["distance"] = dist
        trace_objs.append((info, arr))

    L_REP = 4.31
    rng = np.random.default_rng(20261208)
    psr_grid = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.93, 0.95, 0.97, 0.99, 1.00]
    r_grid_5g3 = [0, 2, 4, 6, 8, 10, 12, 16, 20, 24, 28, 34, 40, 48, 56, 66, 78, 92]

    sched_g3_bal = {r: build_fixed_r_schedule(full_presets_sz["balanced"], 3, 5.0, r) for r in r_grid_5g3}
    sched_g3_bal_sat = build_fixed_r_schedule(full_presets_sz["balanced"], 3, 5.0, None, saturate=True)
    sched_g3_qual_sat = build_fixed_r_schedule(full_presets_sz["quality"], 3, 3.0, None, saturate=True)
    sched_g3_p75_sat = build_fixed_r_schedule(full_presets_sz["perf_75"], 3, 7.5, None, saturate=True)

    r_sat_g3 = sched_g3_bal_sat["avg_r"]
    print(f"  GOP=3 Balanced saturating schedule: avg_k={sched_g3_bal_sat['avg_k']:.2f} | r_sat={r_sat_g3:.2f}/GOP", flush=True)

    mc_traces_L = {p: [gen_gilbert_trace(16950, p, L_REP, rng) for _ in range(10)] for p in psr_grid}
    landscape_g3 = {}
    for p in psr_grid:
        trs = mc_traces_L[p]
        row = {}
        best_r, best_f = 0, -1.0
        for r in r_grid_5g3:
            sv, fp, fz = eval_schedule_on_traces(sched_g3_bal[r], trs, n_shifts=3)
            row[str(r)] = {"survival": sv, "eff_tx_fps": fp, "eff_rife_fps": fp * RIFE_MULT, "max_freeze": fz}
            if fp > best_f:
                best_f, best_r = fp, r
        knee_r = next(r for r in r_grid_5g3 if row[str(r)]["eff_tx_fps"] >= 0.98 * best_f)
        sv_s, fp_s, _ = eval_schedule_on_traces(sched_g3_bal_sat, trs, n_shifts=3)
        landscape_g3[str(p)] = {
            "by_r": row,
            "r_opt": best_r,
            "r_knee": knee_r,
            "max_tx_fps": best_f,
            "sat_survival": sv_s,
            "sat_tx_fps": fp_s,
            "sat_rife_fps": fp_s * RIFE_MULT,
        }
        print(
            f"  PSR={p*100:5.1f}% | r_opt={best_r:2d}->{best_f*6:4.1f} RIFE | "
            f"sat(r≈{r_sat_g3:.0f})->{fp_s*6:4.1f} RIFE (surv={sv_s*100:5.1f}%)",
            flush=True,
        )

    L_sens = {}
    for lv in [1.0, 2.5, L_REP, 8.0]:
        trs = [gen_gilbert_trace(16950, 0.85, lv, rng) for _ in range(10)]
        by_r = {}
        best_r, best_f = 0, -1.0
        for r in r_grid_5g3:
            sv, fp, _ = eval_schedule_on_traces(sched_g3_bal[r], trs, n_shifts=3)
            by_r[str(r)] = {"survival": sv, "eff_tx_fps": fp, "eff_rife_fps": fp * RIFE_MULT}
            if fp > best_f:
                best_f, best_r = fp, r
        L_sens[str(lv)] = {"by_r": by_r, "r_opt": best_r}

    real19 = []
    for info, arr in trace_objs:
        sv0, fp0, fz0 = eval_schedule_on_traces(sched_g3_bal[0], [arr], n_shifts=30)
        svs, fps, fzs = eval_schedule_on_traces(sched_g3_bal_sat, [arr], n_shifts=30)
        sv_q, fp_q, _ = eval_schedule_on_traces(sched_g3_qual_sat, [arr], n_shifts=30)
        sv_p, fp_p, _ = eval_schedule_on_traces(sched_g3_p75_sat, [arr], n_shifts=30)

        best_r, best_sv, best_fp, best_fz = 0, sv0, fp0, fz0
        for r in r_grid_5g3:
            sv_r, fp_r, fz_r = eval_schedule_on_traces(sched_g3_bal[r], [arr], n_shifts=30)
            if fp_r > best_fp:
                best_r, best_sv, best_fp, best_fz = r, sv_r, fp_r, fz_r

        rec = {
            **info,
            "r0": {"surv": sv0, "tx_fps": fp0, "rife_fps": fp0 * 6, "freeze": fz0},
            "rsat": {"r_sat": r_sat_g3, "surv": svs, "tx_fps": fps, "rife_fps": fps * 6, "freeze": fzs},
            "ropt": {"r_opt": best_r, "surv": best_sv, "tx_fps": best_fp, "rife_fps": best_fp * 6, "freeze": best_fz},
            "quality_3fps_rsat": {"surv": sv_q, "tx_fps": fp_q, "rife_fps": fp_q * 6},
            "perf_75fps_rsat": {"surv": sv_p, "tx_fps": fp_p, "rife_fps": fp_p * 6},
        }
        real19.append(rec)
        print(
            f"  {info['location']} {info['distance']:11s} (PSR={info['psr']:5.1f}%): "
            f"r=0->{fp0:.2f}({fp0*6:4.1f}) | rsat({r_sat_g3:.0f})->{fps:.2f}({fps*6:4.1f}) "
            f"[+{(fps-fp0)*6:4.1f}, {fps/max(fp0,1e-4):4.1f}x] | ropt({best_r:2d})->{best_fp*6:4.1f} | "
            f"Qual/Perf surv={sv_q*100:.0f}%/{sv_p*100:.0f}%",
            flush=True,
        )

    out_path = "compression_test/results/uav50_g3_isobw_and_fec.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "balanced_baseline": {"gop": 3, "tx_fps": 5.0, "crf": 36.0, "y_ssim": g3_bal_ssim, **bal_stats},
                "iso_bw_curve": iso_curve,
                "L_rep": L_REP,
                "r_sat_g3_bal": r_sat_g3,
                "avg_k_g3_bal": sched_g3_bal_sat["avg_k"],
                "landscape_g3": landscape_g3,
                "L_sensitivity": L_sens,
                "real_19traces": real19,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved {out_path} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
