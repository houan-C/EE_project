"""SSIM-matched per-GOP H.265 benchmark (30 fps & 5 fps) + TX-Saturating FEC & QFD evaluation on UAVdataset50."""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor, as_completed
import glob
import json
import math
import subprocess
import tempfile
import time
import cv2
import numpy as np

from compression_test.scripts.bench_uav50 import (
    W, H, PAYLOAD_BYTES_PER_PKT, FRAME_AES_HDR_BYTES, CHAN_PKTS_PER_SEC, SRC_FPS,
    GOPS_SWEEP, PSR_GRID, run_ffmpeg_codec, eval_analytical_psr, eval_trace_replay,
)

# Per-GOP CRFs calibrated on 5-clip sample to match H.265 GOP=30 CRF=32 Y-SSIM (~0.856 sample / ~0.821 full 50-video)
MATCHED_CRF_30FPS = {
    1: "26",
    2: "31.3",
    3: "31.9",
    5: "32",
    10: "32.5",
    30: "32",
}

MATCHED_CRF_5FPS = {
    1: "32.3",
    2: "35.9",
    3: "36.0",
    5: "35.8",
    10: "35.5",
    30: "35.1",
}

TARGET_TX_FPS = 5.0
RIFE_MULT = 6  # 5 fps TX -> 30 fps RX output via RIFE
RS_MAX_N = 255 # GF(2^8) Reed-Solomon codeword limit (v4.1 h265fec_common.py)


def encode_video_matched_and_5fps(video_path: str) -> dict:
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(video_path)
    frames_bgr, frames_gray = [], []
    while True:
        ret, f = cap.read()
        if not ret:
            break
        r = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
        frames_bgr.append(r)
        frames_gray.append(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY))
    cap.release()

    f5_bgr = frames_bgr[::6]
    f5_gray = frames_gray[::6]

    out_30_need, out_5 = {}, {}
    with tempfile.TemporaryDirectory() as td:
        y4m_30 = os.path.join(td, "in30.y4m")
        p30 = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-pix_fmt", "yuv420p", y4m_30],
            stdin=subprocess.PIPE,
        )
        for f in frames_bgr:
            p30.stdin.write(f.tobytes())
        p30.stdin.close()
        p30.wait()

        for g in (2, 3, 10):
            sz, sm = run_ffmpeg_codec(y4m_30, frames_gray, "libx265", MATCHED_CRF_30FPS[g], g, td, f"m30_g{g}")
            out_30_need[g] = {"sizes": sz, "ssim": sm}

        y4m_5 = os.path.join(td, "in5.y4m")
        p5 = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{W}x{H}", "-r", "5", "-i", "-", "-pix_fmt", "yuv420p", y4m_5],
            stdin=subprocess.PIPE,
        )
        for f in f5_bgr:
            p5.stdin.write(f.tobytes())
        p5.stdin.close()
        p5.wait()

        for g in GOPS_SWEEP:
            sz, sm = run_ffmpeg_codec(y4m_5, f5_gray, "libx265", MATCHED_CRF_5FPS[g], g, td, f"m5_g{g}")
            out_5[g] = {"sizes": sz, "ssim": sm}

    return {
        "video": os.path.basename(video_path),
        "matched_30_extra": out_30_need,
        "matched_5fps": out_5,
    }


def encode_5fps_only(video_path: str) -> dict:
    """Fast re-encode of calibrated 5 fps stream when 30 fps encodings are already cached."""
    cv2.setNumThreads(1)
    cap = cv2.VideoCapture(video_path)
    f5_bgr, f5_gray = [], []
    idx = 0
    while True:
        ret, f = cap.read()
        if not ret:
            break
        if idx % 6 == 0:
            r = cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA)
            f5_bgr.append(r)
            f5_gray.append(cv2.cvtColor(r, cv2.COLOR_BGR2GRAY))
        idx += 1
    cap.release()

    out_5 = {}
    with tempfile.TemporaryDirectory() as td:
        y4m_5 = os.path.join(td, "in5.y4m")
        p5 = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{W}x{H}", "-r", "5", "-i", "-", "-pix_fmt", "yuv420p", y4m_5],
            stdin=subprocess.PIPE,
        )
        for f in f5_bgr:
            p5.stdin.write(f.tobytes())
        p5.stdin.close()
        p5.wait()

        for g in GOPS_SWEEP:
            sz, sm = run_ffmpeg_codec(y4m_5, f5_gray, "libx265", MATCHED_CRF_5FPS[g], g, td, f"m5_g{g}")
            out_5[g] = {"sizes": sz, "ssim": sm}
    return {"video": os.path.basename(video_path), "matched_5fps": out_5}


def load_trace_bits(path: str) -> np.ndarray:
    with open(path, "r", encoding="utf-8") as f:
        s = f.read().strip()
    return np.array([int(ch) for ch in s if ch in ("0", "1")], dtype=np.uint8)


def gen_gilbert_trace(n: int, psr: float, L: float, rng: np.random.Generator) -> np.ndarray:
    """Generate erasure bitstring (0=OK, 1=LOSS) of length n with mean PSR and mean burst L."""
    loss_p = 1.0 - psr
    if loss_p <= 1e-12:
        return np.zeros(n, dtype=np.uint8)
    if loss_p >= 1.0 - 1e-12:
        return np.ones(n, dtype=np.uint8)
    if L <= 1.0 + 1e-9:
        return (rng.random(n) < loss_p).astype(np.uint8)
    mg = L * psr / loss_p
    if mg < 1.0:
        return (rng.random(n) < loss_p).astype(np.uint8)
    parts, tot = [], 0
    while tot < n + int(10 * (mg + L)):
        m = max(100, int(n / (mg + L) * 1.3) + 100)
        lens = np.empty(2 * m, dtype=np.int64)
        lens[0::2] = rng.geometric(1.0 / mg, m)
        lens[1::2] = rng.geometric(1.0 / L, m)
        parts.append(np.repeat(np.tile(np.array([0, 1], np.uint8), m), lens))
        tot += int(lens.sum())
    seq = np.concatenate(parts)
    st = int(rng.integers(0, len(seq) - n))
    return seq[st : st + n]


def build_5fps_units(vid_sizes_list: list[list[int]], gop: int, saturate_tx: bool = True) -> dict:
    """Precompute RS block geometry and deterministic 5-fps schedule over 150s (16950 slots)."""
    unit_k, unit_n, unit_r, unit_subblocks = [], [], [], []
    target_blk_pkts = int(math.floor(CHAN_PKTS_PER_SEC * gop / TARGET_TX_FPS))
    n_sub = max(1, math.ceil(target_blk_pkts / 226))

    for sz in vid_sizes_list:
        for i in range(0, len(sz) - gop + 1, gop):
            blk_bytes = sum(sz[i : i + gop]) + gop * FRAME_AES_HDR_BYTES
            k_blk = math.ceil(blk_bytes / PAYLOAD_BYTES_PER_PKT)
            if saturate_tx:
                n_blk = max(k_blk, target_blk_pkts)
                m = max(n_sub, math.ceil(n_blk / RS_MAX_N))
                r_blk = max(0, n_blk - k_blk)
            else:
                m = max(1, math.ceil(k_blk / RS_MAX_N))
                n_blk = k_blk
                r_blk = 0
            subs = []
            for s in range(m):
                ks = k_blk // m + (1 if s < (k_blk % m) else 0)
                rs = r_blk // m + (1 if s < (r_blk % m) else 0)
                subs.append((ks, rs))
            unit_k.append(k_blk)
            unit_n.append(k_blk + r_blk)
            unit_r.append(r_blk)
            unit_subblocks.append(subs)

    unit_k = np.array(unit_k, dtype=np.int32)
    unit_n = np.array(unit_n, dtype=np.int32)
    unit_r = np.array(unit_r, dtype=np.int32)
    U = len(unit_k)
    trace_len = 16950
    gop_dt = gop / TARGET_TX_FPS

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
        n_pkts = int(unit_n[uid])
        if s_slot + n_pkts > trace_len:
            break
        starts.append(s_slot)
        u_idxs.append(uid)
        slot_cur = s_slot + n_pkts
        t_now = slot_cur / CHAN_PKTS_PER_SEC
        last_u = u

    return {
        "gop": gop,
        "unit_k": unit_k,
        "unit_n": unit_n,
        "unit_r": unit_r,
        "unit_subblocks": unit_subblocks,
        "starts": starts,
        "u_idxs": u_idxs,
    }


def eval_5fps_units_on_trace(units: dict, trace: np.ndarray, n_shifts: int = 30) -> dict:
    """Evaluate pre-scheduled 5-fps GOP units across circularly shifted erasure traces."""
    gop = units["gop"]
    unit_k = units["unit_k"]
    unit_n = units["unit_n"]
    unit_r = units["unit_r"]
    unit_subblocks = units["unit_subblocks"]
    starts = units["starts"]
    u_idxs = units["u_idxs"]
    trace_len = len(trace)
    dur_s = trace_len / CHAN_PKTS_PER_SEC

    shift_step = max(1, trace_len // n_shifts)
    tx_frames_total = len(starts) * gop
    tx_fps = tx_frames_total / dur_s

    surv_rates, eff_fps_list, max_freezes = [], [], []
    trace2 = np.concatenate([trace, trace]).astype(np.int32)
    pref = np.concatenate(([0], np.cumsum(trace2)))

    for s_idx in range(n_shifts):
        off = (s_idx * shift_step) % trace_len
        ok_frames = 0
        dec_times = [0.0]
        for s_slot, uid in zip(starts, u_idxs):
            pos = off + s_slot
            ok = True
            for ks, rs in unit_subblocks[uid]:
                ns = ks + rs
                losses = int(pref[pos + ns] - pref[pos])
                if losses > rs:
                    ok = False
                    break
                pos += ns
            if ok:
                ok_frames += gop
                dec_times.append((s_slot + int(unit_n[uid])) / CHAN_PKTS_PER_SEC)
        dec_times.append(dur_s)
        max_freeze = max(b - a for a, b in zip(dec_times[:-1], dec_times[1:])) if len(dec_times) > 1 else dur_s
        surv_rates.append(ok_frames / max(1, tx_frames_total))
        eff_fps_list.append(ok_frames / dur_s)
        max_freezes.append(max_freeze)

    avg_k = float(np.mean(unit_k))
    avg_n = float(np.mean(unit_n))
    avg_r = float(np.mean(unit_r))
    return {
        "avg_k_per_gop": avg_k,
        "avg_n_per_gop": avg_n,
        "avg_r_per_gop": avg_r,
        "avg_k_per_frame": avg_k / gop,
        "avg_r_per_frame": avg_r / gop,
        "fec_overhead_pct": float(100.0 * avg_r / max(1e-9, avg_n)),
        "tx_fps": float(tx_fps),
        "survival": float(np.mean(surv_rates)),
        "eff_tx_fps": float(np.mean(eff_fps_list)),
        "eff_rife_fps": float(np.mean(eff_fps_list) * RIFE_MULT),
        "avg_max_freeze_s": float(np.mean(max_freezes)),
        "gop_window_s": float(gop / TARGET_TX_FPS),
    }


def main():
    t0 = time.perf_counter()
    videos = sorted(glob.glob("UAVdataset50/*.mp4"))
    raw_cache_30 = "compression_test/results/uav50_raw_cache.json"
    matched_cache_path = "compression_test/results/uav50_matched_raw_cache.json"

    with open(raw_cache_30, "r", encoding="utf-8") as f:
        old_by_vid = {r["video"]: r for r in json.load(f)}

    if os.path.exists(matched_cache_path):
        print(f"Loading cached {matched_cache_path}...", flush=True)
        with open(matched_cache_path, "r", encoding="utf-8") as f:
            cache = json.load(f)
        matched_30 = {int(k): v for k, v in cache["matched_30"].items()}
        if cache.get("crf_5fps") == {str(k): v for k, v in MATCHED_CRF_5FPS.items()}:
            matched_5 = {int(k): v for k, v in cache["matched_5"].items()}
        else:
            print("Re-encoding 5fps at SSIM-matched CRFs across 50 videos...", flush=True)
            max_workers = min(16, os.cpu_count() or 8)
            rows5 = []
            with ProcessPoolExecutor(max_workers=max_workers) as ex:
                futs = [ex.submit(encode_5fps_only, vp) for vp in videos]
                for idx, fut in enumerate(as_completed(futs), start=1):
                    rows5.append(fut.result())
                    if idx % 10 == 0 or idx == len(videos):
                        print(f"  5fps Completed {idx}/{len(videos)} videos ({time.perf_counter() - t0:.1f}s)", flush=True)
            rows5.sort(key=lambda r: r["video"])
            matched_5 = {g: [r["matched_5fps"][g] for r in rows5] for g in GOPS_SWEEP}
            with open(matched_cache_path, "w", encoding="utf-8") as f:
                json.dump(
                    {
                        "matched_30": matched_30,
                        "matched_5": matched_5,
                        "crf_5fps": {str(k): v for k, v in MATCHED_CRF_5FPS.items()},
                    },
                    f,
                )
            print(f"Updated {matched_cache_path} with calibrated 5fps encodings", flush=True)
    else:
        print(f"Encoding {len(videos)} videos for matched 30fps & 5fps...", flush=True)
        max_workers = min(16, os.cpu_count() or 8)
        rows = []
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(encode_video_matched_and_5fps, vp) for vp in videos]
            for idx, fut in enumerate(as_completed(futs), start=1):
                rows.append(fut.result())
                if idx % 10 == 0 or idx == len(videos):
                    print(f"  Completed {idx}/{len(videos)} videos ({time.perf_counter() - t0:.1f}s)", flush=True)
        rows.sort(key=lambda r: r["video"])
        matched_30 = {g: [] for g in GOPS_SWEEP}
        matched_5 = {g: [] for g in GOPS_SWEEP}
        for r in rows:
            ov = old_by_vid[r["video"]]
            matched_30[1].append(ov["table41"]["H.265 (GOP=1, CRF=26)"])
            matched_30[5].append(ov["h265_gop_sweep"]["5"])
            matched_30[30].append(ov["h265_gop_sweep"]["30"])
            for g in (2, 3, 10):
                matched_30[g].append(r["matched_30_extra"][g])
            for g in GOPS_SWEEP:
                matched_5[g].append(r["matched_5fps"][g])
        with open(matched_cache_path, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "matched_30": matched_30,
                    "matched_5": matched_5,
                    "crf_5fps": {str(k): v for k, v in MATCHED_CRF_5FPS.items()},
                },
                f,
            )

    traces = {
        "0.86km": load_trace_bits("results/test_20261129_083055/trace_r1_s0_113pps.txt"),
        "1.5km": load_trace_bits("results/test_20261129_085313/trace_r1_s0_113pps.txt"),
        "3.9km": load_trace_bits("results/test_20261129_090802/trace_r1_s0_113pps.txt"),
    }

    # 1. Section 6.3 matched-SSIM 30 fps (r=0)
    print("\n=== 1) QUALITY-MATCHED H.265 30fps (r=0, UAVdataset50 480x270) ===", flush=True)
    matched_30_stats = {}
    for g in GOPS_SWEEP:
        sz_lists = [d["sizes"] for d in matched_30[g]]
        ssims = [d["ssim"] for d in matched_30[g]]
        all_sz = [b for sl in sz_lists for b in sl]
        all_pkts = [math.ceil((b + FRAME_AES_HDR_BYTES) / PAYLOAD_BYTES_PER_PKT) for b in all_sz]
        mdus = [sum(sl[k : k + g]) for sl in sz_lists for k in range(0, len(sl), g) if len(sl[k : k + g]) == g]
        entry = {
            "crf": MATCHED_CRF_30FPS[g],
            "avg_bytes": float(np.mean(all_sz)),
            "mdu_bytes": float(np.mean(mdus)),
            "avg_pkts": float(np.mean(all_pkts)),
            "tx_fps_cap": float(min(SRC_FPS, CHAN_PKTS_PER_SEC / np.mean(all_pkts))),
            "ssim": float(np.mean(ssims)),
            "iid": {},
            "gilbert_L421": {},
            "traces": {},
        }
        for psr in PSR_GRID:
            si, fi = eval_analytical_psr(sz_lists, g, psr, 1.0)
            sg, fg = eval_analytical_psr(sz_lists, g, psr, 4.21)
            entry["iid"][str(psr)] = {"survival": si, "eff_fps": fi}
            entry["gilbert_L421"][str(psr)] = {"survival": sg, "eff_fps": fg}
        for tname, tr in traces.items():
            st, ft = eval_trace_replay(sz_lists, g, tr, n_shifts=30)
            entry["traces"][tname] = {"survival": st, "eff_fps": ft}
        matched_30_stats[g] = entry
        tr_d = entry["traces"]
        print(
            f"  GOP={g:2d} (CRF={entry['crf']:>4s}): SSIM={entry['ssim']:.4f} | avg={entry['avg_bytes']:6.1f}B ({entry['avg_pkts']:5.2f}p) | "
            f"MDU={entry['mdu_bytes']:7.1f}B | TXcap={entry['tx_fps_cap']:5.2f}fps | "
            f"11/29={tr_d['0.86km']['eff_fps']:5.2f}/{tr_d['1.5km']['eff_fps']:5.2f}/{tr_d['3.9km']['eff_fps']:4.2f}",
            flush=True,
        )

    # 2. Calibrated 5 fps source (200 ms step) + Near-Field TX Saturation Check + Saturating FEC
    print("\n=== 2) CALIBRATED 5 fps SOURCE & NEAR-FIELD TX SATURATION FEC ===", flush=True)
    rng = np.random.default_rng(20261207)
    fec_5fps_stats = {}
    for g in GOPS_SWEEP:
        sz_lists = [d["sizes"] for d in matched_5[g]]
        ssims = [d["ssim"] for d in matched_5[g]]
        all_sz = [b for sl in sz_lists for b in sl]
        all_pkts = [math.ceil((b + FRAME_AES_HDR_BYTES) / PAYLOAD_BYTES_PER_PKT) for b in all_sz]
        data_pps_at_5fps = TARGET_TX_FPS * float(np.mean(all_pkts))
        spare_pps = CHAN_PKTS_PER_SEC - data_pps_at_5fps

        units_sat = build_5fps_units(sz_lists, g, saturate_tx=True)
        units_nofec = build_5fps_units(sz_lists, g, saturate_tx=False)

        tr_nofec, tr_sat = {}, {}
        for tname, tr in traces.items():
            tr_nofec[tname] = eval_5fps_units_on_trace(units_nofec, tr, n_shifts=30)
            tr_sat[tname] = eval_5fps_units_on_trace(units_sat, tr, n_shifts=30)

        psr_iid_sat, psr_gil_sat, psr_gil_nofec = {}, {}, {}
        for psr in PSR_GRID:
            res_i, res_g, res_gn = [], [], []
            for _ in range(10):
                ti = gen_gilbert_trace(16950, psr, 1.0, rng)
                tg = gen_gilbert_trace(16950, psr, 4.21, rng)
                res_i.append(eval_5fps_units_on_trace(units_sat, ti, n_shifts=3))
                res_g.append(eval_5fps_units_on_trace(units_sat, tg, n_shifts=3))
                res_gn.append(eval_5fps_units_on_trace(units_nofec, tg, n_shifts=3))
            psr_iid_sat[str(psr)] = {
                "survival": float(np.mean([x["survival"] for x in res_i])),
                "eff_tx_fps": float(np.mean([x["eff_tx_fps"] for x in res_i])),
                "eff_rife_fps": float(np.mean([x["eff_rife_fps"] for x in res_i])),
                "avg_max_freeze_s": float(np.mean([x["avg_max_freeze_s"] for x in res_i])),
            }
            psr_gil_sat[str(psr)] = {
                "survival": float(np.mean([x["survival"] for x in res_g])),
                "eff_tx_fps": float(np.mean([x["eff_tx_fps"] for x in res_g])),
                "eff_rife_fps": float(np.mean([x["eff_rife_fps"] for x in res_g])),
                "avg_max_freeze_s": float(np.mean([x["avg_max_freeze_s"] for x in res_g])),
            }
            psr_gil_nofec[str(psr)] = {
                "survival": float(np.mean([x["survival"] for x in res_gn])),
                "eff_tx_fps": float(np.mean([x["eff_tx_fps"] for x in res_gn])),
                "eff_rife_fps": float(np.mean([x["eff_rife_fps"] for x in res_gn])),
                "avg_max_freeze_s": float(np.mean([x["avg_max_freeze_s"] for x in res_gn])),
            }

        fec_5fps_stats[g] = {
            "crf": MATCHED_CRF_5FPS[g],
            "ssim": float(np.mean(ssims)),
            "avg_bytes": float(np.mean(all_sz)),
            "avg_pkts_per_frame": float(np.mean(all_pkts)),
            "data_pps_at_5fps": float(data_pps_at_5fps),
            "spare_pps_for_fec": float(spare_pps),
            "traces_nofec": tr_nofec,
            "traces_sat_fec": tr_sat,
            "iid_sat_fec": psr_iid_sat,
            "gilbert_L421_sat_fec": psr_gil_sat,
            "gilbert_L421_nofec": psr_gil_nofec,
        }
        s086 = tr_sat["0.86km"]
        s15 = tr_sat["1.5km"]
        s39 = tr_sat["3.9km"]
        n39 = tr_nofec["3.9km"]
        print(
            f"  GOP={g:2d} (CRF={MATCHED_CRF_5FPS[g]}): SSIM={np.mean(ssims):.4f} | 5fps data={data_pps_at_5fps:5.1f} pps "
            f"(spare={spare_pps:+5.1f} pps, FEC={s086['fec_overhead_pct']:4.1f}%) | "
            f"0.86km={s086['eff_tx_fps']:.2f}->{s086['eff_rife_fps']:.1f} | "
            f"1.5km={s15['eff_tx_fps']:.2f}->{s15['eff_rife_fps']:.1f} | "
            f"3.9km={s39['eff_tx_fps']:.2f}->{s39['eff_rife_fps']:.1f} (vs r=0: {n39['eff_tx_fps']:.2f})",
            flush=True,
        )

    # 3. Purely Theoretical QFD Distance -> RSSI -> PSR -> Adaptive GOP Table
    D_a, rssi_a, psr_a = 1500.0, -58.4, 0.9350
    D_b, rssi_b, psr_b = 3800.0, -74.8, 0.5801
    n_pl = (rssi_a - rssi_b) / (10.0 * math.log10(D_b / D_a))
    m_sl = (psr_a - psr_b) / (rssi_a - rssi_b)
    rssi_knee = rssi_a + (1.0 - psr_a) / m_sl
    D_knee = D_a * (10.0 ** ((rssi_a - rssi_knee) / (10.0 * n_pl)))

    psr_xs = np.array([float(p) for p in sorted(fec_5fps_stats[1]["gilbert_L421_sat_fec"].keys(), key=float)])
    distances = [300, 600, 900, 1200, 1400, 1600, 1800, 2000, 2200, 2500, 2800, 3100, 3400, 3800, 4200]
    qfd_table = []
    print("\n=== 3) THEORETICAL QFD DISTANCE -> RSSI -> PSR -> BEST GOP (5fps + Sat FEC, L=4.21) ===", flush=True)
    for D in distances:
        rssi_d = rssi_a - 10.0 * n_pl * math.log10(D / D_a)
        psr_d = float(np.clip(psr_a + m_sl * (rssi_d - rssi_a), 0.0, 1.0))
        row_d = {"distance_m": D, "rssi_dbm": rssi_d, "psr_pred": psr_d, "gops": {}}
        best_g, best_f = None, -1.0
        for g in GOPS_SWEEP:
            ys_eff = np.array([fec_5fps_stats[g]["gilbert_L421_sat_fec"][str(p)]["eff_tx_fps"] for p in psr_xs])
            ys_srv = np.array([fec_5fps_stats[g]["gilbert_L421_sat_fec"][str(p)]["survival"] for p in psr_xs])
            eff_d = float(np.interp(psr_d, psr_xs, ys_eff))
            srv_d = float(np.interp(psr_d, psr_xs, ys_srv))
            row_d["gops"][g] = {"eff_tx_fps": eff_d, "eff_rife_fps": eff_d * RIFE_MULT, "survival": srv_d}
            if eff_d > best_f:
                best_f = eff_d
                best_g = g
        row_d["best_gop"] = best_g
        qfd_table.append(row_d)
        print(f"  D={D:4d}m | RSSI={rssi_d:6.1f}dBm | PSR_pred={psr_d*100:5.1f}% -> best GOP={best_g:2d} ({best_f:.2f} TX / {best_f*6:.1f} RIFE fps)", flush=True)

    out_path = "compression_test/results/uav50_matched_and_fec_results.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "matched_30fps_nofec": matched_30_stats,
                "tx5fps_fec_saturation": fec_5fps_stats,
                "qfd_theoretical": {
                    "params": {"n": n_pl, "m_per_db": m_sl, "rssi_knee_dbm": rssi_knee, "d_knee_m": D_knee},
                    "curve": qfd_table,
                },
            },
            f,
            indent=2,
        )
    print(f"\nSaved {out_path} in {time.perf_counter() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
