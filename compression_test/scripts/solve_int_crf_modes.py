"""Solve exact iso-bandwidth TX FPS for integer CRF in {34, 36, 38} at GOP=3 on UAVdataset50 (480x270),
and update uav50_g3_isobw_and_fec.json with integer CRF Quality/Balanced/Performance presets.
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

from concurrent.futures import ProcessPoolExecutor
import glob
import json
import math
import subprocess
import tempfile
import time
import cv2
import numpy as np

from compression_test.scripts.bench_uav50 import (
    CHAN_PKTS_PER_SEC, FRAME_AES_HDR_BYTES, PAYLOAD_BYTES_PER_PKT, W, H, run_ffmpeg_codec,
)
from compression_test.scripts.bench_iso_bw_and_fec_g3 import payload_pps_stats
from compression_test.scripts.analyze_19traces_and_fec_opt import (
    FIELD_TRACES, build_fixed_r_schedule, eval_schedule_on_traces, load_field_trace,
)


def _decode_all(vp: str):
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


def _eval_video_at_fps_crf(args):
    vp, fps_crf_list = args
    bgrs, grays = _decode_all(vp)
    n_total = len(bgrs)
    res = {}
    with tempfile.TemporaryDirectory() as td:
        for idx_item, (tx_fps, crf_int) in enumerate(fps_crf_list):
            # Sample indices uniformly matching tx_fps out of 30 fps source
            step = 30.0 / tx_fps
            idxs = []
            cur = 0.0
            while int(round(cur)) < n_total:
                idxs.append(int(round(cur)))
                cur += step
            sub_b = [bgrs[i] for i in idxs]
            sub_g = [grays[i] for i in idxs]
            y4m = os.path.join(td, f"in_{idx_item}.y4m")
            p = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                 "-s", f"{W}x{H}", "-r", f"{tx_fps:.2f}", "-i", "-", "-pix_fmt", "yuv420p", y4m],
                stdin=subprocess.PIPE,
            )
            for f in sub_b:
                p.stdin.write(f.tobytes())
            p.stdin.close()
            p.wait()
            sz, sm = run_ffmpeg_codec(y4m, sub_g, "libx265", str(crf_int), 3, td, f"c{idx_item}")
            res[idx_item] = (sz, float(np.mean(sm)))
    return vp, res


def eval_50_candidates(vids: list[str], fps_crf_list: list[tuple[float, int]]) -> list[dict]:
    out = [{"sz": [None] * 50, "ssims": [0.0] * 50} for _ in fps_crf_list]
    with ProcessPoolExecutor(max_workers=6) as ex:
        for vp, res in ex.map(_eval_video_at_fps_crf, [(vp, fps_crf_list) for vp in vids]):
            vi = vids.index(vp)
            for k, (sz, sm) in res.items():
                out[k]["sz"][vi] = sz
                out[k]["ssims"][vi] = sm
    summaries = []
    for k, (tx_fps, crf_int) in enumerate(fps_crf_list):
        st = payload_pps_stats(out[k]["sz"], gop=3, tx_fps=tx_fps)
        summaries.append({
            "tx_fps": tx_fps,
            "rife_6x_fps": round(tx_fps * 6.0, 2),
            "crf": crf_int,
            "y_ssim": round(float(np.mean(out[k]["ssims"])), 4),
            "sizes": out[k]["sz"],
            **{kk: round(vv, 3) if isinstance(vv, float) else vv for kk, vv in st.items()},
        })
    return summaries


def main():
    t0 = time.perf_counter()
    vids = sorted(glob.glob("UAVdataset50/*.mp4"))
    base_json = json.load(open("compression_test/results/uav50_g3_isobw_and_fec.json", encoding="utf-8"))
    target_pps = base_json["balanced_baseline"]["payload_pps"]
    print(f"Balanced baseline (CRF=36, 5.00 fps): payload_pps={target_pps:.2f} pps", flush=True)

    # Probe exact FPS near CRF=34 (~2.5 fps) and CRF=38 (~9.8 fps)
    cands = [
        (2.40, 34),
        (2.50, 34),
        (2.60, 34),
        (9.50, 38),
        (9.80, 38),
        (10.00, 38),
    ]
    res1 = eval_50_candidates(vids, cands)
    for r in res1:
        print(
            f"  [Probe] CRF={r['crf']} TX={r['tx_fps']:.2f} fps (RIFE6x={r['rife_6x_fps']:.1f}) | "
            f"Y-SSIM={r['y_ssim']:.4f} | payload={r['payload_pps']:.2f} pps ({r['bw_pct_of_113']:.1f}%) | "
            f"r_sat={r['r_sat_avg_per_gop']:.1f} ({r['fec_overhead_pct']:.1f}%)",
            flush=True,
        )

    best_34 = min([r for r in res1 if r["crf"] == 34], key=lambda x: abs(x["payload_pps"] - target_pps))
    best_38 = min([r for r in res1 if r["crf"] == 38], key=lambda x: abs(x["payload_pps"] - target_pps))

    # Linearly refine to nearest 0.05 fps if > 0.5 pps away from target_pps
    fine_cands = []
    # For CRF=34
    pts34 = sorted([r for r in res1 if r["crf"] == 34], key=lambda x: x["payload_pps"])
    fps34_est = np.interp(target_pps, [p["payload_pps"] for p in pts34], [p["tx_fps"] for p in pts34])
    fps34_clean = round(float(fps34_est) * 20.0) / 20.0  # nearest 0.05 fps
    if abs(best_34["payload_pps"] - target_pps) > 0.4 and abs(fps34_clean - best_34["tx_fps"]) > 0.01:
        fine_cands.append((fps34_clean, 34))

    pts38 = sorted([r for r in res1 if r["crf"] == 38], key=lambda x: x["payload_pps"])
    fps38_est = np.interp(target_pps, [p["payload_pps"] for p in pts38], [p["tx_fps"] for p in pts38])
    fps38_clean = round(float(fps38_est) * 10.0) / 10.0  # nearest 0.1 fps
    if abs(best_38["payload_pps"] - target_pps) > 0.4 and abs(fps38_clean - best_38["tx_fps"]) > 0.02:
        fine_cands.append((fps38_clean, 38))

    if fine_cands:
        res2 = eval_50_candidates(vids, fine_cands)
        for r in res2:
            print(
                f"  [Refined] CRF={r['crf']} TX={r['tx_fps']:.2f} fps (RIFE6x={r['rife_6x_fps']:.1f}) | "
                f"Y-SSIM={r['y_ssim']:.4f} | payload={r['payload_pps']:.2f} pps ({r['bw_pct_of_113']:.1f}%) | "
                f"r_sat={r['r_sat_avg_per_gop']:.1f} ({r['fec_overhead_pct']:.1f}%)",
                flush=True,
            )
            if r["crf"] == 34:
                best_34 = r
            elif r["crf"] == 38:
                best_38 = r

    # Evaluate 19 real field traces survival consistency for integer CRF=34 Quality & CRF=38 Performance
    sched_q = build_fixed_r_schedule(best_34["sizes"], 3, best_34["tx_fps"], None, saturate=True)
    sched_p = build_fixed_r_schedule(best_38["sizes"], 3, best_38["tx_fps"], None, saturate=True)
    trace_objs = []
    for loc, dist, td in FIELD_TRACES:
        info, arr = load_field_trace(td)
        sv_q, fp_q, _ = eval_schedule_on_traces(sched_q, [arr], n_shifts=30)
        sv_p, fp_p, _ = eval_schedule_on_traces(sched_p, [arr], n_shifts=30)
        trace_objs.append((info["name"], dist, sv_q, fp_q * 6, sv_p, fp_p * 6))
        print(f"  {dist:11s}: Q(CRF34,{best_34['tx_fps']:.2f}f) surv={sv_q*100:.1f}% ({fp_q*6:.1f}) | P(CRF38,{best_38['tx_fps']:.1f}f) surv={sv_p*100:.1f}% ({fp_p*6:.1f})", flush=True)

    # Save updated presets cleanly into uav50_g3_isobw_and_fec.json
    def strip_sizes(d):
        return {k: v for k, v in d.items() if k != "sizes"}

    bal_entry = {
        "tx_fps": 5.0, "rife_6x_fps": 30.0, "crf": 36,
        "y_ssim": base_json["balanced_baseline"]["y_ssim"],
        **{k: round(v, 3) if isinstance(v, float) else v for k, v in base_json["balanced_baseline"].items() if k not in ("gop", "tx_fps", "crf", "y_ssim")},
    }
    base_json["int_crf_presets"] = {
        "quality": strip_sizes(best_34),
        "balanced": bal_entry,
        "performance": strip_sizes(best_38),
    }
    # Update trace_objs survival fields cleanly
    for rec, (_, _, sv_q, rfp_q, sv_p, rfp_p) in zip(base_json["real_19traces"], trace_objs):
        rec["quality_crf34_rsat"] = {"surv": sv_q, "tx_fps": rfp_q / 6.0, "rife_fps": rfp_q}
        rec["perf_crf38_rsat"] = {"surv": sv_p, "tx_fps": rfp_p / 6.0, "rife_fps": rfp_p}

    with open("compression_test/results/uav50_g3_isobw_and_fec.json", "w", encoding="utf-8") as f:
        json.dump(base_json, f, indent=2, ensure_ascii=False)
    print(f"\nUpdated compression_test/results/uav50_g3_isobw_and_fec.json in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
