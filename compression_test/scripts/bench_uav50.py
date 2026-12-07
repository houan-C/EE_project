"""Full 50-video UAVdataset50 benchmark (480x270) for Report Table 4-1 and Section 6.3.

Part 1 (Table 4-1):
  Compares 6 codec configurations at fixed settings matched to H.265 CRF=32 avg Y-SSIM:
    1. WebP (Q=15, stripped 20B RIFF/VP8 container header)
    2. AVIF single-frame (Q=34, speed=10, stripped ISOBMFF container header)
    3. AV1 native differential compression (libaom-av1 GOP=30, CRF=55, raw OBU packet bytes)
    4. Custom Differential AVIF (GMC + SkyMask GOP=30, Q=35, stripped ISOBMFF + 6B patch coords)
    5. H.265 GOP=1 (libx265 ultrafast zerolatency CRF=26, stripped MP4/SEI headers)
    6. H.265 GOP=30 (libx265 ultrafast zerolatency CRF=32, stripped MP4/SEI headers)

Part 2 (Section 6.3):
  Sweeps H.265 CRF=32 GOP in {1, 2, 3, 5, 10, 30} across:
    - Analytical/Monte Carlo i.i.d. PSR (50%..100%, L=1)
    - Gilbert burst loss (50%..100%, L=4.21 from 3.9km trace)
    - Real 11/29 Ruifang field traces (0.86km, 1.5km, 3.9km)
"""

import os
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import collections
from concurrent.futures import ProcessPoolExecutor, as_completed
import glob
import io
import json
import math
import subprocess
import tempfile
import time
import cv2
import numpy as np
from PIL import Image

W, H = 480, 270
PAYLOAD_BYTES_PER_PKT = 222
FRAME_AES_HDR_BYTES = 40
CHAN_PKTS_PER_SEC = 113.0
SRC_FPS = 30.0
GOPS_SWEEP = [1, 2, 3, 5, 10, 30]
PSR_GRID = [0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90, 0.92, 0.95, 0.97, 0.99, 1.00]


def fast_ssim_y(img1: np.ndarray, img2: np.ndarray) -> float:
    I1 = img1.astype(np.float64)
    I2 = img2.astype(np.float64)
    C1 = (0.01 * 255.0) ** 2
    C2 = (0.03 * 255.0) ** 2
    mu1 = cv2.boxFilter(I1, -1, (7, 7), borderType=cv2.BORDER_REFLECT)
    mu2 = cv2.boxFilter(I2, -1, (7, 7), borderType=cv2.BORDER_REFLECT)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    cov_norm = 49.0 / 48.0
    sigma1_sq = (cv2.boxFilter(I1 * I1, -1, (7, 7), borderType=cv2.BORDER_REFLECT) - mu1_sq) * cov_norm
    sigma2_sq = (cv2.boxFilter(I2 * I2, -1, (7, 7), borderType=cv2.BORDER_REFLECT) - mu2_sq) * cov_norm
    sigma12 = (cv2.boxFilter(I1 * I2, -1, (7, 7), borderType=cv2.BORDER_REFLECT) - mu1_mu2) * cov_norm
    num = (2.0 * mu1_mu2 + C1) * (2.0 * sigma12 + C2)
    den = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    return float((num / den)[3:-3, 3:-3].mean())


def strip_webp_header(b: bytes) -> int:
    pos = b.find(b"VP8")
    if pos >= 0:
        return len(b) - (pos + 8)
    return len(b) - 20


def strip_avif_header(b: bytes) -> int:
    pos = b.find(b"mdat")
    if pos >= 4:
        return len(b) - (pos + 4)
    return len(b)


def detect_sky_mask_fast(frame_bgr: np.ndarray) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    hc, sc, vc = cv2.split(hsv)
    sky_color = ((sc < 80) & (vc > 140)).astype(np.uint8) * 255
    blue_sky = ((hc > 90) & (hc < 130) & (sc > 30) & (vc > 100)).astype(np.uint8) * 255
    sky_raw = cv2.bitwise_or(sky_color, blue_sky)
    rows = np.arange(h, dtype=np.float32) / h
    pw = np.where(rows < 0.4, 255.0, np.where(rows < 0.7, 255.0 * (1.0 - (rows - 0.4) / 0.3), 0.0)).astype(np.uint8)
    pw_2d = np.repeat(pw[:, None], w, axis=1)
    sky_mask = cv2.bitwise_and(sky_raw, pw_2d)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    sky_mask = cv2.morphologyEx(sky_mask, cv2.MORPH_CLOSE, kernel)
    sky_mask = cv2.morphologyEx(sky_mask, cv2.MORPH_OPEN, kernel)
    sky_mask = cv2.GaussianBlur(sky_mask, (21, 21), 0)
    _, sky_mask = cv2.threshold(sky_mask, 127, 255, cv2.THRESH_BINARY)
    return sky_mask


def run_ffmpeg_codec(raw_y4m: str, frames_gray: list[np.ndarray], codec: str, crf: int, gop: int, td: str, tag: str):
    ext = "mp4" if codec == "libx265" else "ivf"
    enc_path = os.path.join(td, f"{tag}.{ext}")
    dec_raw = os.path.join(td, f"{tag}.yuv")

    if codec == "libx265":
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error", "-i", raw_y4m,
            "-c:v", "libx265", "-preset", "ultrafast", "-tune", "zerolatency",
            "-crf", str(crf), "-g", str(gop),
            "-x265-params", f"keyint={gop}:min-keyint={gop}:scenecut=0:bframes=0:info=0:repeat-headers=0:threads=1",
            enc_path,
        ]
    else:
        cmd = [
            "ffmpeg", "-y", "-loglevel", "error", "-i", raw_y4m,
            "-c:v", "libaom-av1", "-usage", "realtime", "-cpu-used", "8",
            "-lag-in-frames", "0", "-threads", "1", "-crf", str(crf), "-b:v", "0",
            "-g", str(gop), "-keyint_min", str(gop), "-f", "ivf", enc_path,
        ]
    subprocess.run(cmd, check=True)

    pkt_out = subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "packet=size", "-of", "csv=p=0", enc_path],
        text=True,
    ).strip().splitlines()
    sizes = [int(ln) for ln in pkt_out if ln.strip()]

    subprocess.run(
        ["ffmpeg", "-y", "-loglevel", "error", "-i", enc_path, "-f", "rawvideo", "-pix_fmt", "yuv420p", dec_raw],
        check=True,
    )
    y_size = W * H
    frame_bytes = y_size * 3 // 2
    with open(dec_raw, "rb") as f:
        raw_bytes = f.read()
    ssims = []
    for idx, orig_y in enumerate(frames_gray):
        dec_y = np.frombuffer(raw_bytes[idx * frame_bytes : idx * frame_bytes + y_size], dtype=np.uint8).reshape((H, W))
        ssims.append(fast_ssim_y(orig_y, dec_y))
    os.remove(enc_path)
    os.remove(dec_raw)
    return sizes, float(np.mean(ssims))


def run_still_codec(frames_bgr: list[np.ndarray], frames_gray: list[np.ndarray], fmt: str, quality: int):
    sizes, ssims = [], []
    for f, orig_y in zip(frames_bgr, frames_gray):
        rgb = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        buf = io.BytesIO()
        if fmt == "WEBP":
            Image.fromarray(rgb).save(buf, format="WEBP", quality=quality)
            b = buf.getvalue()
            sizes.append(strip_webp_header(b))
        else:
            Image.fromarray(rgb).save(buf, format="AVIF", quality=quality, speed=10)
            b = buf.getvalue()
            sizes.append(strip_avif_header(b))
        dec = np.array(Image.open(io.BytesIO(b)))
        dec_y = cv2.cvtColor(dec, cv2.COLOR_RGB2GRAY)
        ssims.append(fast_ssim_y(orig_y, dec_y))
    return sizes, float(np.mean(ssims))


def run_custom_diff_avif(frames_bgr: list[np.ndarray], frames_gray: list[np.ndarray], quality: int = 35, gop: int = 30):
    prev_gray = rx_mock_bg = rx_color_bg = prev_bbox = sky_mask_cache = None
    total_dx = total_dy = last_dx = last_dy = smooth_dx = smooth_dy = 0.0
    dx_hist = collections.deque(maxlen=5)
    dy_hist = collections.deque(maxlen=5)
    sizes, ssims, mdu_sizes = [], [], []
    cur_mdu = 0
    full_count = 0

    for idx, (frame, curr_gray) in enumerate(zip(frames_bgr, frames_gray)):
        force_full = (idx % gop == 0)
        if sky_mask_cache is None or (idx % gop == 0):
            sky_mask_cache = detect_sky_mask_fast(frame)
        ground_mask = cv2.bitwise_not(sky_mask_cache)

        if prev_gray is None or force_full:
            prev_gray = curr_gray.copy()
            rx_mock_bg = curr_gray.copy()
            rx_color_bg = frame.copy()

        raw_dx = raw_dy = 0.0
        prev_pts = cv2.goodFeaturesToTrack(cv2.bitwise_and(prev_gray, ground_mask), maxCorners=150, qualityLevel=0.2, minDistance=7)
        if prev_pts is not None and len(prev_pts) > 4:
            curr_pts, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, prev_pts, None)
            if curr_pts is not None:
                gp, gc = prev_pts[status == 1], curr_pts[status == 1]
                if len(gp) > 4:
                    mat, _ = cv2.estimateAffinePartial2D(gp, gc)
                    if mat is not None:
                        raw_dx, raw_dy = mat[0, 2], mat[1, 2]
        smooth_dx = smooth_dx * 0.6 + raw_dx * 0.4
        smooth_dy = smooth_dy * 0.6 + raw_dy * 0.4
        if abs(smooth_dx) > 0.3 or abs(smooth_dy) > 0.3:
            total_dx += smooth_dx
            total_dy += smooth_dy
        prev_gray = curr_gray.copy()

        dx_hist.append(total_dx - last_dx)
        dy_hist.append(total_dy - last_dy)
        ix = int(round(sorted(dx_hist)[len(dx_hist) // 2]))
        iy = int(round(sorted(dy_hist)[len(dy_hist) // 2]))
        M = np.array([[1.0, 0.0, float(ix)], [0.0, 1.0, float(iy)]], dtype=np.float32)
        aligned_bg = cv2.warpAffine(rx_mock_bg, M, (W, H))

        diff = cv2.absdiff(curr_gray, aligned_bg)
        gdiff = cv2.bitwise_and(diff, ground_mask)
        nstd = float(np.std(gdiff[ground_mask > 0])) if np.any(ground_mask > 0) else 10.0
        gth = max(15, min(35, int(nstd * 3.5 + 8)))
        _, gfg = cv2.threshold(gdiff, gth, 255, cv2.THRESH_BINARY)
        _, sfg = cv2.threshold(cv2.bitwise_and(diff, sky_mask_cache), 50, 255, cv2.THRESH_BINARY)
        fg = cv2.bitwise_or(gfg, sfg)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        fg = cv2.dilate(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), iterations=1)

        send_full = force_full
        cx = cy = 0
        crop = frame
        if not send_full:
            cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            mc = [c for c in cnts if cv2.contourArea(c) > 30]
            if not mc:
                if prev_bbox is not None:
                    x0, y0, x1, y1 = prev_bbox
                    cx, cy = x0, y0
                    crop = frame[y0:y1, x0:x1]
                else:
                    send_full = True
            else:
                xs, ys, x2s, y2s = [], [], [], []
                for c in mc:
                    x, y, w, h = cv2.boundingRect(c)
                    xs.append(x); ys.append(y); x2s.append(x + w); y2s.append(y + h)
                x0, y0 = max(0, min(xs) - 20), max(0, min(ys) - 20)
                x1, y1 = min(W, max(x2s) + 20), min(H, max(y2s) + 20)
                if prev_bbox is not None:
                    px0, py0, px1, py1 = prev_bbox
                    x0 = int(0.4 * x0 + 0.6 * px0); y0 = int(0.4 * y0 + 0.6 * py0)
                    x1 = int(0.4 * x1 + 0.6 * px1); y1 = int(0.4 * y1 + 0.6 * py1)
                x0 -= x0 % 2; y0 -= y0 % 2
                x1 = min(W, max(x0 + 2, x1 + (x1 - x0) % 2))
                y1 = min(H, max(y0 + 2, y1 + (y1 - y0) % 2))
                if (x1 - x0) * (y1 - y0) > W * H * 0.75:
                    send_full = True
                else:
                    prev_bbox = (x0, y0, x1, y1)
                    cx, cy = x0, y0
                    crop = frame[y0:y1, x0:x1]

        if send_full:
            cx, cy = 0, 0
            crop = frame
            prev_bbox = None
            full_count += 1
            if cur_mdu > 0:
                mdu_sizes.append(cur_mdu)
            cur_mdu = 0

        buf = io.BytesIO()
        Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).save(buf, format="AVIF", quality=quality, speed=10)
        raw_avif = buf.getvalue()
        payload_bytes = strip_avif_header(raw_avif) + (0 if send_full else 6)
        sizes.append(payload_bytes)
        cur_mdu += payload_bytes

        dec_crop = cv2.cvtColor(np.array(Image.open(io.BytesIO(raw_avif))), cv2.COLOR_RGB2BGR)
        if send_full:
            rx_color_bg = dec_crop
        else:
            rx_color_bg = cv2.warpAffine(rx_color_bg, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
            ch, cw = dec_crop.shape[:2]
            rx_color_bg[cy : cy + ch, cx : cx + cw] = dec_crop
        rx_mock_bg = cv2.cvtColor(rx_color_bg, cv2.COLOR_BGR2GRAY)
        last_dx += ix
        last_dy += iy
        ssims.append(fast_ssim_y(curr_gray, rx_mock_bg))

    if cur_mdu > 0:
        mdu_sizes.append(cur_mdu)
    return sizes, mdu_sizes, float(np.mean(ssims)), full_count


def process_one_video(video_path: str) -> dict:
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

    with tempfile.TemporaryDirectory() as td:
        raw_y4m = os.path.join(td, "in.y4m")
        p_in = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-pix_fmt", "yuv420p", raw_y4m],
            stdin=subprocess.PIPE,
        )
        for f in frames_bgr:
            p_in.stdin.write(f.tobytes())
        p_in.stdin.close()
        p_in.wait()

        # Table 4-1 codecs
        webp_sz, webp_ssim = run_still_codec(frames_bgr, frames_gray, "WEBP", 15)
        avif_sz, avif_ssim = run_still_codec(frames_bgr, frames_gray, "AVIF", 34)
        av1_sz, av1_ssim = run_ffmpeg_codec(raw_y4m, frames_gray, "libaom-av1", 55, 30, td, "av1_g30")
        cd_sz, cd_mdu, cd_ssim, cd_full = run_custom_diff_avif(frames_bgr, frames_gray, 35, 30)

        h265_g1_sz, h265_g1_ssim = run_ffmpeg_codec(raw_y4m, frames_gray, "libx265", 26, 1, td, "h265_g1_c26")

        # Section 6.3 GOP sweep at H.265 CRF=32
        h265_gop_sweep = {}
        for g in GOPS_SWEEP:
            sz, sm = run_ffmpeg_codec(raw_y4m, frames_gray, "libx265", 32, g, td, f"h265_g{g}_c32")
            h265_gop_sweep[g] = {"sizes": sz, "ssim": sm}

    return {
        "video": os.path.basename(video_path),
        "n_frames": len(frames_bgr),
        "table41": {
            "WebP (Q=15)": {"sizes": webp_sz, "mdu": webp_sz, "ssim": webp_ssim},
            "AVIF (Q=34)": {"sizes": avif_sz, "mdu": avif_sz, "ssim": avif_ssim},
            "AV1 (GOP=30, CRF=55)": {
                "sizes": av1_sz,
                "mdu": [sum(av1_sz[k : k + 30]) for k in range(0, len(av1_sz), 30) if len(av1_sz[k : k + 30]) == 30],
                "ssim": av1_ssim,
            },
            "CustomDiffAVIF (GOP=30, Q=35)": {
                "sizes": cd_sz,
                "mdu": cd_mdu,
                "ssim": cd_ssim,
                "full_resets": cd_full,
            },
            "H.265 (GOP=1, CRF=26)": {"sizes": h265_g1_sz, "mdu": h265_g1_sz, "ssim": h265_g1_ssim},
            "H.265 (GOP=30, CRF=32)": {
                "sizes": h265_gop_sweep[30]["sizes"],
                "mdu": [
                    sum(h265_gop_sweep[30]["sizes"][k : k + 30])
                    for k in range(0, len(h265_gop_sweep[30]["sizes"]), 30)
                    if len(h265_gop_sweep[30]["sizes"][k : k + 30]) == 30
                ],
                "ssim": h265_gop_sweep[30]["ssim"],
            },
        },
        "h265_gop_sweep": h265_gop_sweep,
    }


def eval_analytical_psr(gop_sizes_list: list[list[int]], gop: int, psr: float, mean_burst_l: float) -> tuple[float, float]:
    """Compute exact survival rate and effective FPS under i.i.d. (L=1) or Gilbert (L>1) loss."""
    all_pkts = []
    cum_pkts_per_pos = [[] for _ in range(gop)]
    for sz in gop_sizes_list:
        pkts = [math.ceil((b + FRAME_AES_HDR_BYTES) / PAYLOAD_BYTES_PER_PKT) for b in sz]
        all_pkts.extend(pkts)
        for i in range(0, len(pkts), gop):
            blk = pkts[i : i + gop]
            if len(blk) < gop:
                continue
            acc = 0
            for j in range(gop):
                acc += blk[j]
                cum_pkts_per_pos[j].append(acc)

    avg_pkts = float(np.mean(all_pkts))
    tx_fps = min(SRC_FPS, CHAN_PKTS_PER_SEC / avg_pkts)

    if psr >= 1.0 - 1e-12:
        return 1.0, tx_fps

    # For stationary Gilbert chain with Good->Bad alpha and Bad->Good beta = 1/L:
    # P(all K packets in Good state) = pi_G * (1 - alpha)^(K - 1)
    # where pi_G = psr, beta = 1/L, alpha = ((1 - psr) / psr) * beta (exact for L>1; for L=1 reduces to psr^K)
    if mean_burst_l <= 1.0 + 1e-9:
        surv_per_pos = [float(np.mean([psr ** k for k in ks])) for ks in cum_pkts_per_pos]
    else:
        beta = 1.0 / mean_burst_l
        alpha = min(1.0, ((1.0 - psr) / max(psr, 1e-9)) * beta)
        stay_good = 1.0 - alpha
        surv_per_pos = [float(np.mean([psr * (stay_good ** (k - 1)) for k in ks])) for ks in cum_pkts_per_pos]

    survival = float(np.mean(surv_per_pos))
    return survival, tx_fps * survival


def eval_trace_replay(gop_sizes_list: list[list[int]], gop: int, trace: np.ndarray, n_shifts: int = 30) -> tuple[float, float]:
    """Replay circularly-shifted 11/29 Ruifang trace (0=OK, 1=LOSS) across all 50 videos."""
    trace_len = len(trace)
    # Build concatenated packet stream of one representative pass per video (all 50 videos' GOP blocks)
    all_pkts = []
    gops_pkts = []
    for sz in gop_sizes_list:
        pkts = [math.ceil((b + FRAME_AES_HDR_BYTES) / PAYLOAD_BYTES_PER_PKT) for b in sz]
        all_pkts.extend(pkts)
        for i in range(0, len(pkts), gop):
            blk = pkts[i : i + gop]
            if len(blk) == gop:
                gops_pkts.append(blk)

    avg_pkts = float(np.mean(all_pkts))
    tx_fps = min(SRC_FPS, CHAN_PKTS_PER_SEC / avg_pkts)
    # Number of packets sent per second in simulation = tx_fps * avg_pkts (<= 113 pkts/s).
    # Each frame is transmitted as consecutive slots; if TX drops excess source frames when tx_fps < 30,
    # channel slots are still occupied sequentially at 113 pkts/s when congested.
    shift_step = max(1, trace_len // n_shifts)
    surv_list = []
    for s_idx in range(n_shifts):
        t_pos = (s_idx * shift_step) % trace_len
        ok_frames = 0
        tot_frames = 0
        for blk in gops_pkts:
            chain_alive = True
            for p_cnt in blk:
                for _ in range(p_cnt):
                    if trace[t_pos] != 0:
                        chain_alive = False
                    t_pos = (t_pos + 1) % trace_len
                if chain_alive:
                    ok_frames += 1
                tot_frames += 1
        surv_list.append(ok_frames / tot_frames)
    survival = float(np.mean(surv_list))
    return survival, tx_fps * survival


def main():
    t0 = time.perf_counter()
    videos = sorted(glob.glob("UAVdataset50/*.mp4"))
    print(f"Benchmarking {len(videos)} videos from UAVdataset50 at {W}x{H}...", flush=True)
    max_workers = min(16, os.cpu_count() or 8)
    raw_cache_path = "report/uav50_raw_cache.json"
    if os.path.exists(raw_cache_path):
        print(f"Loading cached encodings from {raw_cache_path}...", flush=True)
        with open(raw_cache_path, "r", encoding="utf-8") as f:
            results = json.load(f)
        for r in results:
            r["h265_gop_sweep"] = {int(k): v for k, v in r["h265_gop_sweep"].items()}
    else:
        results = []
        with ProcessPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(process_one_video, vp) for vp in videos]
            for idx, fut in enumerate(as_completed(futs), start=1):
                results.append(fut.result())
                if idx % 10 == 0 or idx == len(videos):
                    print(f"  Completed {idx}/{len(videos)} videos ({time.perf_counter() - t0:.1f}s)", flush=True)
        results.sort(key=lambda r: r["video"])
        with open(raw_cache_path, "w", encoding="utf-8") as f:
            json.dump(results, f)
        print(f"Saved raw encoding cache to {raw_cache_path}", flush=True)

    # Aggregate Table 4-1
    table41_summary = {}
    codec_keys = list(results[0]["table41"].keys())
    print("\n=== TABLE 4-1 SUMMARY (50 videos, 29,999 frames, 480x270) ===")
    for ck in codec_keys:
        all_sz, all_mdu, all_ssim = [], [], []
        extra = {}
        for r in results:
            d = r["table41"][ck]
            all_sz.extend(d["sizes"])
            all_mdu.extend(d["mdu"])
            all_ssim.append(d["ssim"])
        avg_b = float(np.mean(all_sz))
        std_b = float(np.std(all_sz))
        mdu_b = float(np.mean(all_mdu))
        mdu_std = float(np.std(all_mdu))
        ssim_m = float(np.mean(all_ssim))
        entry = {
            "avg_bytes": avg_b,
            "std_bytes": std_b,
            "mdu_bytes": mdu_b,
            "mdu_std_bytes": mdu_std,
            "ssim": ssim_m,
        }
        if ck.startswith("CustomDiffAVIF"):
            tot_fr = sum(r["n_frames"] for r in results)
            tot_full = sum(r["table41"][ck]["full_resets"] for r in results)
            entry["full_reset_pct"] = 100.0 * tot_full / tot_fr
        table41_summary[ck] = entry
        print(f"  {ck:30s}: avg={avg_b:7.1f} B | MDU={mdu_b:8.1f} B | SSIM={ssim_m:.4f}")

    # Aggregate Section 6.3 GOP sweep
    gop_stats = {}
    for g in GOPS_SWEEP:
        sz_lists = [r["h265_gop_sweep"][g]["sizes"] for r in results]
        ssims = [r["h265_gop_sweep"][g]["ssim"] for r in results]
        all_sz = [b for sl in sz_lists for b in sl]
        all_pkts = [math.ceil((b + FRAME_AES_HDR_BYTES) / PAYLOAD_BYTES_PER_PKT) for b in all_sz]
        mdus = [
            sum(sl[k : k + g])
            for sl in sz_lists
            for k in range(0, len(sl), g)
            if len(sl[k : k + g]) == g
        ]
        gop_stats[g] = {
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
            s_i, f_i = eval_analytical_psr(sz_lists, g, psr, 1.0)
            s_g, f_g = eval_analytical_psr(sz_lists, g, psr, 4.21)
            gop_stats[g]["iid"][str(psr)] = {"survival": s_i, "eff_fps": f_i}
            gop_stats[g]["gilbert_L421"][str(psr)] = {"survival": s_g, "eff_fps": f_g}

    traces_paths = {
        "0.86km": "results/test_20261129_083055/trace_r1_s0_113pps.txt",
        "1.5km": "results/test_20261129_085313/trace_r1_s0_113pps.txt",
        "3.9km": "results/test_20261129_090802/trace_r1_s0_113pps.txt",
    }
    for tname, tpath in traces_paths.items():
        with open(tpath, "r", encoding="utf-8") as tf:
            tr = np.array([int(ch) for ch in tf.read().strip() if ch in ("0", "1")], dtype=np.int32)
        for g in GOPS_SWEEP:
            sz_lists = [r["h265_gop_sweep"][g]["sizes"] for r in results]
            s_t, f_t = eval_trace_replay(sz_lists, g, tr, n_shifts=30)
            gop_stats[g]["traces"][tname] = {"survival": s_t, "eff_fps": f_t}

    print("\n=== SECTION 6.3 GOP SWEEP (H.265 CRF=32, 480x270, 50 videos) ===")
    for g in GOPS_SWEEP:
        gs = gop_stats[g]
        t086 = gs["traces"]["0.86km"]["eff_fps"]
        t15 = gs["traces"]["1.5km"]["eff_fps"]
        t39 = gs["traces"]["3.9km"]["eff_fps"]
        g80 = gs["gilbert_L421"]["0.8"]["eff_fps"]
        i80 = gs["iid"]["0.8"]["eff_fps"]
        print(
            f"  GOP={g:2d}: avg={gs['avg_bytes']:6.1f}B ({gs['avg_pkts']:4.2f} pkt) | MDU={gs['mdu_bytes']:7.1f}B | "
            f"TXcap={gs['tx_fps_cap']:5.2f} | PSR80% i.i.d.={i80:5.2f} / Gilb={g80:5.2f} | "
            f"11/29(0.86/1.5/3.9km)={t086:5.2f}/{t15:5.2f}/{t39:5.2f}"
        )

    out_json = "report/uav50_bench_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump({"table41": table41_summary, "gop_sweep": gop_stats}, f, indent=2)
    print(f"\nSaved {out_json} in {time.perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
