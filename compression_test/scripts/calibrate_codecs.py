import collections
import io
import os
import subprocess
import tempfile
import cv2
import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity as calc_ssim

SAMPLE_VIDEOS = [
    "UAVdataset50/01.mp4",
    "UAVdataset50/10.mp4",
    "UAVdataset50/20.mp4",
    "UAVdataset50/30.mp4",
    "UAVdataset50/40.mp4",
]
W, H = 480, 270


def fast_ssim_y(img1: np.ndarray, img2: np.ndarray) -> float:
    """Exact match to skimage.metrics.structural_similarity(img1, img2, data_range=255) (win_size=7 box)."""
    # skimage defaults: win_size=7, uniform box filter, K1=0.01, K2=0.03, crop=3
    I1 = img1.astype(np.float64)
    I2 = img2.astype(np.float64)
    C1 = (0.01 * 255.0) ** 2
    C2 = (0.03 * 255.0) ** 2
    mu1 = cv2.boxFilter(I1, -1, (7, 7), borderType=cv2.BORDER_REFLECT)
    mu2 = cv2.boxFilter(I2, -1, (7, 7), borderType=cv2.BORDER_REFLECT)
    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2
    # skimage uses sample variance correction N/(N-1) if use_sample_covariance=True (49/48)
    cov_norm = 49.0 / 48.0
    sigma1_sq = (cv2.boxFilter(I1 * I1, -1, (7, 7), borderType=cv2.BORDER_REFLECT) - mu1_sq) * cov_norm
    sigma2_sq = (cv2.boxFilter(I2 * I2, -1, (7, 7), borderType=cv2.BORDER_REFLECT) - mu2_sq) * cov_norm
    sigma12 = (cv2.boxFilter(I1 * I2, -1, (7, 7), borderType=cv2.BORDER_REFLECT) - mu1_mu2) * cov_norm
    num = (2.0 * mu1_mu2 + C1) * (2.0 * sigma12 + C2)
    den = (mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2)
    smap = num / den
    return float(smap[3:-3, 3:-3].mean())


def load_resized_frames(path: str) -> list[np.ndarray]:
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ret, f = cap.read()
        if not ret:
            break
        frames.append(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA))
    cap.release()
    return frames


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


def bench_ffmpeg_codec(frames: list[np.ndarray], codec: str, crf: int, gop: int):
    with tempfile.TemporaryDirectory() as td:
        raw_y4m = os.path.join(td, "in.y4m")
        ext = "mp4" if codec == "libx265" else "ivf"
        enc_path = os.path.join(td, f"out.{ext}")
        dec_raw = os.path.join(td, "dec.yuv")

        p_in = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
             "-s", f"{W}x{H}", "-r", "30", "-i", "-", "-pix_fmt", "yuv420p", raw_y4m],
            stdin=subprocess.PIPE,
        )
        for f in frames:
            p_in.stdin.write(f.tobytes())
        p_in.stdin.close()
        p_in.wait()

        if codec == "libx265":
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error", "-i", raw_y4m,
                "-c:v", "libx265", "-preset", "ultrafast", "-tune", "zerolatency",
                "-crf", str(crf), "-g", str(gop),
                "-x265-params", f"keyint={gop}:min-keyint={gop}:scenecut=0:bframes=0:info=0:repeat-headers=0",
                enc_path,
            ]
        else:
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error", "-i", raw_y4m,
                "-c:v", "libaom-av1", "-usage", "realtime", "-cpu-used", "8",
                "-lag-in-frames", "0", "-crf", str(crf), "-b:v", "0",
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
        for idx, orig in enumerate(frames):
            dec_y = np.frombuffer(raw_bytes[idx * frame_bytes : idx * frame_bytes + y_size], dtype=np.uint8).reshape((H, W))
            orig_y = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)
            ssims.append(fast_ssim_y(orig_y, dec_y))
        return sizes, float(np.mean(ssims))


def bench_still_codec(frames: list[np.ndarray], fmt: str, quality: int, step: int = 10):
    sizes, ssims = [], []
    for f in frames[::step]:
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
        orig_y = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        ssims.append(fast_ssim_y(orig_y, dec_y))
    return float(np.mean(sizes)), float(np.mean(ssims))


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


def bench_custom_diff_avif(frames: list[np.ndarray], quality: int, gop: int = 30, ground_thresh_min: int = 15):
    prev_gray = rx_mock_bg = rx_color_bg = prev_bbox = sky_mask_cache = None
    total_dx = total_dy = last_dx = last_dy = smooth_dx = smooth_dy = 0.0
    dx_hist = collections.deque(maxlen=5)
    dy_hist = collections.deque(maxlen=5)
    sizes, ssims, mdu_sizes = [], [], []
    cur_mdu = 0

    for idx, frame in enumerate(frames):
        curr_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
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
        gth = max(ground_thresh_min, min(35, int(nstd * 3.5 + 8)))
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
    return float(np.mean(sizes)), float(np.mean(mdu_sizes)), float(np.mean(ssims))


def main():
    all_frames = [load_resized_frames(p) for p in SAMPLE_VIDEOS]
    # Quick check fast_ssim_y vs skimage
    g0 = cv2.cvtColor(all_frames[0][0], cv2.COLOR_BGR2GRAY)
    g1 = cv2.GaussianBlur(g0, (5, 5), 1.0)
    print(f"SSIM sanity check: skimage={calc_ssim(g0, g1, data_range=255):.6f}, fast={fast_ssim_y(g0, g1):.6f}")

    for crf in (26, 27, 28):
        szs, ssims = [], []
        for fs in all_frames:
            s, sm = bench_ffmpeg_codec(fs, "libx265", crf, 1)
            szs.extend(s); ssims.append(sm)
        print(f"  H.265 GOP=1 CRF={crf}: avg_B={np.mean(szs):.1f}, SSIM={np.mean(ssims):.4f}")

    for crf in (50, 52, 54, 56):
        szs, ssims, mdus = [], [], []
        for fs in all_frames:
            s, sm = bench_ffmpeg_codec(fs, "libaom-av1", crf, 30)
            szs.extend(s); ssims.append(sm)
            for k in range(0, len(s), 30):
                mdus.append(sum(s[k : k + 30]))
        print(f"  AV1 GOP=30 CRF={crf}: avg_B={np.mean(szs):.1f}, MDU_B={np.mean(mdus):.1f}, SSIM={np.mean(ssims):.4f}")

    for q in (16, 18, 20, 22):
        res_w = [bench_still_codec(fs, "WEBP", q) for fs in all_frames]
        print(f"  WebP Q={q}: avg_B={np.mean([r[0] for r in res_w]):.1f}, SSIM={np.mean([r[1] for r in res_w]):.4f}")

    for q in (30, 32, 34):
        res_a = [bench_still_codec(fs, "AVIF", q) for fs in all_frames]
        print(f"  AVIF Q={q}: avg_B={np.mean([r[0] for r in res_a]):.1f}, SSIM={np.mean([r[1] for r in res_a]):.4f}")

    for q in (40, 60, 80, 95):
        res_c = [bench_custom_diff_avif(fs, q, gop=30) for fs in all_frames]
        print(f"  CustomDiffAVIF Q={q}: avg_B={np.mean([r[0] for r in res_c]):.1f}, MDU_B={np.mean([r[1] for r in res_c]):.1f}, SSIM={np.mean([r[2] for r in res_c]):.4f}")


if __name__ == "__main__":
    main()
