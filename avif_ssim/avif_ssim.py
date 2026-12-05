#!/usr/bin/env python3
"""
avif_ssim.py — 找出 AVIF 動態差分（v3.1.1/Tx_AVIF_v5_Motion_Video.py）在 SSIM = 0.895 時的壓縮程度，
和 fec_field 的 H.265（make_frame_bytes.py）用同一個 SSIM 定義比較。

做法：
  1. 逐幀重現 TX 的邏輯（Sky mask、GMC 光流、差分前景、BBox / FULL / 地面更新 / SKIP 判斷、AVIF speed=10），
     不改任何門檻；只把解析度固定成 320x180（= H.265 Level 2），quality 當成要搜尋的變數。
  2. 不考慮通道：每一個 TX 產生的封包都當成立刻送達（和 codec_fec/record.py 的做法相同）。
  3. 逐幀重現 RX 的重建（AVIF 解碼、EMA 平滑的 GMC 位移、羽化 + 色差補償貼回背景）。
     TX 跳過的幀，RX 畫面維持上一張（就是使用者實際看到的）。
  4. SSIM：ffmpeg ssim 的 All 值，RX 重建畫面 vs INTER_AREA 縮到 320x180 的原始畫面，
     和 H.265 的參考畫面完全相同。
  5. quality 只能是整數，所以用二分法找出 SSIM 跨過 0.895 的兩個 quality，兩個都輸出。

和 TX 原程式不同的地方（為了公平比較）：
  - 解析度 320x180（TX Level 2 是 0.48 → 307x172）
  - 縮放用 INTER_AREA（TX 原本是 cv2.resize 預設的 bilinear），讓編碼輸入和 H.265 相同

用法：python avif_ssim.py [--videos fly_1 fly_2] [--target 0.895]
輸出（本資料夾）：avif_ssim_results.json、avif_frames_q<Q>_<video>.csv（每幀模式與大小）
"""
import argparse
import csv
import io
import json
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import deque

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO_DIR = os.path.join(HERE, '..', 'test_video', 'prep_640x360')
W, H = 320, 180
HEADER = 17                      # TX 自訂標頭 '<4sBhhHHI'

# ---- TX 參數（照抄 v3.1.1/Tx_AVIF_v5_Motion_Video.py）----
BBOX_SMOOTH = 0.4
FLOW_EMA = 0.4
SKY_UPDATE = 30
SKY_REFRESH_INTERVAL = 180
# ---- RX 參數（照抄 v3.1.1/RX_AVIF_v4_RIFE_realtime.py）----
RX_SMOOTH = 0.6


def detect_sky_mask(frame_bgr, new_h, new_w):
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    sky_color = ((s < 80) & (v > 140)).astype(np.uint8) * 255
    blue_sky = ((h > 90) & (h < 130) & (s > 30) & (v > 100)).astype(np.uint8) * 255
    sky_raw = cv2.bitwise_or(sky_color, blue_sky)
    position_weight = np.zeros((new_h, new_w), dtype=np.uint8)
    for row in range(new_h):
        if row < new_h * 0.4:
            position_weight[row, :] = 255
        elif row < new_h * 0.7:
            ratio = 1.0 - (row - new_h * 0.4) / (new_h * 0.3)
            position_weight[row, :] = int(255 * ratio)
    sky_mask = cv2.bitwise_and(sky_raw, position_weight)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
    sky_mask = cv2.morphologyEx(sky_mask, cv2.MORPH_CLOSE, kernel)
    sky_mask = cv2.morphologyEx(sky_mask, cv2.MORPH_OPEN, kernel)
    sky_mask = cv2.GaussianBlur(sky_mask, (21, 21), 0)
    _, sky_mask = cv2.threshold(sky_mask, 127, 255, cv2.THRESH_BINARY)
    return sky_mask


def load_frames(video):
    cap = cv2.VideoCapture(os.path.join(VIDEO_DIR, f'{video}_640x360.mp4'))
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA))
    cap.release()
    if not fr:
        sys.exit(f'[錯誤] 讀不到 {video}')
    return fr


def tx_decisions(frames):
    """
    TX 的模式判斷與 quality 無關（TX 的 rx_mock_bg 用的是未壓縮的灰階 crop），
    所以先跑一次，記下每一幀要送什麼：(幀號, send_full, dx, dy, crop_x, crop_y, crop_w, crop_h) 或 None（SKIP）。
    """
    new_w, new_h = W, H
    force_full = True
    since_full = 0
    prev_gray = None
    rx_mock_bg = None
    prev_bbox = None
    tot_dx = tot_dy = last_dx = last_dy = sm_dx = sm_dy = 0.0
    dxh, dyh = deque(maxlen=5), deque(maxlen=5)
    sky = None
    sky_cnt = 0
    sent_queue = []
    out = []
    for i, frame_resized in enumerate(frames):
        curr_gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)
        sky_cnt += 1
        if sky is None or sky_cnt >= SKY_UPDATE:
            sky = detect_sky_mask(frame_resized, new_h, new_w)
            sky_cnt = 0
        ground_mask = cv2.bitwise_not(sky)

        for st in sent_queue:                       # 通道無限快：上一個封包已送出
            last_dx += st['dx']
            last_dy += st['dy']
            if st['full']:
                rx_mock_bg = st['crop'].copy()
            else:
                M = np.array([[1.0, 0.0, float(st['dx'])], [0.0, 1.0, float(st['dy'])]], np.float32)
                rx_mock_bg = cv2.warpAffine(rx_mock_bg, M, (new_w, new_h))
                ch, cw = st['crop'].shape[:2]
                rx_mock_bg[st['y']:st['y'] + ch, st['x']:st['x'] + cw] = st['crop']
        sent_queue = []

        if prev_gray is None:
            prev_gray = curr_gray.copy()
            rx_mock_bg = curr_gray.copy()
            force_full = True

        raw_dx = raw_dy = 0.0
        g = cv2.bitwise_and(prev_gray, ground_mask)
        pp = cv2.goodFeaturesToTrack(g, maxCorners=150, qualityLevel=0.2, minDistance=7)
        if pp is not None and len(pp) > 4:
            cp, status, _ = cv2.calcOpticalFlowPyrLK(prev_gray, curr_gray, pp, None)
            if cp is not None:
                gp, gc = pp[status == 1], cp[status == 1]
                if len(gp) > 4:
                    m, _ = cv2.estimateAffinePartial2D(gp, gc)
                    if m is not None:
                        raw_dx, raw_dy = m[0, 2], m[1, 2]
        sm_dx = sm_dx * (1 - FLOW_EMA) + raw_dx * FLOW_EMA
        sm_dy = sm_dy * (1 - FLOW_EMA) + raw_dy * FLOW_EMA
        if abs(sm_dx) > 0.3 or abs(sm_dy) > 0.3:
            tot_dx += sm_dx
            tot_dy += sm_dy
        prev_gray = curr_gray.copy()

        dxh.append(tot_dx - last_dx)
        dyh.append(tot_dy - last_dy)
        idx = int(round(sorted(dxh)[len(dxh) // 2]))
        idy = int(round(sorted(dyh)[len(dyh) // 2]))
        M = np.array([[1.0, 0.0, float(idx)], [0.0, 1.0, float(idy)]], np.float32)
        aligned = cv2.warpAffine(rx_mock_bg, M, (new_w, new_h))
        diff = cv2.absdiff(curr_gray, aligned)
        gd = cv2.bitwise_and(diff, ground_mask)
        gstd = np.std(gd[ground_mask > 0]) if np.any(ground_mask > 0) else 10
        gth = max(8, min(25, int(gstd * 2.5 + 5)))
        _, gfg = cv2.threshold(gd, gth, 255, cv2.THRESH_BINARY)
        gfg = cv2.bitwise_and(gfg, ground_mask)
        sd = cv2.bitwise_and(diff, sky)
        _, sfg = cv2.threshold(sd, 50, 255, cv2.THRESH_BINARY)
        sfg = cv2.bitwise_and(sfg, sky)
        fg = cv2.bitwise_or(gfg, sfg)
        fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
        fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11)))
        fg = cv2.dilate(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)), iterations=1)

        send_full = force_full
        since_full += 1
        if since_full >= SKY_REFRESH_INTERVAL:
            send_full = True
        cx, cy = 0, 0
        x0, y0, x1, y1 = 0, 0, new_w, new_h
        skip = False
        kind = 'FULL'
        if not send_full:
            cnts, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            mc = [c for c in cnts if cv2.contourArea(c) > 30]
            if not mc:
                if prev_bbox is not None:
                    x0, y0, x1, y1 = prev_bbox
                    cx, cy = x0, y0
                    prev_bbox = None
                    kind = 'BBOX_LAST'
                elif since_full % 5 == 0:
                    rows = np.where(np.any(ground_mask > 0, axis=1))[0]
                    if len(rows) > 0:
                        y0, y1, x0, x1 = int(rows[0]), int(rows[-1]) + 1, 0, new_w
                        cx, cy = 0, y0
                        kind = 'GROUND'
                    else:
                        skip = True
                else:
                    skip = True
            else:
                xa, ya, xb, yb = new_w, new_h, 0, 0
                for c in mc:
                    x, y, w, h = cv2.boundingRect(c)
                    xa, ya, xb, yb = min(xa, x), min(ya, y), max(xb, x + w), max(yb, y + h)
                if prev_bbox is not None:
                    px0, py0, px1, py1 = prev_bbox
                    s = BBOX_SMOOTH
                    xa = int(px0 * (1 - s) + xa * s)
                    ya = int(py0 * (1 - s) + ya * s)
                    xb = int(px1 * (1 - s) + xb * s)
                    yb = int(py1 * (1 - s) + yb * s)
                    for c in mc:
                        bx, by, bw, bh = cv2.boundingRect(c)
                        xa, ya, xb, yb = min(xa, bx), min(ya, by), max(xb, bx + bw), max(yb, by + bh)
                if (xb - xa) * (yb - ya) > new_w * new_h * 0.75:
                    send_full = True
                else:
                    pad = 20
                    x0, y0 = max(0, xa - pad), max(0, ya - pad)
                    x1, y1 = min(new_w, xb + pad), min(new_h, yb + pad)
                    cx, cy = x0, y0
                    prev_bbox = (x0, y0, x1, y1)
                    kind = 'BBOX'
        if skip:
            out.append(None)
            continue
        if send_full:
            x0, y0, x1, y1, cx, cy, kind = 0, 0, new_w, new_h, 0, 0, 'FULL'
        tdx = max(-32768, min(32767, idx))
        tdy = max(-32768, min(32767, idy))
        crop = frame_resized[y0:y1, x0:x1]
        sent_queue.append(dict(dx=tdx, dy=tdy, crop=cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY), x=cx, y=cy, full=send_full))
        if send_full:                                # 通道一定空閒 → 走 TX 的重設分支
            force_full = False
            since_full = 0
            prev_bbox = None
            tot_dx = tot_dy = last_dx = last_dy = sm_dx = sm_dy = 0.0
        out.append(dict(kind=kind, full=send_full, dx=tdx, dy=tdy, x=cx, y=cy, rect=(x0, y0, x1, y1)))
    return out


def rx_blend(current_bg, patch, x1_, y1_):
    h_bg, w_bg = current_bg.shape[:2]
    ph, pw = patch.shape[:2]
    y1, x1 = y1_, x1_
    y2, x2 = min(y1 + ph, h_bg), min(x1 + pw, w_bg)
    if not (y2 > y1 and x2 > x1):
        return current_bg
    roi = current_bg[y1:y2, x1:x2].astype(np.float32)
    pf = patch[:y2 - y1, :x2 - x1].astype(np.float32)
    fpx = 12
    phr, pwr = y2 - y1, x2 - x1
    alpha = np.ones((phr, pwr, 1), np.float32)
    for i in range(min(fpx, phr // 2)):
        val = 0.5 * (1.0 - np.cos(np.pi * i / fpx))
        if y1 > 0:
            alpha[i, :, 0] = np.minimum(alpha[i, :, 0], val)
        if y2 < h_bg:
            alpha[-(i + 1), :, 0] = np.minimum(alpha[-(i + 1), :, 0], val)
    for i in range(min(fpx, pwr // 2)):
        val = 0.5 * (1.0 - np.cos(np.pi * i / fpx))
        if x1 > 0:
            alpha[:, i, 0] = np.minimum(alpha[:, i, 0], val)
        if x2 < w_bg:
            alpha[:, -(i + 1), 0] = np.minimum(alpha[:, -(i + 1), 0], val)
    alpha = cv2.GaussianBlur(alpha, (5, 5), 0)
    if alpha.ndim == 2:
        alpha = alpha[:, :, None]
    em = (alpha[:, :, 0] < 0.5) & (alpha[:, :, 0] > 0.01)
    if np.count_nonzero(em) > 10:
        dc = np.mean(roi[em], axis=0) - np.mean(pf[em], axis=0)
    else:
        dc = np.array(cv2.mean(roi)[:3]) - np.array(cv2.mean(pf)[:3])
    dc = np.clip(dc, -12.0, 12.0)
    pf = np.clip(pf + dc, 0, 255)
    current_bg[y1:y2, x1:x2] = (pf * alpha + roi * (1.0 - alpha)).astype(np.uint8)
    return current_bg


def run_quality(frames, dec, q):
    """依 TX 決策用 quality q 編碼，RX 重建。回傳 (每幀大小列表, 重建影片 raw bytes)。"""
    sizes = []
    recon = bytearray()
    bg = None
    sx = sy = 0.0
    for f, d in zip(frames, dec):
        if d is not None:
            x0, y0, x1, y1 = d['rect']
            crop = f[y0:y1, x0:x1]
            buf = io.BytesIO()
            Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).save(buf, format='AVIF', quality=q, speed=10)
            data = buf.getvalue()
            sizes.append(len(data))
            img = Image.open(io.BytesIO(data))
            img.load()
            patch = cv2.cvtColor(np.array(img.convert('RGB')), cv2.COLOR_RGB2BGR)
            if d['full']:
                bg = patch.copy()
            elif bg is not None:
                if d['dx'] != 0 or d['dy'] != 0:
                    sx = sx * (1 - RX_SMOOTH) + float(d['dx']) * RX_SMOOTH
                    sy = sy * (1 - RX_SMOOTH) + float(d['dy']) * RX_SMOOTH
                    ax, ay = int(round(sx)), int(round(sy))
                    if abs(ax) > 0 or abs(ay) > 0:
                        M = np.float32([[1, 0, ax], [0, 1, ay]])
                        bg = cv2.warpAffine(bg, M, (W, H), borderMode=cv2.BORDER_REPLICATE)
                        sx -= ax
                        sy -= ay
                bg = rx_blend(bg, patch, d['x'], d['y'])
        else:
            sizes.append(0)
        recon += bg.tobytes()
    return sizes, bytes(recon)


def ssim_raw(raw, ref_y4m):
    r = subprocess.run(['ffmpeg', '-v', 'info', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}',
                        '-r', '30000/1001', '-i', '-', '-i', ref_y4m,
                        '-lavfi', '[0:v]format=yuv420p[a];[a][1:v]ssim', '-f', 'null', '-'],
                       input=raw, capture_output=True)
    m = re.search(r'All:([0-9.]+)', r.stderr.decode(errors='ignore'))
    if not m:
        sys.exit('[錯誤] 算不出 SSIM：\n' + r.stderr.decode(errors='ignore')[-2000:])
    return float(m.group(1))


def make_ref(frames, td, v):
    ref = os.path.join(td, f'ref_{v}.y4m')
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}',
                    '-r', '30000/1001', '-i', '-', '-pix_fmt', 'yuv420p', ref],
                   input=np.ascontiguousarray(np.stack(frames)).tobytes(), check=True)
    return ref


def summarize(v, q, s, sizes, dec):
    n = len(sizes)
    sent = [b for b in sizes if b > 0]
    kinds = {}
    for d in dec:
        k = 'SKIP' if d is None else d['kind']
        kinds[k] = kinds.get(k, 0) + 1
    return dict(video=v, quality=q, ssim=round(s, 5), frames=n, sent_frames=len(sent),
                mean_bytes_per_source_frame=round(float(np.mean(sizes)), 1),
                mean_bytes_per_sent_frame=round(float(np.mean(sent)), 1),
                mean_bytes_per_sent_frame_with_header=round(float(np.mean(sent)) + HEADER, 1),
                bytes_per_second=round(float(np.sum(sizes)) / (n / 29.97), 1),
                modes=kinds)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--videos', nargs='+', default=['fly_1', 'fly_2'])
    ap.add_argument('--target', type=float, default=0.895)
    args = ap.parse_args()
    out_json = os.path.join(HERE, 'avif_ssim_results.json')
    results = []
    if os.path.exists(out_json):                    # 保留其他影片已經跑好的結果
        with open(out_json, encoding='utf-8') as f:
            results = [r for r in json.load(f)['results'] if r['video'] not in args.videos]
    with tempfile.TemporaryDirectory() as td:
        for v in args.videos:
            t0 = time.time()
            frames = load_frames(v)
            dec = tx_decisions(frames)
            ref = make_ref(frames, td, v)
            print(f'[{v}] {len(frames)} 幀，TX 決策完成（{time.time() - t0:.0f} s）', flush=True)
            cache = {}

            def ev(q):
                if q not in cache:
                    t1 = time.time()
                    sizes, raw = run_quality(frames, dec, q)
                    s = ssim_raw(raw, ref)
                    cache[q] = (s, sizes)
                    print(f'  q={q:3d}  SSIM {s:.4f}  平均每幀(來源) {np.mean(sizes):7.1f} B  ({time.time() - t1:.0f} s)', flush=True)
                return cache[q][0]

            lo, hi = 0, 100                         # 假設 SSIM 隨 quality 單調遞增
            if ev(hi) < args.target:
                print(f'  [!] quality 100 也到不了 {args.target}', flush=True)
                lo = hi
            elif ev(lo) >= args.target:
                hi = lo
            else:
                while hi - lo > 1:
                    mid = (lo + hi) // 2
                    if ev(mid) >= args.target:
                        hi = mid
                    else:
                        lo = mid
            for q in sorted({lo, hi}):
                s, sizes = cache[q]
                results.append(summarize(v, q, s, sizes, dec))
                with open(os.path.join(HERE, f'avif_frames_q{q}_{v}.csv'), 'w', newline='') as f:
                    w = csv.writer(f)
                    w.writerow(['frame', 'mode', 'bytes', 'crop_w', 'crop_h'])
                    for i, (d, b) in enumerate(zip(dec, sizes)):
                        if d is None:
                            w.writerow([i, 'SKIP', 0, 0, 0])
                        else:
                            x0, y0, x1, y1 = d['rect']
                            w.writerow([i, d['kind'], b, x1 - x0, y1 - y0])
            results.append(dict(video=v, sweep={str(k): round(c[0], 5) for k, c in sorted(cache.items())}))
            with open(os.path.join(HERE, 'avif_ssim_results.json'), 'w', encoding='utf-8') as f:
                json.dump(dict(target=args.target, resolution=f'{W}x{H}', speed=10,
                               ssim_definition='ffmpeg ssim All，RX 重建畫面 vs INTER_AREA 縮放後的原始畫面（同 H.265）',
                               results=results), f, ensure_ascii=False, indent=2)
            print(f'[{v}] 完成（{time.time() - t0:.0f} s）', flush=True)


if __name__ == '__main__':
    main()
