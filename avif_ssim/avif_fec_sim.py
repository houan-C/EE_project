#!/usr/bin/env python3
"""
avif_fec_sim.py — AVIF 動態差分（v3.1.1 Tx_AVIF_v5_Motion_Video.py / RX_AVIF_v4_RIFE_realtime.py）
放進 3.9 km（4km）實測掉包序列 + FEC，算平均 FPS 與觀看端 SSIM（不輸出影片）。

和 fec_field（H.265）相同的部分：
  通道   每秒 113 時槽，每包 payload 222 B（230 B 扣掉每包標頭），實測序列第 i 個字元 = 第 i 個時槽有沒有收到
  FEC    每個 TX 封包（一張 FULL / BBOX / 地面更新）= 一個區塊：k = ceil((AVIF bytes + 52) / 222)，加 r 個冗餘包，
         掉包數 <= r 就收到；52 B = TX 標頭 17 + 'FRIEREN' 7 + AES-GCM nonce 12 + tag 16（TX 實際送出的開銷）
  來源   29.97 fps，影片播完從頭再播，150 秒
  SSIM   320x180 編碼，quality 用 avif_ssim.py 找到的 SSIM 0.895 設定（fly_1 q6、fly_2 q21）
  觀看端 SSIM：每個 29.97 Hz 時間點，畫面縮到 640x360（INTER_AREA）vs 同一時刻的原始 640x360（ffmpeg ssim All）
  平均 FPS：150 秒內畫面換新的次數 ÷ 150

照 TX 程式（和 H.265 模擬不同，因為 TX 本身就不一樣）：
  - TX 主迴圈每個來源幀做一次判斷；SKIP 就不送
  - latest_payload_state 只有一格：writer 還沒拿走就被新的蓋掉（舊的不送）
  - writer 一拿走就進 sent_queue，下一幀 TX 用它更新 rx_mock_bg 與 last_sent_dx/dy（TX 不知道有沒有掉包）
  - FULL 只有在推入時那一格是空的，才會清掉 force_full 並重設 GMC 累積量（否則下一幀還會再送 FULL）
照 RX 程式：
  - 解碼 → GMC 平移（EMA 0.6）→ 羽化與色差補償貼回 → 縮成 320x240 → rife_input_q（上限 30）
  - RIFE 執行緒：開 RIFE 且和前一張的平均絕對差 < 60 就先插中間幀；display_q 上限 60
  - 顯示迴圈：每次取一張；超過 17 張就丟到剩 17；開 SR 就對新畫面做 4 倍放大，否則 INTER_LINEAR 放到 1280x960
  - 顯示節拍：程式是開 RIFE 24 fps、關 RIFE 15 fps；另外多算一組 29.97 fps（和 H.265 的 RX 相同）方便比較
  AI 推論時間當成 0（和 H.265 的 FEC+AI 組相同）。

用法：
  python avif_fec_sim.py sweep  --video fly_1            # r = 0..12，30 個起點的平均 FPS，找最佳 r
  python avif_fec_sim.py ssim   --video fly_1 --r 0 4    # 起點 0 秒：平均 FPS + 觀看端 SSIM（不開 AI）
  python avif_fec_sim.py aiprep --video fly_1 --r 2      # RIFE + SR：列出要做的畫面（接著在 Windows 跑 run_ai_avif.py）
  python avif_fec_sim.py aifinal --video fly_1           # 讀 GPU 結果，算平均 FPS 與觀看端 SSIM
"""
import argparse
import io
import json
import math
import os
import re
import subprocess
import sys
import time
from collections import deque

import cv2
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import avif_ssim as A  # noqa: E402

ROOT = os.path.normpath(os.path.join(HERE, '..'))
TRACE_FILE = os.path.join(ROOT, 'results', 'test_20261129_090802', 'trace_r1_s0_113pps.txt')
MODELS = os.path.join(ROOT, 'models')
PPS, PAY, OVH = 113, 222, 52
SRC = 30000 / 1001
QUALITY = {'fly_1': 6, 'fly_2': 21}
W, H = A.W, A.H
RX_W, RX_H = 320, 240
OUT_W, OUT_H = 1280, 960
SSIM_W, SSIM_H = 640, 360
RIFE_Q_MAX, DISP_Q_MAX, DISP_DRAIN = 30, 60, 17
OFFSET_STEP_S = 5
OUT = os.path.join(HERE, 'out_fec')


def load_trace():
    s = open(TRACE_FILE).read().strip()
    m = np.frombuffer(s.encode(), np.uint8) - ord('0')
    assert set(np.unique(m)) <= {0, 1}
    return m.astype(np.uint8)


def encode(crop, q):
    buf = io.BytesIO()
    Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)).save(buf, format='AVIF', quality=q, speed=10)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# TX + writer（排程不受掉包影響：沒有回傳通道）
# ---------------------------------------------------------------------------
def run_tx(frames, q, r, total_slots, keep_data=True):
    """
    回傳送出的封包列表：dict(i=來源幀號, take_t, s=起始時槽, n=時槽數, full, kind, dx, dy, x, y, bytes, data)
    以及統計（產生幾個、被蓋掉幾個、SKIP 幾個）。
    """
    nf = len(frames)
    T = total_slots / PPS
    n_ticks = int(T * SRC)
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
    pending = None
    busy_end = 0                     # writer 下一個可用時槽
    sent = []
    st = dict(produced=0, overwritten=0, skip=0)

    def writer_advance(t):
        nonlocal pending, busy_end
        if pending is None:
            return
        take_t = max(pending['push_t'], busy_end / PPS)
        if take_t > t + 1e-12:
            return
        s = max(busy_end, math.ceil(take_t * PPS - 1e-9))
        n = pending['k'] + r
        pending['take_t'], pending['s'], pending['n'] = take_t, s, n
        busy_end = s + n
        sent.append(pending)
        sent_queue.append(pending)
        pending = None

    for i in range(n_ticks):
        t = i / SRC
        frame_resized = frames[i % nf]
        writer_advance(t)
        curr_gray = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2GRAY)
        sky_cnt += 1
        if sky is None or sky_cnt >= A.SKY_UPDATE:
            sky = A.detect_sky_mask(frame_resized, new_h, new_w)
            sky_cnt = 0
        ground_mask = cv2.bitwise_not(sky)

        for p in sent_queue:
            last_dx += p['dx']
            last_dy += p['dy']
            if p['full']:
                rx_mock_bg = p['crop_gray'].copy()
            else:
                M = np.array([[1.0, 0.0, float(p['dx'])], [0.0, 1.0, float(p['dy'])]], np.float32)
                rx_mock_bg = cv2.warpAffine(rx_mock_bg, M, (new_w, new_h))
                ch, cw = p['crop_gray'].shape[:2]
                rx_mock_bg[p['y']:p['y'] + ch, p['x']:p['x'] + cw] = p['crop_gray']
        sent_queue.clear()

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
        sm_dx = sm_dx * (1 - A.FLOW_EMA) + raw_dx * A.FLOW_EMA
        sm_dy = sm_dy * (1 - A.FLOW_EMA) + raw_dy * A.FLOW_EMA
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
        if since_full >= A.SKY_REFRESH_INTERVAL:
            send_full = True
        cx = cy = 0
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
                    s_ = A.BBOX_SMOOTH
                    xa = int(px0 * (1 - s_) + xa * s_)
                    ya = int(py0 * (1 - s_) + ya * s_)
                    xb = int(px1 * (1 - s_) + xb * s_)
                    yb = int(py1 * (1 - s_) + yb * s_)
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
            st['skip'] += 1
            continue
        if send_full:
            x0, y0, x1, y1, cx, cy, kind = 0, 0, new_w, new_h, 0, 0, 'FULL'
        crop = frame_resized[y0:y1, x0:x1]
        data = encode(crop, q)
        tdx = max(-32768, min(32767, idx))
        tdy = max(-32768, min(32767, idy))
        state = dict(i=i, push_t=t, full=send_full, kind=kind, dx=tdx, dy=tdy, x=cx, y=cy, bytes=len(data),
                     k=math.ceil((len(data) + OVH) / PAY), crop_gray=cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY),
                     data=data if keep_data else None)
        st['produced'] += 1
        if pending is None:
            if send_full:
                force_full = False
                since_full = 0
                prev_bbox = None
                tot_dx = tot_dy = last_dx = last_dy = sm_dx = sm_dy = 0.0
        else:
            st['overwritten'] += 1
        pending = state
        writer_advance(t)
    for p in sent:
        p.pop('crop_gray', None)
    # 超過 150 秒才送完的不算
    sent = [p for p in sent if p['s'] + p['n'] <= total_slots]
    return sent, st


# ---------------------------------------------------------------------------
# RX
# ---------------------------------------------------------------------------
def arrivals_for(sent, mask, r):
    cs = np.concatenate(([0], np.cumsum(mask, dtype=np.int64)))
    return [p for p in sent if cs[p['s'] + p['n']] - cs[p['s']] <= r]


def display_plan(arr_t, n_ticks, disp_hz, rife_flags=None):
    """
    arr_t：每張 RX 畫面送進 rife_input_q 的時間。rife_flags[j]=True 代表第 j 張前面要插中間幀。
    回傳 ticks（每個 29.97 Hz 時間點顯示的內容：('f', j) / ('m', j) / None）與新畫面次數、各種丟棄數。
    """
    T = n_ticks / SRC
    disp_times = np.arange(0, T, 1.0 / disp_hz)
    rife_q, disp_q = [], []
    ai = 0
    cur = None
    shown = []                       # (顯示時間, 內容)
    drops = dict(rife_q=0, disp_q=0, drain=0)
    for td in disp_times:
        while ai < len(arr_t) and arr_t[ai] <= td:
            if len(rife_q) >= RIFE_Q_MAX:
                drops['rife_q'] += 1
            else:
                rife_q.append(ai)
            ai += 1
        while rife_q:
            j = rife_q.pop(0)
            if rife_flags is not None and rife_flags[j]:
                if len(disp_q) < DISP_Q_MAX:
                    disp_q.append(('m', j))
                else:
                    drops['disp_q'] += 1
            if len(disp_q) < DISP_Q_MAX:
                disp_q.append(('f', j))
            else:
                drops['disp_q'] += 1
        if disp_q:
            cur = disp_q.pop(0)
            while len(disp_q) > DISP_DRAIN:
                cur = disp_q.pop(0)
                drops['drain'] += 1
            shown.append((td, cur))
    # 對應到 29.97 Hz 的時間點
    ticks = [None] * n_ticks
    si = 0
    last = None
    for jt in range(n_ticks):
        t = jt / SRC
        while si < len(shown) and shown[si][0] <= t + 1e-9:
            last = shown[si][1]
            si += 1
        ticks[jt] = last
    return ticks, len(shown), drops


def rx_reconstruct(arr):
    """照 RX：回傳每張收到的封包重建後、縮成 320x240 的畫面（送進 rife_input_q 的那張）。"""
    bg = None
    sx = sy = 0.0
    out = []
    for p in arr:
        img = Image.open(io.BytesIO(p['data']))
        img.load()
        patch = cv2.cvtColor(np.array(img.convert('RGB')), cv2.COLOR_RGB2BGR)
        if p['full']:
            bg = patch.copy()
        else:
            if bg is None:
                out.append(None)          # RX 程式：沒有背景就丟掉，不送進佇列
                continue
            if p['dx'] != 0 or p['dy'] != 0:
                sx = sx * (1 - A.RX_SMOOTH) + float(p['dx']) * A.RX_SMOOTH
                sy = sy * (1 - A.RX_SMOOTH) + float(p['dy']) * A.RX_SMOOTH
                ax, ay = int(round(sx)), int(round(sy))
                if abs(ax) > 0 or abs(ay) > 0:
                    M = np.float32([[1, 0, ax], [0, 1, ay]])
                    bg = cv2.warpAffine(bg, M, (bg.shape[1], bg.shape[0]), borderMode=cv2.BORDER_REPLICATE)
                    sx -= ax
                    sy -= ay
            bg = A.rx_blend(bg, patch, p['x'], p['y'])
        out.append(cv2.resize(bg, (RX_W, RX_H)))
    return out


def ssim_files(disp_raw, ref_raw):
    r = subprocess.run(['ffmpeg', '-v', 'info',
                        '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{SSIM_W}x{SSIM_H}', '-i', disp_raw,
                        '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{SSIM_W}x{SSIM_H}', '-i', ref_raw,
                        '-lavfi', '[0:v]format=yuv420p[a];[1:v]format=yuv420p[b];[a][b]ssim', '-f', 'null', '-'],
                       capture_output=True)
    m = re.search(r'All:([0-9.]+)', r.stderr.decode(errors='ignore'))
    if not m:
        sys.exit('[錯誤] SSIM：' + r.stderr.decode(errors='ignore')[-1500:])
    return float(m.group(1))


def load_src640(video):
    cap = cv2.VideoCapture(os.path.join(A.VIDEO_DIR, f'{video}_640x360.mp4'))
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    return fr


def playback_stats(ticks, n_ticks):
    new = np.zeros(n_ticks, bool)
    last = None
    for j, c in enumerate(ticks):
        if c is not None and c != last:
            new[j] = True
        last = c
    return new


def freeze_stats(shown_times, T):
    """凍結：相鄰兩次換新畫面之間的時間。"""
    tt = np.concatenate(([0.0], np.asarray(shown_times, float), [T]))
    gaps = np.diff(tt)
    nsec = int(T)
    sec = np.bincount(np.minimum(np.asarray(shown_times, float).astype(int), nsec - 1), minlength=nsec)[:nsec] \
        if len(shown_times) else np.zeros(nsec, int)
    return dict(freeze_ge1s_total_s=float(gaps[gaps >= 1].sum()), freeze_longest_s=float(gaps.max()),
                seconds_fps_lt10=int((sec < 10).sum()), seconds_total=nsec)


# ---------------------------------------------------------------------------
# 指令
# ---------------------------------------------------------------------------
def cmd_sweep(video, rs):
    tr = load_trace()
    Ts = len(tr)
    frames = A.load_frames(video)
    q = QUALITY[video]
    n_ticks = int(Ts / PPS * SRC)
    offs = list(range(0, Ts // PPS, OFFSET_STEP_S))
    rows = []
    for r in rs:
        t0 = time.time()
        sent, st = run_tx(frames, q, r, Ts, keep_data=False)
        res = {}
        for hz in (SRC, 15.0):
            fps = []
            for o in offs:
                arr = arrivals_for(sent, np.roll(tr, -o * PPS), r)
                arr_t = [(p['s'] + p['n']) / PPS for p in arr]
                _, nshown, _ = display_plan(arr_t, n_ticks, hz)
                fps.append(nshown / (Ts / PPS))
            res[hz] = fps
        arr0 = arrivals_for(sent, tr, r)
        row = dict(video=video, r=r, quality=q, sent=len(sent), produced=st['produced'],
                   overwritten=st['overwritten'], skip=st['skip'],
                   mean_k=float(np.mean([p['k'] for p in sent])),
                   block_success=len(arr0) / max(1, len(sent)),
                   fps_29_mean=float(np.mean(res[SRC])), fps_29_off0=float(res[SRC][0]),
                   fps_15_mean=float(np.mean(res[15.0])), fps_15_off0=float(res[15.0][0]))
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), f'({time.time() - t0:.0f} s)', flush=True)
    os.makedirs(OUT, exist_ok=True)
    json.dump(rows, open(os.path.join(OUT, f'sweep_{video}.json'), 'w'), ensure_ascii=False, indent=1)


def cmd_eval(video, rs, ai_mode=False):
    tr = load_trace()
    Ts = len(tr)
    T = Ts / PPS
    frames = A.load_frames(video)
    src = load_src640(video)
    nf = len(src)
    q = QUALITY[video]
    n_ticks = int(T * SRC)
    os.makedirs(OUT, exist_ok=True)
    models = None
    if ai_mode:
        sys.path.insert(0, os.path.join(ROOT, 'fec_field'))
        models = CPUModels()
    results = {}
    for r in rs:
        t0 = time.time()
        sent, st = run_tx(frames, q, r, Ts)
        arr = arrivals_for(sent, tr, r)
        rx = rx_reconstruct(arr)
        keep = [(p, im) for p, im in zip(arr, rx) if im is not None]
        arr_t = [(p['s'] + p['n']) / PPS for p, _ in keep]
        imgs = [im for _, im in keep]
        variants = {}
        if not ai_mode:
            for name, hz in (('29.97fps', SRC), ('15fps_RX程式', 15.0)):
                variants[name] = (hz, None)
        else:
            flags = [False] * len(imgs)
            for j in range(1, len(imgs)):
                flags[j] = float(np.mean(cv2.absdiff(imgs[j - 1], imgs[j]))) < 60
            variants['RIFE+SR_24fps_RX程式'] = (24.0, flags)
        for name, (hz, flags) in variants.items():
            ticks, nshown, drops = display_plan(arr_t, n_ticks, hz, flags)
            # 凍結時間用 29.97 Hz 取樣的畫面序列計算
            new = playback_stats(ticks, n_ticks)
            shown_t = np.nonzero(new)[0] / SRC
            fz = freeze_stats(shown_t, T)
            cache = {}

            def disp_img(c):
                if c is None:
                    return np.zeros((SSIM_H, SSIM_W, 3), np.uint8)
                if c in cache:
                    return cache[c]
                kind, j = c
                if kind == 'f':
                    base = imgs[j]
                else:
                    base = models.interp(imgs[j - 1], imgs[j])
                big = models.upscale(base) if ai_mode else cv2.resize(base, (OUT_W, OUT_H),
                                                                       interpolation=cv2.INTER_LINEAR)
                small = cv2.resize(big, (SSIM_W, SSIM_H), interpolation=cv2.INTER_AREA)
                cache.clear()
                cache[c] = small
                return small

            # 左半：顯示畫面，右半：同一時刻的原始畫面，一起用管線送進 ffmpeg（不寫暫存檔）
            ff = subprocess.Popen(['ffmpeg', '-v', 'info', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                                   '-s', f'{2 * SSIM_W}x{SSIM_H}', '-i', 'pipe:0', '-lavfi',
                                   f'[0:v]format=yuv420p,split[x][y];[x]crop={SSIM_W}:{SSIM_H}:0:0[a];'
                                   f'[y]crop={SSIM_W}:{SSIM_H}:{SSIM_W}:0[b];[a][b]ssim', '-f', 'null', '-'],
                                  stdin=subprocess.PIPE, stderr=subprocess.PIPE)
            for jt, c in enumerate(ticks):
                ff.stdin.write(np.hstack([disp_img(c), src[jt % nf]]).tobytes())
            ff.stdin.close()
            err = ff.stderr.read().decode(errors='ignore')
            ff.wait()
            m_ = re.search(r'All:([0-9.]+)', err)
            if not m_:
                sys.exit('[錯誤] SSIM：' + err[-1500:])
            s = float(m_.group(1))
            n_mid = sum(1 for jt, c in enumerate(ticks) if new[jt] and c is not None and c[0] == 'm')
            kinds = {}
            for p in arr:
                kinds[p['kind']] = kinds.get(p['kind'], 0) + 1
            res = dict(video=video, r=r, quality=q, display=name, avg_fps=nshown / T, viewer_ssim=s,
                       shown_rife=n_mid, sent=len(sent), received=len(arr), received_kinds=kinds,
                       produced=st['produced'], overwritten=st['overwritten'], skip=st['skip'],
                       mean_k=float(np.mean([p['k'] for p in sent])), drops=drops, **fz)
            results[f'{r}_{name}'] = res
            print(json.dumps(res, ensure_ascii=False), f'({time.time() - t0:.0f} s)', flush=True)
        fn = os.path.join(OUT, f'{"ai" if ai_mode else "eval"}_{video}.json')
        old = json.load(open(fn)) if os.path.exists(fn) else {}
        old.update(results)
        json.dump(old, open(fn, 'w'), ensure_ascii=False, indent=1)


class CPUModels:
    """照 RX_AVIF_v4_RIFE_realtime.py 的 infer_rife / infer_sr（輸入 320x240），用 ONNX CPU 跑。"""

    def __init__(self):
        import onnxruntime as ort
        self.sr = ort.InferenceSession(os.path.join(MODELS, 'realesr-general-x4v3.onnx'),
                                       providers=['CPUExecutionProvider'])
        self.rife = ort.InferenceSession(os.path.join(MODELS, 'flownet.onnx'), providers=['CPUExecutionProvider'])
        self.rife_extra = {i.name: np.array(1, np.int64) for i in self.rife.get_inputs()
                           if i.name.startswith('onnx::Cast')}

    def interp(self, a, b):
        x = np.zeros((1, 6, 256, RX_W), np.float32)
        x[0, 0:3, :RX_H] = a[:, :, ::-1].transpose(2, 0, 1) / 255.0
        x[0, 3:6, :RX_H] = b[:, :, ::-1].transpose(2, 0, 1) / 255.0
        x[0, :, RX_H:] = x[0, :, RX_H - 1:RX_H]
        out = self.rife.run(['2787'], dict(imgs=x, timestep=np.array([0.5], np.float32), **self.rife_extra))[0]
        rgb = np.clip(out[0, :, :RX_H].transpose(1, 2, 0), 0, 1)
        return cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

    def upscale(self, bgr):
        x = (cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        out = self.sr.run(None, {self.sr.get_inputs()[0].name: np.ascontiguousarray(x)})[0]
        rgb = np.clip(out[0].transpose(1, 2, 0), 0, 1)
        return cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


# ---------------------------------------------------------------------------
# RIFE + SR：GPU 版（aiprep → Windows 跑 run_ai_avif.py → aifinal）
# ---------------------------------------------------------------------------
def ai_plan(video, r):
    tr = load_trace()
    Ts = len(tr)
    T = Ts / PPS
    frames = A.load_frames(video)
    sent, st = run_tx(frames, QUALITY[video], r, Ts)
    arr = arrivals_for(sent, tr, r)
    rx = rx_reconstruct(arr)
    keep = [(p, im) for p, im in zip(arr, rx) if im is not None]
    arr_t = [(p['s'] + p['n']) / PPS for p, _ in keep]
    imgs = [im for _, im in keep]
    flags = [False] + [float(np.mean(cv2.absdiff(imgs[j - 1], imgs[j]))) < 60 for j in range(1, len(imgs))]
    n_ticks = int(T * SRC)
    ticks, nshown, drops = display_plan(arr_t, n_ticks, 24.0, flags)
    kinds = {}
    for p in arr:
        kinds[p['kind']] = kinds.get(p['kind'], 0) + 1
    info = dict(video=video, r=r, quality=QUALITY[video], sent=len(sent), received=len(arr), received_kinds=kinds,
                produced=st['produced'], overwritten=st['overwritten'], skip=st['skip'],
                mean_k=float(np.mean([p['k'] for p in sent])), drops=drops, nshown=nshown, T=T,
                rife_pairs_lt60=int(sum(flags)))
    return imgs, ticks, info


def cmd_aiprep(video, r):
    imgs, ticks, info = ai_plan(video, r)
    shown = sorted(set(c for c in ticks if c is not None))
    need = sorted(set(j for k, j in shown if k == 'f') | set(j for k, j in shown if k == 'm')
                  | set(j - 1 for k, j in shown if k == 'm'))
    wd = os.path.join(HERE, 'ai_work', video)
    os.makedirs(wd, exist_ok=True)
    np.savez_compressed(os.path.join(wd, 'rx_frames.npz'), idx=np.array(need), frames=np.stack([imgs[j] for j in need]))
    json.dump(dict(info, items=[[k, int(j)] for k, j in shown], ticks=[None if c is None else [c[0], int(c[1])]
                                                                     for c in ticks]),
              open(os.path.join(wd, 'ai_plan.json'), 'w'))
    # ONNX CPU FP32 參考答案（GPU 結果要和它比 PSNR）
    M = CPUModels()
    fs = [j for k, j in shown if k == 'f'][:2]
    ms = [j for k, j in shown if k == 'm'][:2]
    np.savez_compressed(os.path.join(wd, 'ai_ref.npz'), sr_idx=np.array(fs),
                        sr_out=np.stack([M.upscale(imgs[j]) for j in fs]), rife_idx=np.array(ms),
                        rife_out=np.stack([M.interp(imgs[j - 1], imgs[j]) for j in ms]))
    print(f'{video} r={r}：要做 Real-ESRGAN {len(shown)} 張（其中 RIFE 中間幀 {sum(1 for k, _ in shown if k == "m")} 張），'
          f'RX 畫面 {len(need)} 張', flush=True)


def cmd_aifinal(video):
    wd = os.path.join(HERE, 'ai_work', video)
    P = json.load(open(os.path.join(wd, 'ai_plan.json')))
    src = load_src640(video)
    nf = len(src)
    ticks = [None if c is None else tuple(c) for c in P['ticks']]
    n_ticks = len(ticks)
    T = P['T']
    od = os.path.join(wd, 'out')
    ff = subprocess.Popen(['ffmpeg', '-v', 'info', '-f', 'rawvideo', '-pix_fmt', 'bgr24',
                           '-s', f'{2 * SSIM_W}x{SSIM_H}', '-i', 'pipe:0', '-lavfi',
                           f'[0:v]format=yuv420p,split[x][y];[x]crop={SSIM_W}:{SSIM_H}:0:0[a];'
                           f'[y]crop={SSIM_W}:{SSIM_H}:{SSIM_W}:0[b];[a][b]ssim', '-f', 'null', '-'],
                          stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    last_c, last_img = 'x', None
    for jt, c in enumerate(ticks):
        if c != last_c:
            if c is None:
                last_img = np.zeros((SSIM_H, SSIM_W, 3), np.uint8)
            else:
                last_img = cv2.imread(os.path.join(od, f'{c[0]}_{c[1]}.png'))
                if last_img is None or last_img.shape != (SSIM_H, SSIM_W, 3):
                    sys.exit(f'[錯誤] 缺少 {c[0]}_{c[1]}.png')
            last_c = c
        ff.stdin.write(np.hstack([last_img, src[jt % nf]]).tobytes())
    ff.stdin.close()
    err = ff.stderr.read().decode(errors='ignore')
    ff.wait()
    s = float(re.search(r'All:([0-9.]+)', err).group(1))
    new = playback_stats(ticks, n_ticks)
    fz = freeze_stats(np.nonzero(new)[0] / SRC, T)
    n_mid = sum(1 for jt, c in enumerate(ticks) if new[jt] and c is not None and c[0] == 'm')
    res = dict({k: v for k, v in P.items() if k not in ('items', 'ticks')}, display='RIFE+SR_24fps_RX程式',
               avg_fps=P['nshown'] / T, viewer_ssim=s, shown_rife=n_mid, **fz)
    os.makedirs(OUT, exist_ok=True)
    fn = os.path.join(OUT, f'ai_{video}.json')
    json.dump(res, open(fn, 'w'), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['sweep', 'ssim', 'aiprep', 'aifinal'])
    ap.add_argument('--video', required=True)
    ap.add_argument('--r', type=int, nargs='+', default=list(range(0, 13)))
    a = ap.parse_args()
    if a.cmd == 'sweep':
        cmd_sweep(a.video, a.r)
    elif a.cmd == 'ssim':
        cmd_eval(a.video, a.r)
    elif a.cmd == 'aiprep':
        cmd_aiprep(a.video, a.r[0])
    else:
        cmd_aifinal(a.video)


if __name__ == '__main__':
    main()
