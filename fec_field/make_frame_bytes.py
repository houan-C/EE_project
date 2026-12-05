#!/usr/bin/env python3
"""
make_frame_bytes.py — 產生「固定 SSIM」的 H.265 每幀大小，給 fec_field_sim.py 用。

和 TX 程式（v4.0.0/TX_H265_CPU.py）一致的部分：
    - 640x360 來源 → cv2.resize(..., INTER_AREA) 縮到 Level 2 的 320x180
    - libx265、preset ultrafast、tune zerolatency、CRF、yuv420p
另外加上：
    - info=0：關掉 x265 每個關鍵幀都會寫入的編碼器資訊 SEI（約 2.3 KB，解碼用不到）
    - keyint = min-keyint = GOP（1 或 2）、bframes=0
    - 調整 CRF（可為小數），讓整支影片的平均 SSIM 落在目標值 ±TOL 內

SSIM：ffmpeg ssim 濾鏡的 All 值（Y/U/V 加權平均），解碼後的 320x180 對照縮放後的 320x180 原始畫面。

用法：
    python make_frame_bytes.py                 搜尋 CRF 並輸出（約數分鐘）
    python make_frame_bytes.py --target 0.895  指定目標 SSIM（預設 0.895）
輸出（與本程式同一資料夾）：
    frame_bytes_ssim<目標>.csv   video, gop, frame, type(I/P), bytes
    encode_settings.json        每組 (影片, GOP) 用的 CRF、實際 SSIM、平均每幀大小
需要：ffmpeg（含 libx265）、ffprobe、opencv-python、numpy
"""
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import tempfile

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
VIDEO_DIR = os.path.join(HERE, '..', 'test_video', 'prep_640x360')
VIDEOS = ['fly_1', 'fly_2']
GOPS = [1, 2]
W, H = 320, 180          # Level 2 = 640x360 × 0.5
TOL = 0.002


def make_reference(video, tmpdir):
    """照 TX 的方式縮放，存成 y4m（同時是編碼輸入與 SSIM 參考）。"""
    src = os.path.join(VIDEO_DIR, f'{video}_640x360.mp4')
    cap = cv2.VideoCapture(src)
    frames = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        frames.append(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA))
    cap.release()
    if not frames:
        sys.exit(f"[錯誤] 讀不到影片：{src}")
    raw = np.ascontiguousarray(np.stack(frames)).tobytes()
    ref = os.path.join(tmpdir, f'ref_{video}.y4m')
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{W}x{H}',
                    '-r', '30000/1001', '-i', '-', '-pix_fmt', 'yuv420p', ref], input=raw, check=True)
    return ref, len(frames)


def encode(ref, gop, crf, out):
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', ref, '-c:v', 'libx265', '-preset', 'ultrafast',
                    '-tune', 'zerolatency', '-crf', f'{crf:.2f}', '-x265-params',
                    f'keyint={gop}:min-keyint={gop}:bframes=0:scenecut=0:info=0:log-level=error', out], check=True)


def ssim(enc, ref):
    r = subprocess.run(['ffmpeg', '-v', 'info', '-i', enc, '-i', ref, '-lavfi', '[0:v][1:v]ssim', '-f', 'null', '-'],
                       capture_output=True, text=True)
    m = re.search(r'All:([0-9.]+)', r.stderr)
    if not m:
        sys.exit("[錯誤] 算不出 SSIM：\n" + r.stderr[-2000:])
    return float(m.group(1))


def frame_sizes(enc):
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'packet=size,flags',
                        '-of', 'csv=p=0', enc], capture_output=True, text=True, check=True)
    rows = [l.split(',') for l in r.stdout.split()]
    return [int(x[0]) for x in rows], ['I' if 'K' in x[1] else 'P' for x in rows]


def search(ref, gop, target, tmpdir, tag):
    """SSIM 隨 CRF 單調遞減，用二分搜尋找最接近 target 的 CRF（0.01 精度）。"""
    out = os.path.join(tmpdir, f'{tag}.hevc')
    lo, hi = 10.0, 51.0
    best = None
    for _ in range(14):
        mid = round((lo + hi) / 2, 2)
        encode(ref, gop, mid, out)
        s = ssim(out, ref)
        if best is None or abs(s - target) < abs(best[1] - target):
            best = (mid, s)
        if abs(s - target) < TOL / 4:
            break
        if s > target:
            lo = mid
        else:
            hi = mid
        if hi - lo < 0.01:
            break
    encode(ref, gop, best[0], out)
    s = ssim(out, ref)
    return best[0], s, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--target', type=float, default=0.895)
    args = ap.parse_args()
    tag = f"{args.target:.3f}".replace('0.', '')
    rows, settings = [], []
    with tempfile.TemporaryDirectory() as td:
        for v in VIDEOS:
            ref, n = make_reference(v, td)
            for g in GOPS:
                crf, s, enc = search(ref, g, args.target, td, f'{v}_g{g}')
                sizes, types = frame_sizes(enc)
                if len(sizes) != n:
                    sys.exit(f"[錯誤] {v} GOP{g}：幀數 {len(sizes)} != 來源 {n}")
                exp = ['I' if i % g == 0 else 'P' for i in range(n)]
                if types != exp:
                    sys.exit(f"[錯誤] {v} GOP{g}：I/P 排列不是固定 GOP（可能有 scenecut）")
                ok = abs(s - args.target) <= TOL
                settings.append(dict(video=v, gop=g, crf=crf, ssim=round(s, 5), within_tol=ok, frames=n,
                                     mean_bytes=round(float(np.mean(sizes)), 1),
                                     mean_I=round(float(np.mean([b for b, t in zip(sizes, types) if t == 'I'])), 1),
                                     mean_P=(round(float(np.mean([b for b, t in zip(sizes, types) if t == 'P'])), 1)
                                             if g > 1 else None)))
                print(f"{v} GOP{g}: CRF {crf:.2f} → SSIM {s:.4f}{'' if ok else '  [!] 超出容許範圍'}，"
                      f"平均每幀 {np.mean(sizes):.0f} B", flush=True)
                rows += [[v, g, i, t, b] for i, (b, t) in enumerate(zip(sizes, types))]
    out_csv = os.path.join(HERE, f'frame_bytes_ssim{tag}.csv')
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['video', 'gop', 'frame', 'type', 'bytes'])
        w.writerows(rows)
    with open(os.path.join(HERE, 'encode_settings.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(target_ssim=args.target, tolerance=TOL, resolution=f'{W}x{H}', preset='ultrafast',
                       tune='zerolatency', x265_params='keyint=GOP:min-keyint=GOP:bframes=0:scenecut=0:info=0',
                       ssim_definition='ffmpeg ssim All，解碼畫面 vs INTER_AREA 縮放後的原始畫面',
                       results=settings), f, ensure_ascii=False, indent=2)
    print(f"輸出：{out_csv}")


if __name__ == '__main__':
    main()
