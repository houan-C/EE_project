#!/usr/bin/env python3
"""
run_ai_avif.py — AVIF 動態差分的 RIFE + Real-ESRGAN（在 Windows + RTX 4060 上執行）。

    python run_ai_avif.py --video fly_1
    python run_ai_avif.py --video fly_2

前處理與 RX_AVIF_v4_RIFE_realtime.py 相同：
  RIFE   輸入兩張 320x240，高度補到 256（重複最後一列），timestep 0.5，取輸出 2787，裁回 240
  SR     輸入 320x240 → 1280x960
每張要顯示的畫面做完 SR 後，縮成 640x360（INTER_AREA，和算觀看端 SSIM 的方式相同）存成 PNG：
  ai_work\\<影片>\\out\\f_<j>.png（收到的畫面）、m_<j>.png（第 j-1 與第 j 張之間的 RIFE 中間幀）
已存在的 PNG 會跳過，中斷後直接重跑即可。

需要的 engine：
  Real-ESRGAN：沿用 fec_field\\ai_trt\\engines\\realesr_320x240_*.engine
  RIFE：這裡的輸入高度是 256（之前是 192），第一次執行會自動建 avif_ssim\\engines\\rife_320x256_fp16.engine
需要：numpy、opencv-python、tensorrt、torch（CUDA）
"""
import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
AI_TRT = os.path.normpath(os.path.join(HERE, '..', 'fec_field', 'ai_trt'))
sys.path.insert(0, AI_TRT)
import build_engines as BE  # noqa: E402
from run_ai import TRTRunner, psnr  # noqa: E402

ENG = os.path.join(HERE, 'engines')
RX_W, RX_H, PAD_H = 320, 240, 256
OUT_W, OUT_H = 640, 360
TH_SR, TH_RIFE = 40.0, 35.0


def engines(fp32):
    import tensorrt as trt
    tag = 'fp32' if fp32 else 'fp16'
    sr_dir = os.path.join(AI_TRT, 'engines')
    sr = os.path.join(sr_dir, f'realesr_320x240_{tag}.engine')
    if not os.path.exists(sr):
        BE.ENG = sr_dir
        print('[Real-ESRGAN] 建置 engine…')
        BE.build(trt, 'realesr', not fp32)
    rf = os.path.join(ENG, f'rife_320x256_{tag}.engine')
    if not os.path.exists(rf):
        BE.ENG = ENG
        BE.SPECS['rife'] = dict(onnx='flownet.onnx', shapes={'imgs': (1, 6, PAD_H, RX_W), 'timestep': (1,)},
                                tag='320x256')
        print('[RIFE] 建置 320x256 engine（第一次要幾分鐘）…')
        BE.build(trt, 'rife', not fp32)
    return sr, rf


class Models:
    def __init__(self, fp32):
        sr, rf = engines(fp32)
        print(f'engine：{os.path.basename(sr)}、{os.path.basename(rf)}')
        self.names = (os.path.basename(sr), os.path.basename(rf))
        self.sr = TRTRunner(sr)
        self.rife = TRTRunner(rf)
        self.sr_in = self.sr.input_names()[0]
        if '2787' not in self.rife.output_names():
            sys.exit(f'[錯誤] RIFE 找不到輸出 2787：{self.rife.output_names()}')
        self.rife_extra = {n: np.array(1, np.int64) for n in self.rife.input_names() if n.startswith('onnx::Cast')}

    def interp(self, a, b):
        x = np.zeros((1, 6, PAD_H, RX_W), np.float32)
        x[0, 0:3, :RX_H] = a[:, :, ::-1].transpose(2, 0, 1) / 255.0
        x[0, 3:6, :RX_H] = b[:, :, ::-1].transpose(2, 0, 1) / 255.0
        x[0, :, RX_H:] = x[0, :, RX_H - 1:RX_H]
        out = self.rife.run(dict(imgs=x, timestep=np.array([0.5], np.float32), **self.rife_extra), ['2787'])[0]
        rgb = np.clip(out[0, :, :RX_H].transpose(1, 2, 0), 0, 1)
        return cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)

    def upscale(self, bgr):
        x = (cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0).transpose(2, 0, 1)[None]
        out = self.sr.run({self.sr_in: np.ascontiguousarray(x)}, [self.sr.output_names()[0]])[0]
        rgb = np.clip(out[0].transpose(1, 2, 0), 0, 1)
        return cv2.cvtColor((rgb * 255).astype(np.uint8), cv2.COLOR_RGB2BGR)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True)
    ap.add_argument('--fp32', action='store_true', help='FP16 檢查沒過時改用 FP32')
    ap.add_argument('--force', action='store_true')
    a = ap.parse_args()
    wd = os.path.join(HERE, 'ai_work', a.video)
    plan = json.load(open(os.path.join(wd, 'ai_plan.json')))
    z = np.load(os.path.join(wd, 'rx_frames.npz'))
    imgs = dict(zip(z['idx'].tolist(), z['frames']))
    M = Models(a.fp32)

    ref = np.load(os.path.join(wd, 'ai_ref.npz'))
    p_sr = [psnr(M.upscale(imgs[int(j)]), o) for j, o in zip(ref['sr_idx'], ref['sr_out'])]
    p_rf = [psnr(M.interp(imgs[int(j) - 1], imgs[int(j)]), o) for j, o in zip(ref['rife_idx'], ref['rife_out'])]
    print(f'正確性檢查（與 ONNX CPU FP32 比較）：Real-ESRGAN PSNR {min(p_sr):.1f} dB、RIFE PSNR {min(p_rf):.1f} dB')
    if (min(p_sr) < TH_SR or min(p_rf) < TH_RIFE) and not a.force:
        sys.exit('[停止] 低於門檻，請加 --fp32 重跑')

    od = os.path.join(wd, 'out')
    os.makedirs(od, exist_ok=True)
    todo = [(k, j) for k, j in plan['items'] if not os.path.exists(os.path.join(od, f'{k}_{j}.png'))]
    print(f'{a.video}：共 {len(plan["items"])} 張，這次要做 {len(todo)} 張')
    t0 = time.time()
    for n, (k, j) in enumerate(todo, 1):
        base = imgs[j] if k == 'f' else M.interp(imgs[j - 1], imgs[j])
        out = cv2.resize(M.upscale(base), (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
        p = os.path.join(od, f'{k}_{j}.png')
        cv2.imwrite(p + '.tmp.png', out)
        os.replace(p + '.tmp.png', p)
        if n % 200 == 0 or n == len(todo):
            el = time.time() - t0
            print(f'  {n}/{len(todo)}，已 {el:.0f} 秒，預估剩 {el / n * (len(todo) - n):.0f} 秒', flush=True)
    missing = [1 for k, j in plan['items'] if not os.path.exists(os.path.join(od, f'{k}_{j}.png'))]
    json.dump(dict(video=a.video, engines=list(M.names), psnr_sr_min=min(p_sr), psnr_rife_min=min(p_rf),
                   items=len(plan['items']), missing=len(missing), finished=time.strftime('%Y-%m-%d %H:%M:%S')),
              open(os.path.join(wd, 'ai_done.json'), 'w'), indent=2)
    print('完成。' if not missing else f'[警告] 還有 {len(missing)} 張沒做完，請重跑。')


if __name__ == '__main__':
    main()
