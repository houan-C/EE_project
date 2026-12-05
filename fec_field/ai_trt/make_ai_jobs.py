#!/usr/bin/env python3
"""
make_ai_jobs.py — 從 render_work/<影片>/plan_fec_ai.json 列出要做 RIFE 與 Real-ESRGAN 的畫面，
並用 ONNX（CPU）算幾張參考答案，讓 run_ai.py 檢查 GPU（TensorRT）結果是否正確。

輸出：render_work/<影片>/ai_jobs.json、render_work/<影片>/ai_ref.npz
用法：python make_ai_jobs.py --video fly_2
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..'))
import render_video as RV  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True)
    a = ap.parse_args()
    wd = os.path.join(RV.WORK, a.video)
    P = json.load(open(os.path.join(wd, 'plan_fec_ai.json')))
    dec = np.load(os.path.join(wd, 'decoded.npy'))
    nf = len(dec)
    C = P['contents']
    shown = sorted(set(t for t in P['ticks'] if t >= 0))
    sr, rife = set(), set()
    for cid in shown:
        c = C[cid]
        if c[0] == 'dec':
            sr.add(('dec', c[1] % nf))
        else:
            pair = (c[1] % nf, c[2] % nf)
            rife.add(pair)
            sr.add(('mid',) + pair)
    sr = sorted(sr, key=lambda x: (x[0], x[1:]))
    rife = sorted(rife)
    jobs = dict(video=a.video, frames=nf, height=RV.H, width=RV.W, out_height=RV.OUT_H, out_width=RV.OUT_W,
                rife_pairs=[list(p) for p in rife],
                sr_items=[[x[0]] + [int(v) for v in x[1:]] for x in sr],
                png_names=[RV_name(x) for x in sr])
    json.dump(jobs, open(os.path.join(wd, 'ai_jobs.json'), 'w'))
    # 參考答案（ONNX CPU，FP32）
    M = RV.Models()
    ref_sr_idx = [0, nf // 2, nf - 1]
    ref_pairs = rife[:3]
    ref = dict(sr_idx=np.array(ref_sr_idx), sr_out=np.stack([M.upscale(dec[i]) for i in ref_sr_idx]),
               rife_pairs=np.array(ref_pairs), rife_out=np.stack([M.interp(dec[p], dec[q]) for p, q in ref_pairs]))
    np.savez_compressed(os.path.join(wd, 'ai_ref.npz'), **ref)
    print(f'{a.video}：RIFE {len(rife)} 對、Real-ESRGAN {len(sr)} 張；參考答案 {len(ref_sr_idx)} + {len(ref_pairs)} 張')


def RV_name(x):
    return f'dec_{x[1]}.png' if x[0] == 'dec' else f'mid_{x[1]}_{x[2]}.png'


if __name__ == '__main__':
    main()
