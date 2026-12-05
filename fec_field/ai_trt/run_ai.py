#!/usr/bin/env python3
"""
run_ai.py — 用 GPU 跑 RIFE 與 Real-ESRGAN，結果存成 PNG 給 render_video.py 用（在 Windows + 4060 上執行）。

    python run_ai.py --video fly_2                 預設用 TensorRT（先跑 build_engines.py）
    python run_ai.py --video fly_2 --backend ort-cuda   改用 onnxruntime-gpu（沒有 TensorRT 時）

步驟：
  1. 讀 render_work\\<影片>\\decoded.npy（解碼後的 320x180 畫面）與 ai_jobs.json（要做哪些畫面）
  2. 正確性檢查：和 ai_ref.npz（ONNX CPU FP32 算的參考答案）比 PSNR；
     Real-ESRGAN < 40 dB 或 RIFE < 35 dB 就停下來（可加 --force 略過）
  3. RIFE 算出所有中間幀，再對每張要顯示的畫面做 Real-ESRGAN，存到 render_work\\<影片>\\sr_cache\\
     （已存在的 PNG 會跳過，中斷後可以直接重跑）
前後處理與 render_video.py 的 CPU 版本完全相同（RGB/255；RIFE 高度補到 192、Real-ESRGAN 補到 240，輸出再裁回）。
需要：numpy、opencv-python，以及 tensorrt + torch（CUDA）或 onnxruntime-gpu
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
WORK = os.path.normpath(os.path.join(HERE, '..', 'render_work'))
MODELS = os.path.normpath(os.path.join(HERE, '..', '..', 'models'))
ENG = os.path.join(HERE, 'engines')
TH_SR, TH_RIFE = 40.0, 35.0


# ---------------------------------------------------------------------------
# 推論後端
# ---------------------------------------------------------------------------
class TRTRunner:
    def __init__(self, path):
        import tensorrt as trt
        import torch
        if not torch.cuda.is_available():
            sys.exit('[錯誤] torch 看不到 CUDA')
        self.trt, self.torch = trt, torch
        logger = trt.Logger(trt.Logger.WARNING)
        with open(path, 'rb') as f, trt.Runtime(logger) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        if self.engine is None:
            sys.exit(f'[錯誤] 無法載入 {path}（TensorRT 版本或顯卡不同？請重跑 build_engines.py）')
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        IN = trt.TensorIOMode.INPUT
        self.inputs = [n for n in self.names if self.engine.get_tensor_mode(n) == IN]
        self.outputs = [n for n in self.names if self.engine.get_tensor_mode(n) != IN]
        self.np_dt, self.th_dt = {}, {}
        for nm, npd, thd in (('float32', np.float32, torch.float32), ('float16', np.float16, torch.float16),
                             ('int32', np.int32, torch.int32), ('int64', np.int64, torch.int64)):
            if hasattr(trt, nm):
                self.np_dt[getattr(trt, nm)] = npd
                self.th_dt[getattr(trt, nm)] = thd
        self.keep = []

    def input_names(self):
        return self.inputs

    def run(self, feeds, want):
        torch = self.torch
        self.keep = []
        for n in self.inputs:
            a = np.ascontiguousarray(np.asarray(feeds[n]).astype(self.np_dt[self.engine.get_tensor_dtype(n)]))
            eshape = tuple(self.engine.get_tensor_shape(n))
            if any(d < 0 for d in eshape):                    # 只有動態尺寸的輸入才需要設定
                self.ctx.set_input_shape(n, tuple(a.shape))
            elif tuple(a.shape) != eshape:
                raise ValueError(f'{n} 形狀 {a.shape} 與 engine {eshape} 不符')
            if self.engine.is_shape_inference_io(n):          # shape tensor 要放在主記憶體
                self.keep.append(a)
                self.ctx.set_tensor_address(n, a.ctypes.data)
            else:
                t = torch.from_numpy(a).cuda()
                self.keep.append(t)
                self.ctx.set_tensor_address(n, t.data_ptr())
        outs = {}
        for n in self.outputs:
            t = torch.empty(tuple(self.ctx.get_tensor_shape(n)), dtype=self.th_dt[self.engine.get_tensor_dtype(n)],
                            device='cuda')
            self.ctx.set_tensor_address(n, t.data_ptr())
            outs[n] = t
        if not self.ctx.execute_async_v3(stream_handle=self.stream.cuda_stream):
            raise RuntimeError('TensorRT 執行失敗')
        self.stream.synchronize()
        return [outs[n].float().cpu().numpy() for n in want]

    def output_names(self):
        return self.outputs


class ORTRunner:
    def __init__(self, path, provider):
        import onnxruntime as ort
        self.s = ort.InferenceSession(path, providers=[provider, 'CPUExecutionProvider'])
        if provider not in self.s.get_providers():
            print(f'[警告] {provider} 無法使用，實際用的是 {self.s.get_providers()}')

    def input_names(self):
        return [i.name for i in self.s.get_inputs()]

    def output_names(self):
        return [o.name for o in self.s.get_outputs()]

    def run(self, feeds, want):
        return self.s.run(want, feeds)


class AI:
    def __init__(self, backend, H, W):
        self.H, self.W = H, W
        if backend == 'trt':
            sr = sorted(f for f in os.listdir(ENG) if f.startswith('realesr_')) if os.path.isdir(ENG) else []
            rf = sorted(f for f in os.listdir(ENG) if f.startswith('rife_')) if os.path.isdir(ENG) else []
            if not sr or not rf:
                sys.exit('[錯誤] 找不到 engine，請先執行 python build_engines.py')
            # 同時有 fp16 與 fp32 時用 fp32（代表 fp16 檢查沒過、重建過）
            pick = lambda fs: next((f for f in fs if 'fp32' in f), fs[0])
            self.engines = (pick(sr), pick(rf))
            print(f'TensorRT engine：{self.engines[0]}、{self.engines[1]}')
            self.sr = TRTRunner(os.path.join(ENG, self.engines[0]))
            self.rife = TRTRunner(os.path.join(ENG, self.engines[1]))
        else:
            prov = 'CUDAExecutionProvider' if backend == 'ort-cuda' else 'CPUExecutionProvider'
            self.engines = (backend, backend)
            self.sr = ORTRunner(os.path.join(MODELS, 'realesr-general-x4v3.onnx'), prov)
            self.rife = ORTRunner(os.path.join(MODELS, 'flownet.onnx'), prov)
        self.sr_in = self.sr.input_names()[0]
        self.rife_out = '2787' if '2787' in self.rife.output_names() else None
        if self.rife_out is None:
            sys.exit(f'[錯誤] RIFE 找不到輸出 2787：{self.rife.output_names()}')
        self.rife_extra = {n: np.array(1, np.int64) for n in self.rife.input_names() if n.startswith('onnx::Cast')}

    def interp(self, a, b):
        H, W = self.H, self.W
        ph = int(math.ceil(H / 32) * 32)
        x = np.zeros((1, 6, ph, W), np.float32)
        x[0, 0:3, :H] = a[:, :, ::-1].transpose(2, 0, 1) / 255.0
        x[0, 3:6, :H] = b[:, :, ::-1].transpose(2, 0, 1) / 255.0
        x[0, :, H:] = x[0, :, H - 1:H]
        out = self.rife.run(dict(imgs=x, timestep=np.array([0.5], np.float32), **self.rife_extra), [self.rife_out])[0]
        rgb = np.clip(out[0, :, :H].transpose(1, 2, 0), 0, 1)
        return (rgb[:, :, ::-1] * 255).astype(np.uint8)

    def upscale(self, bgr):
        H, W = self.H, self.W
        x = np.zeros((1, 3, 240, 320), np.float32)
        x[0, :, :H] = bgr[:, :, ::-1].transpose(2, 0, 1) / 255.0
        x[0, :, H:] = x[0, :, H - 1:H]
        out = self.sr.run({self.sr_in: x}, [self.sr.output_names()[0]])[0]
        rgb = np.clip(out[0, :, :H * 4].transpose(1, 2, 0), 0, 1)
        return (rgb[:, :, ::-1] * 255).astype(np.uint8)


def psnr(a, b):
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float('inf') if mse == 0 else 10 * math.log10(255 ** 2 / mse)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video', required=True)
    ap.add_argument('--backend', default='trt', choices=['trt', 'ort-cuda', 'ort-cpu'])
    ap.add_argument('--force', action='store_true', help='正確性檢查沒過也繼續')
    ap.add_argument('--limit', type=int, default=0, help='只做前 N 張（測試用）')
    a = ap.parse_args()
    wd = os.path.join(WORK, a.video)
    jobs = json.load(open(os.path.join(wd, 'ai_jobs.json')))
    dec = np.load(os.path.join(wd, 'decoded.npy'))
    assert dec.shape == (jobs['frames'], jobs['height'], jobs['width'], 3)
    ai = AI(a.backend, jobs['height'], jobs['width'])

    # 正確性檢查
    ref = np.load(os.path.join(wd, 'ai_ref.npz'))
    p_sr = [psnr(ai.upscale(dec[i]), o) for i, o in zip(ref['sr_idx'], ref['sr_out'])]
    p_rf = [psnr(ai.interp(dec[p], dec[q]), o) for (p, q), o in zip(ref['rife_pairs'], ref['rife_out'])]
    print(f'正確性檢查（與 ONNX CPU FP32 比較）：Real-ESRGAN PSNR {min(p_sr):.1f} dB、RIFE PSNR {min(p_rf):.1f} dB')
    if (min(p_sr) < TH_SR or min(p_rf) < TH_RIFE) and not a.force:
        sys.exit(f'[停止] 低於門檻（Real-ESRGAN {TH_SR} dB、RIFE {TH_RIFE} dB）。'
                 f'可以改用 FP32：python build_engines.py --fp32，再重跑本程式。')

    # 速度
    t0 = time.time()
    for _ in range(5):
        ai.upscale(dec[0])
    t_sr = (time.time() - t0) / 5
    t0 = time.time()
    for _ in range(5):
        ai.interp(dec[0], dec[1])
    t_rf = (time.time() - t0) / 5
    print(f'速度：Real-ESRGAN {t_sr * 1000:.0f} ms/張、RIFE {t_rf * 1000:.0f} ms/張')

    cache = os.path.join(wd, 'sr_cache_gpu')
    os.makedirs(cache, exist_ok=True)
    mids = {}
    t0 = time.time()
    todo = [(it, nm) for it, nm in zip(jobs['sr_items'], jobs['png_names'])
            if not os.path.exists(os.path.join(cache, nm))]
    if a.limit:
        todo = todo[:a.limit]
    print(f'Real-ESRGAN：共 {len(jobs["sr_items"])} 張，這次要做 {len(todo)} 張')
    for n, (it, nm) in enumerate(todo, 1):
        if it[0] == 'dec':
            img = dec[it[1]]
        else:
            key = (it[1], it[2])
            if key not in mids:
                mids[key] = ai.interp(dec[it[1]], dec[it[2]])
            img = mids[key]
        out = ai.upscale(img)
        p = os.path.join(cache, nm)
        cv2.imwrite(p + '.tmp.png', out)
        os.replace(p + '.tmp.png', p)
        if n % 100 == 0 or n == len(todo):
            el = time.time() - t0
            print(f'  {n}/{len(todo)}，已 {el:.0f} 秒，預估剩 {el / n * (len(todo) - n):.0f} 秒', flush=True)
    missing = [nm for nm in jobs['png_names'] if not os.path.exists(os.path.join(cache, nm))]
    info = dict(video=a.video, backend=a.backend, engines=list(ai.engines), psnr_sr_min=min(p_sr),
                psnr_rife_min=min(p_rf), ms_per_sr=t_sr * 1000, ms_per_rife=t_rf * 1000,
                sr_items=len(jobs['sr_items']), rife_pairs=len(jobs['rife_pairs']), missing=len(missing),
                finished=time.strftime('%Y-%m-%d %H:%M:%S'))
    json.dump(info, open(os.path.join(wd, 'ai_done.json'), 'w'), indent=2)
    print('完成。' if not missing else f'[警告] 還有 {len(missing)} 張沒做完，請重跑。')


if __name__ == '__main__':
    main()
