#!/usr/bin/env python3
"""
ai_models.py — RX 端的 RIFE 補幀與 Real-ESRGAN 4 倍超解析（GPU）

推論方式沿用 fec_field/ai_trt/run_ai.py（報告 6.5 節的模擬就是用它跑的，並與 ONNX CPU FP32 結果核對過）：
  - 輸入 RGB / 255，NCHW float32
  - 畫面是 320×180（16:9）。模型輸入的高度不足時「下方補邊（重複最後一列）、輸出再裁掉」，不拉伸畫面
      RIFE：模型是固定尺寸就補到模型的高度（例如 v4.0.1 的 flownet.engine 是 256），
            動態尺寸就補到 32 的倍數（180 → 192，與模擬相同）
      Real-ESRGAN：模型是固定尺寸就補到模型的高度（例如 240），動態尺寸也補到 240（與模擬相同）
      模型寬度必須是 320（TX 編碼寬度）
  - RIFE timestep = 0.5，取輸出 '2787'；onnx::Cast_* 輸入都給 1（與 v4.0.1 RX 相同）

後端：
  trt       TensorRT engine（需要 tensorrt + torch CUDA）
  ort-cuda  onnxruntime-gpu 跑 ONNX
  ort-cpu   onnxruntime 跑 ONNX（很慢，只用來測試）
engine 綁定 TensorRT 版本與顯卡，換電腦要重建（可用 fec_field/ai_trt/build_engines.py）。
"""
import math
import os

import numpy as np

RIFE_OUT = '2787'


class TRTRunner:
    def __init__(self, path):
        import tensorrt as trt
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('torch 看不到 CUDA')
        self.trt, self.torch = trt, torch
        logger = trt.Logger(trt.Logger.WARNING)
        with open(path, 'rb') as f, trt.Runtime(logger) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        if self.engine is None:
            raise RuntimeError(f'無法載入 {path}（TensorRT 版本或顯卡不同？請重建 engine）')
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        IN = trt.TensorIOMode.INPUT
        self.inputs = [n for n in names if self.engine.get_tensor_mode(n) == IN]
        self.outputs = [n for n in names if self.engine.get_tensor_mode(n) != IN]
        self.np_dt, self.th_dt = {}, {}
        for nm, npd, thd in (('float32', np.float32, torch.float32), ('float16', np.float16, torch.float16),
                             ('int32', np.int32, torch.int32), ('int64', np.int64, torch.int64)):
            if hasattr(trt, nm):
                self.np_dt[getattr(trt, nm)] = npd
                self.th_dt[getattr(trt, nm)] = thd
        self.keep = []

    def input_names(self):
        return self.inputs

    def output_names(self):
        return self.outputs

    def input_shape(self, name):
        """回傳輸入形狀；動態的維度為 None。"""
        return tuple(None if d < 0 else int(d) for d in self.engine.get_tensor_shape(name))

    def run(self, feeds, want):
        torch = self.torch
        self.keep = []
        for n in self.inputs:
            a = np.ascontiguousarray(np.asarray(feeds[n]).astype(self.np_dt[self.engine.get_tensor_dtype(n)]))
            eshape = tuple(self.engine.get_tensor_shape(n))
            if any(d < 0 for d in eshape):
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


class ORTRunner:
    def __init__(self, path, provider):
        import onnxruntime as ort
        provs = [provider] if provider == 'CPUExecutionProvider' else [provider, 'CPUExecutionProvider']
        self.s = ort.InferenceSession(path, providers=provs)
        if provider not in self.s.get_providers():
            print(f'[警告] {provider} 無法使用，實際用的是 {self.s.get_providers()}')

    def input_names(self):
        return [i.name for i in self.s.get_inputs()]

    def output_names(self):
        return [o.name for o in self.s.get_outputs()]

    def input_shape(self, name):
        sh = next(i.shape for i in self.s.get_inputs() if i.name == name)
        return tuple(d if isinstance(d, int) else None for d in sh)

    def run(self, feeds, want):
        return self.s.run(want, feeds)


def _runner(path, backend):
    if backend == 'trt':
        return TRTRunner(path)
    return ORTRunner(path, 'CUDAExecutionProvider' if backend == 'ort-cuda' else 'CPUExecutionProvider')


def _pad_h(shape, h, w, default_h, label):
    """由模型輸入形狀決定補邊後的高度；寬度必須等於畫面寬度。"""
    mh, mw = shape[2], shape[3]
    if mw is not None and mw != w:
        raise ValueError(f'{label} 模型寬度 {mw} 與畫面寬度 {w} 不同')
    ph = mh if mh is not None else default_h
    if ph < h:
        raise ValueError(f'{label} 模型高度 {ph} 小於畫面高度 {h}')
    return ph


class RIFE:
    def __init__(self, path, backend):
        self.m = _runner(path, backend)
        if RIFE_OUT not in self.m.output_names():
            raise ValueError(f'RIFE 模型找不到輸出 {RIFE_OUT}：{self.m.output_names()}')
        self.shape = self.m.input_shape('imgs')
        self.extra = {n: np.array(1, np.int64) for n in self.m.input_names() if n.startswith('onnx::Cast')}
        self.ts = np.array([0.5], np.float32)

    def interp(self, a, b):
        h, w = a.shape[:2]
        ph = _pad_h(self.shape, h, w, int(math.ceil(h / 32) * 32), 'RIFE')
        x = np.zeros((1, 6, ph, w), np.float32)
        x[0, 0:3, :h] = a[:, :, ::-1].transpose(2, 0, 1) / 255.0
        x[0, 3:6, :h] = b[:, :, ::-1].transpose(2, 0, 1) / 255.0
        x[0, :, h:] = x[0, :, h - 1:h]
        out = self.m.run(dict(imgs=x, timestep=self.ts, **self.extra), [RIFE_OUT])[0]
        rgb = np.clip(out[0, :, :h, :w].transpose(1, 2, 0), 0, 1)
        return np.ascontiguousarray((rgb[:, :, ::-1] * 255).astype(np.uint8))


class SR:
    def __init__(self, path, backend):
        self.m = _runner(path, backend)
        self.inp = self.m.input_names()[0]
        self.out = self.m.output_names()[0]
        self.shape = self.m.input_shape(self.inp)

    def upscale(self, bgr):
        h, w = bgr.shape[:2]
        ph = _pad_h(self.shape, h, w, max(240, h), 'Real-ESRGAN')
        x = np.zeros((1, 3, ph, w), np.float32)
        x[0, :, :h] = bgr[:, :, ::-1].transpose(2, 0, 1) / 255.0
        x[0, :, h:] = x[0, :, h - 1:h]
        out = self.m.run({self.inp: x}, [self.out])[0]
        rgb = np.clip(out[0, :, :h * 4, :w * 4].transpose(1, 2, 0), 0, 1)
        return np.ascontiguousarray((rgb[:, :, ::-1] * 255).astype(np.uint8))


def find_model(explicit, here, patterns):
    """沒有指定路徑時，在程式資料夾找第一個符合的檔案（patterns：(前綴, 副檔名) 依序比對）。"""
    if explicit:
        return explicit if os.path.exists(explicit) else None
    files = sorted(os.listdir(here))
    for pre, ext in patterns:
        for f in files:
            if f.lower().startswith(pre) and f.lower().endswith(ext):
                return os.path.join(here, f)
    return None
