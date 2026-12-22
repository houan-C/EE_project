"""Hybrid Keyframe-SR + LR-Flow -> HR-Warp TensorRT FP16 STVSR engine (480x270 -> 1920x1080, 6x RIFE).

Matches Report Section 2.4.3 & Section 3.4:
  - Real-ESRGAN (realesr-general-x4v3_480x270_fp16.engine): runs ONCE per received keyframe (480x270 -> 1920x1080).
  - RIFE FlowNet (flownet_512x320_flow_fp16.engine): predicts LR bidirectional flow & mask at 512x320
    with corrected pyramid scales [16, 8, 4, 2, 1], upsamples flow 4x + scales vectors by 4.0,
    and warps the HR keyframes on GPU via F.grid_sample for all K=5 intermediate timesteps.
  - Supports all 4 live toggle combinations (SR ON/OFF x RIFE ON/OFF) + graceful CPU bilinear fallback.
"""

from __future__ import annotations

import os
import time

import cv2
import numpy as np

from FINALE.core.protocol import ENC_H, ENC_W, OUT_H, OUT_W, RIFE_MULT

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MODELS_DIR = os.path.join(REPO_ROOT, "models")

LR_PAD_W = 512  # ceil(480 / 64) * 64
LR_PAD_H = 320  # ceil(270 / 64) * 64
TIMESTEPS_6X = [j / float(RIFE_MULT) for j in range(1, RIFE_MULT)]  # [1/6, 2/6, 3/6, 4/6, 5/6]


def _tensor_to_bgr(t) -> np.ndarray:
    """Convert GPU float tensor (1, 3, H, W) RGB [0..1] to CPU uint8 BGR without CPU cvtColor."""
    bgr_u8 = (t[0, [2, 1, 0], :, :].permute(1, 2, 0).clamp(0.0, 1.0) * 255.0).to(dtype=t.dtype).byte()
    return bgr_u8.cpu().numpy()


class HybridStvsrEngine:
    """Unified GPU Hybrid STVSR engine with clean fallback when CUDA/TensorRT is absent."""

    def __init__(
        self,
        sr_engine_path: str | None = None,
        flow_engine_path: str | None = None,
        enable_ai: bool = True,
    ):
        self.sr_available = False
        self.rife_available = False
        self.status_msg = "CPU Bilinear (AI disabled)"

        self._torch = None
        self._F = None
        self._device = None
        self._sr_ctx = None
        self._sr_stream = None
        self._sr_inp = None
        self._sr_out = None
        self._flow_ctx = None
        self._flow_stream = None
        self._flow_imgs = None
        self._flow_ts = None
        self._flow_scales = None
        self._flow_out = None
        self._mask_out = None
        self._hr_grid = None
        self._lr_grid = None

        self.last_sr_ms = 0.0
        self.last_rife_ms = 0.0

        if not enable_ai:
            return

        sr_path = sr_engine_path or os.path.join(MODELS_DIR, "realesr-general-x4v3_480x270_fp16.engine")
        flow_path = flow_engine_path or os.path.join(MODELS_DIR, "flownet_512x320_flow_fp16.engine")

        try:
            import tensorrt as trt
            import torch
            import torch.nn.functional as F
        except Exception as exc:
            self.status_msg = f"CPU fallback (TensorRT/Torch unavailable: {exc})"
            return

        if not torch.cuda.is_available():
            self.status_msg = "CPU fallback (CUDA GPU not available)"
            return

        self._torch = torch
        self._F = F
        self._device = torch.device("cuda")
        logger = trt.Logger(trt.Logger.ERROR)

        # 1. Load Real-ESRGAN 480x270 -> 1920x1080 TensorRT FP16 engine
        if os.path.exists(sr_path):
            try:
                with open(sr_path, "rb") as f, trt.Runtime(logger) as rt:
                    self._sr_engine = rt.deserialize_cuda_engine(f.read())
                if self._sr_engine is not None:
                    self._sr_ctx = self._sr_engine.create_execution_context()
                    self._sr_stream = torch.cuda.Stream()
                    self._sr_inp = torch.empty((1, 3, ENC_H, ENC_W), dtype=torch.float32, device=self._device).contiguous()
                    self._sr_out = torch.empty((1, 3, OUT_H, OUT_W), dtype=torch.float32, device=self._device).contiguous()
                    self._sr_ctx.set_input_shape(self._sr_engine.get_tensor_name(0), (1, 3, ENC_H, ENC_W))
                    self._sr_ctx.set_tensor_address(self._sr_engine.get_tensor_name(0), int(self._sr_inp.data_ptr()))
                    self._sr_ctx.set_tensor_address(self._sr_engine.get_tensor_name(1), int(self._sr_out.data_ptr()))
                    self.sr_available = True
            except Exception as exc:
                print(f"[STVSR] Real-ESRGAN engine init failed ({sr_path}): {exc}", flush=True)

        # 2. Load RIFE FlowNet 512x320 flow+mask TensorRT FP16 engine (with [16, 8, 4, 2, 1] pyramid scales)
        if os.path.exists(flow_path):
            try:
                with open(flow_path, "rb") as f, trt.Runtime(logger) as rt:
                    self._flow_engine = rt.deserialize_cuda_engine(f.read())
                if self._flow_engine is not None:
                    self._flow_ctx = self._flow_engine.create_execution_context()
                    self._flow_stream = torch.cuda.Stream()
                    self._flow_imgs = torch.empty((1, 6, LR_PAD_H, LR_PAD_W), dtype=torch.float32, device=self._device).contiguous()
                    self._flow_ts = torch.full((1,), 0.5, dtype=torch.float32, device=self._device).contiguous()
                    self._flow_scales = [torch.tensor(s, dtype=torch.int64, device=self._device) for s in (16, 8, 4, 2, 1)]
                    self._flow_ctx.set_input_shape("imgs", (1, 6, LR_PAD_H, LR_PAD_W))
                    self._flow_ctx.set_input_shape("timestep", (1,))
                    self._flow_ctx.set_tensor_address("imgs", int(self._flow_imgs.data_ptr()))
                    self._flow_ctx.set_tensor_address("timestep", int(self._flow_ts.data_ptr()))
                    for idx, t in enumerate(self._flow_scales, start=2):
                        self._flow_ctx.set_tensor_address(f"onnx::Cast_{idx}", int(t.data_ptr()))
                    self._flow_ctx.infer_shapes()

                    self._flow_out = torch.empty((1, 4, LR_PAD_H, LR_PAD_W), dtype=torch.float32, device=self._device).contiguous()
                    self._mask_out = torch.empty((1, 1, LR_PAD_H, LR_PAD_W), dtype=torch.float32, device=self._device).contiguous()
                    self._flow_ctx.set_tensor_address("onnx::Slice_2553", int(self._flow_out.data_ptr()))
                    self._flow_ctx.set_tensor_address("onnx::Sigmoid_2552", int(self._mask_out.data_ptr()))

                    # Prebuild normalized warp coordinate grids for HR (1920x1080) and LR (480x270)
                    self._hr_grid, self._hr_nx, self._hr_ny = self._make_grid(OUT_W, OUT_H)
                    self._lr_grid, self._lr_nx, self._lr_ny = self._make_grid(ENC_W, ENC_H)
                    self.rife_available = True
            except Exception as exc:
                print(f"[STVSR] RIFE FlowNet engine init failed ({flow_path}): {exc}", flush=True)

        parts = []
        if self.sr_available:
            parts.append("Real-ESRGAN FP16")
        if self.rife_available:
            parts.append("Hybrid RIFE Flow FP16 (6x)")
        self.status_msg = " + ".join(parts) if parts else "CPU Bilinear (no TRT engines found)"

    def _make_grid(self, w: int, h: int):
        torch = self._torch
        ten_h = torch.linspace(-1.0, 1.0, w, device=self._device).view(1, 1, 1, w).expand(1, 1, h, w)
        ten_v = torch.linspace(-1.0, 1.0, h, device=self._device).view(1, 1, h, 1).expand(1, 1, h, w)
        grid = torch.cat([ten_h, ten_v], dim=1)
        return grid, (w - 1.0) / 2.0, (h - 1.0) / 2.0

    def _bgr_to_gpu(self, bgr: np.ndarray):
        if bgr.shape[1] != ENC_W or bgr.shape[0] != ENC_H:
            bgr = cv2.resize(bgr, (ENC_W, ENC_H), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        t = self._torch.from_numpy(rgb).to(device=self._device, dtype=self._torch.float32)
        return (t.permute(2, 0, 1).unsqueeze(0) / 255.0).contiguous()

    def _run_sr_gpu(self, lr_t):
        torch = self._torch
        t0 = time.perf_counter()
        self._sr_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self._sr_stream):
            self._sr_inp.copy_(lr_t)
            self._sr_ctx.execute_async_v3(stream_handle=self._sr_stream.cuda_stream)
        self._sr_stream.synchronize()
        out = self._sr_out.clamp(0.0, 1.0).clone()
        dt = (time.perf_counter() - t0) * 1000.0
        self.last_sr_ms = 0.85 * self.last_sr_ms + 0.15 * dt if self.last_sr_ms else dt
        return out

    def _stage_flow_pair(self, f0_lr, f1_lr):
        self._flow_imgs[:, :3, :ENC_H, :ENC_W].copy_(f0_lr)
        self._flow_imgs[:, 3:, :ENC_H, :ENC_W].copy_(f1_lr)
        if LR_PAD_H > ENC_H:
            self._flow_imgs[:, :3, ENC_H:, :ENC_W].copy_(f0_lr[:, :, ENC_H - 1 : ENC_H, :])
            self._flow_imgs[:, 3:, ENC_H:, :ENC_W].copy_(f1_lr[:, :, ENC_H - 1 : ENC_H, :])
        if LR_PAD_W > ENC_W:
            self._flow_imgs[:, :, :, ENC_W:].copy_(self._flow_imgs[:, :, :, ENC_W - 1 : ENC_W])

    def _warp_pair_gpu(self, f0_lr, f1_lr, f0_src, f1_src, is_hr: bool, timesteps: list[float]) -> list[np.ndarray]:
        torch = self._torch
        F = self._F
        t0 = time.perf_counter()
        outs_bgr: list[np.ndarray] = []

        self._flow_stream.wait_stream(torch.cuda.current_stream())
        gpu_bgr_list = []
        with torch.cuda.stream(self._flow_stream):
            self._stage_flow_pair(f0_lr, f1_lr)
            for ts in timesteps:
                self._flow_ts.fill_(float(ts))
                self._flow_ctx.execute_async_v3(stream_handle=self._flow_stream.cuda_stream)
                fl_lr = self._flow_out[:, :, :ENC_H, :ENC_W]
                mk_lr = torch.sigmoid(self._mask_out[:, :, :ENC_H, :ENC_W])

                if is_hr:
                    fl = F.interpolate(fl_lr, size=(OUT_H, OUT_W), mode="bilinear", align_corners=False) * 4.0
                    mk = F.interpolate(mk_lr, size=(OUT_H, OUT_W), mode="bilinear", align_corners=False)
                    grid, nx, ny = self._hr_grid, self._hr_nx, self._hr_ny
                else:
                    fl, mk = fl_lr, mk_lr
                    grid, nx, ny = self._lr_grid, self._lr_nx, self._lr_ny

                g0 = torch.cat([grid[:, 0:1] + fl[:, 0:1] / nx, grid[:, 1:2] + fl[:, 1:2] / ny], dim=1).permute(0, 2, 3, 1)
                g1 = torch.cat([grid[:, 0:1] + fl[:, 2:3] / nx, grid[:, 1:2] + fl[:, 3:4] / ny], dim=1).permute(0, 2, 3, 1)

                w0 = F.grid_sample(f0_src, g0, mode="bilinear", padding_mode="border", align_corners=True)
                w1 = F.grid_sample(f1_src, g1, mode="bilinear", padding_mode="border", align_corners=True)
                blended = (w0 * mk + w1 * (1.0 - mk)).clamp(0.0, 1.0)
                bgr_u8 = (blended[0, [2, 1, 0], :, :].permute(1, 2, 0) * 255.0).byte()
                gpu_bgr_list.append(bgr_u8)
            batch_u8 = torch.stack(gpu_bgr_list, dim=0)
        self._flow_stream.synchronize()

        batch_np = batch_u8.cpu().numpy()
        for i in range(batch_np.shape[0]):
            bgr = batch_np[i]
            if not is_hr:
                bgr = cv2.resize(bgr, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)
            outs_bgr.append(bgr)

        dt = (time.perf_counter() - t0) * 1000.0
        self.last_rife_ms = 0.85 * self.last_rife_ms + 0.15 * dt if self.last_rife_ms else dt
        return outs_bgr

    def process_keyframe(
        self,
        prev_state: dict | None,
        curr_bgr_lr: np.ndarray,
        sr_on: bool,
        rife_on: bool,
        scene_diff_th: float = 55.0,
    ) -> tuple[list[tuple[np.ndarray, bool]], dict]:
        """Process a newly decoded 480x270 keyframe and return ([(bgr_1080p, is_interp), ...], next_state).

        Handles all 4 (sr_on, rife_on) modes seamlessly and maintains GPU HR cache across frames.
        """
        use_sr = sr_on and self.sr_available
        use_rife = rife_on and self.rife_available

        # CPU-only fast path when both AI modules are OFF or unavailable
        if not use_sr and not use_rife:
            out_bgr = cv2.resize(curr_bgr_lr, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)
            return [(out_bgr, False)], {"bgr_lr": curr_bgr_lr, "lr_t": None, "hr_t": None}

        curr_lr_t = self._bgr_to_gpu(curr_bgr_lr)
        curr_hr_t = self._run_sr_gpu(curr_lr_t) if use_sr else None

        outputs: list[tuple[np.ndarray, bool]] = []

        # Generate K=5 intermediate frames if we have a valid previous keyframe and scene didn't jump wildly
        if use_rife and prev_state is not None and prev_state.get("bgr_lr") is not None:
            prev_bgr = prev_state["bgr_lr"]
            if prev_bgr.shape == curr_bgr_lr.shape:
                mad = float(np.mean(cv2.absdiff(prev_bgr, curr_bgr_lr)))
                if mad < scene_diff_th:
                    prev_lr_t = prev_state.get("lr_t")
                    if prev_lr_t is None:
                        prev_lr_t = self._bgr_to_gpu(prev_bgr)
                    if use_sr:
                        prev_hr_t = prev_state.get("hr_t")
                        if prev_hr_t is None:
                            prev_hr_t = self._run_sr_gpu(prev_lr_t)
                        mids = self._warp_pair_gpu(prev_lr_t, curr_lr_t, prev_hr_t, curr_hr_t, True, TIMESTEPS_6X)
                    else:
                        mids = self._warp_pair_gpu(prev_lr_t, curr_lr_t, prev_lr_t, curr_lr_t, False, TIMESTEPS_6X)
                    for m in mids:
                        outputs.append((m, True))

        # Emit the current keyframe itself (HR if SR ON, else bilinear 1080p)
        if use_sr and curr_hr_t is not None:
            key_bgr = _tensor_to_bgr(curr_hr_t)
        else:
            key_bgr = cv2.resize(curr_bgr_lr, (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)
        outputs.append((key_bgr, False))

        next_state = {"bgr_lr": curr_bgr_lr, "lr_t": curr_lr_t, "hr_t": curr_hr_t}
        return outputs, next_state
