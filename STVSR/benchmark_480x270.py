"""Full RTX 2060 TensorRT FP16 STVSR benchmark at 1920x1080/4 = 480x270 -> 1920x1080 on UAVdataset50 (GOP=3, CRF=36).

Replaces all 320x180 experiments with 480x270 standard across:
  1. Pyramid scale binding fix verification ([16, 8, 4, 2, 1] vs [1, 1, 1, 1, 1]) at 480x270
  2. Single-module baseline: Real-ESRGAN (480x270->1920x1080) & RIFE (5->30 fps) vs Bilinear 4x
  3. RIFE K-scaling (K=1..5) comparing LR 480x270 (pad 512x320) vs HR 1920x1080 (pad 1920x1088)
  4. Three-way pipeline GPU speed (SR->RIFE vs RIFE->SR vs Hybrid) at K=1..5 (300 frames)
  5. End-to-End 5 FPS -> 30 FPS (K=5) real-time latency breakdown
  6. Stride holdout quality (PSNR, SSIM, Sharpness) across 5 diverse UAVdataset50 clips
"""

import gc
import json
import os
import subprocess
import tempfile
import time

import cv2
import numpy as np
import tensorrt as trt
import torch
import torch.nn.functional as F

from STVSR.benchmark_sr_rife import bgr_to_gpu_tensor, load_frames_bgr
from STVSR.setup_trt import MODELS_DIR

LR_W, LR_H = 480, 270
LR_PAD_W, LR_PAD_H = 512, 320
HR_W, HR_H = 1920, 1080
HR_PAD_W, HR_PAD_H = 1920, 1088
EVAL_CLIPS = [
    "UAVdataset50/01.mp4",
    "UAVdataset50/10.mp4",
    "UAVdataset50/20.mp4",
    "UAVdataset50/30.mp4",
    "UAVdataset50/40.mp4",
]


class TrtSRGeneric:
    """TensorRT FP16 wrapper for Real-ESRGAN (480x270 -> 1920x1080)."""

    def __init__(self, engine_path: str, w: int, h: int, device: torch.device):
        self.w, self.h, self.device = w, h, device
        logger = trt.Logger(trt.Logger.ERROR)
        with open(engine_path, "rb") as f, trt.Runtime(logger) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.inp = torch.empty((1, 3, h, w), dtype=torch.float32, device=device).contiguous()
        self.out = torch.empty((1, 3, h * 4, w * 4), dtype=torch.float32, device=device).contiguous()
        self.ctx.set_input_shape(self.engine.get_tensor_name(0), (1, 3, h, w))
        self.ctx.set_tensor_address(self.engine.get_tensor_name(0), int(self.inp.data_ptr()))
        self.ctx.set_tensor_address(self.engine.get_tensor_name(1), int(self.out.data_ptr()))

    def infer_gpu(self, lr_rgb: torch.Tensor) -> torch.Tensor:
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            self.inp.copy_(lr_rgb)
            self.ctx.execute_async_v3(stream_handle=self.stream.cuda_stream)
        self.stream.synchronize()
        return self.out.clamp(0.0, 1.0).clone()


class TrtRifePad:
    """TensorRT FP16 RIFE supporting both height and width mod-64 padding."""

    def __init__(self, engine_path: str, w: int, h: int, pad_w: int, pad_h: int, device: torch.device, flow_only: bool = False):
        self.w, self.h, self.pad_w, self.pad_h, self.device = w, h, pad_w, pad_h, device
        self.flow_only = flow_only
        logger = trt.Logger(trt.Logger.ERROR)
        with open(engine_path, "rb") as f, trt.Runtime(logger) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.imgs = torch.empty((1, 6, pad_h, pad_w), dtype=torch.float32, device=device).contiguous()
        self.timestep = torch.full((1,), 0.5, dtype=torch.float32, device=device).contiguous()
        self.scales = [torch.tensor(s, dtype=torch.int64, device=device) for s in (16, 8, 4, 2, 1)]
        self.wrong_scales = [torch.tensor(1, dtype=torch.int64, device=device) for _ in range(5)]

        self.ctx.set_input_shape("imgs", (1, 6, pad_h, pad_w))
        self.ctx.set_input_shape("timestep", (1,))
        self.ctx.set_tensor_address("imgs", int(self.imgs.data_ptr()))
        self.ctx.set_tensor_address("timestep", int(self.timestep.data_ptr()))
        self.set_scales(use_correct=True)
        self.ctx.infer_shapes()

        if flow_only:
            self.flow = torch.empty((1, 4, pad_h, pad_w), dtype=torch.float32, device=device).contiguous()
            self.mask_logits = torch.empty((1, 1, pad_h, pad_w), dtype=torch.float32, device=device).contiguous()
            self.ctx.set_tensor_address("onnx::Slice_2553", int(self.flow.data_ptr()))
            self.ctx.set_tensor_address("onnx::Sigmoid_2552", int(self.mask_logits.data_ptr()))
            hr_h, hr_w = h * 4, w * 4
            self.hr_h, self.hr_w = hr_h, hr_w
            ten_h = torch.linspace(-1.0, 1.0, hr_w, device=device).view(1, 1, 1, hr_w).expand(1, 1, hr_h, hr_w)
            ten_v = torch.linspace(-1.0, 1.0, hr_h, device=device).view(1, 1, hr_h, 1).expand(1, 1, hr_h, hr_w)
            self.hr_grid = torch.cat([ten_h, ten_v], dim=1)
            self.norm_x = (hr_w - 1.0) / 2.0
            self.norm_y = (hr_h - 1.0) / 2.0
        else:
            self.out = torch.empty((1, 3, pad_h, pad_w), dtype=torch.float32, device=device).contiguous()
            self.ctx.set_tensor_address("2787", int(self.out.data_ptr()))

    def set_scales(self, use_correct: bool = True):
        sc = self.scales if use_correct else self.wrong_scales
        for idx, t in enumerate(sc, start=2):
            self.ctx.set_tensor_address(f"onnx::Cast_{idx}", int(t.data_ptr()))

    def stage_pair(self, f0: torch.Tensor, f1: torch.Tensor):
        self.imgs[:, :3, : self.h, : self.w].copy_(f0)
        self.imgs[:, 3:, : self.h, : self.w].copy_(f1)
        if self.pad_h > self.h:
            self.imgs[:, :3, self.h :, : self.w].copy_(f0[:, :, self.h - 1 : self.h, :])
            self.imgs[:, 3:, self.h :, : self.w].copy_(f1[:, :, self.h - 1 : self.h, :])
        if self.pad_w > self.w:
            self.imgs[:, :, :, self.w :].copy_(self.imgs[:, :, :, self.w - 1 : self.w])

    def infer_multi_gpu(self, f0: torch.Tensor, f1: torch.Tensor, timesteps: list[float]) -> list[torch.Tensor]:
        self.stream.wait_stream(torch.cuda.current_stream())
        outs = []
        with torch.cuda.stream(self.stream):
            self.stage_pair(f0, f1)
            for ts in timesteps:
                self.timestep.fill_(float(ts))
                self.ctx.execute_async_v3(stream_handle=self.stream.cuda_stream)
                outs.append(self.out[:, :, : self.h, : self.w].clamp(0.0, 1.0).clone())
        self.stream.synchronize()
        return outs

    def infer_flow_and_warp_hr(self, f0_lr, f1_lr, f0_hr, f1_hr, timesteps: list[float]):
        self.stream.wait_stream(torch.cuda.current_stream())
        outs = []
        flow_s = 0.0
        warp_s = 0.0
        with torch.cuda.stream(self.stream):
            self.stage_pair(f0_lr, f1_lr)
            for ts in timesteps:
                t0 = time.perf_counter()
                self.timestep.fill_(float(ts))
                self.ctx.execute_async_v3(stream_handle=self.stream.cuda_stream)
                self.stream.synchronize()
                t1 = time.perf_counter()
                flow_s += t1 - t0

                fl_lr = self.flow[:, :, : self.h, : self.w]
                mk_lr = torch.sigmoid(self.mask_logits[:, :, : self.h, : self.w])
                fl_hr = F.interpolate(fl_lr, size=(self.hr_h, self.hr_w), mode="bilinear", align_corners=False) * 4.0
                mk_hr = F.interpolate(mk_lr, size=(self.hr_h, self.hr_w), mode="bilinear", align_corners=False)

                g0 = torch.cat(
                    [self.hr_grid[:, 0:1] + fl_hr[:, 0:1] / self.norm_x, self.hr_grid[:, 1:2] + fl_hr[:, 1:2] / self.norm_y],
                    dim=1,
                ).permute(0, 2, 3, 1)
                g1 = torch.cat(
                    [self.hr_grid[:, 0:1] + fl_hr[:, 2:3] / self.norm_x, self.hr_grid[:, 1:2] + fl_hr[:, 3:4] / self.norm_y],
                    dim=1,
                ).permute(0, 2, 3, 1)

                w0 = F.grid_sample(f0_hr, g0, mode="bilinear", padding_mode="border", align_corners=True)
                w1 = F.grid_sample(f1_hr, g1, mode="bilinear", padding_mode="border", align_corners=True)
                out = (w0 * mk_hr + w1 * (1.0 - mk_hr)).clamp(0.0, 1.0)
                self.stream.synchronize()
                t2 = time.perf_counter()
                warp_s += t2 - t1
                outs.append(out)
        return outs, flow_s, warp_s


def make_lr_h265_and_hr_frames(src_mp4: str, td: str, max_frames: int = 300) -> tuple[list[np.ndarray], list[np.ndarray], str]:
    """Extract 1920x1080 GT BGR frames and encode 480x270 H.265 Balanced (GOP=3, CRF=36, info=0) clip."""
    hr_frames = load_frames_bgr(src_mp4, max_frames=max_frames)
    lr_mp4 = os.path.join(td, os.path.basename(src_mp4).replace(".mp4", "_480x270_g3_crf36.mp4"))
    subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error", "-i", src_mp4, "-frames:v", str(len(hr_frames)),
            "-vf", f"scale={LR_W}:{LR_H}:flags=area", "-pix_fmt", "yuv420p",
            "-c:v", "libx265", "-preset", "ultrafast", "-tune", "zerolatency", "-crf", "36",
            "-g", "3", "-x265-params", "keyint=3:min-keyint=3:scenecut=0:bframes=0:info=0",
            lr_mp4,
        ],
        check=True,
    )
    lr_frames = load_frames_bgr(lr_mp4, max_frames=max_frames)
    return hr_frames, lr_frames, lr_mp4


def laplacian_var(rgb_u8: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def metrics_pair(pred_t: torch.Tensor, ref_bgr: np.ndarray) -> tuple[float, float, float]:
    """Exact GPU PSNR + 7x7 uniform-window RGB SSIM (matching skimage default) + Laplacian sharpness."""
    pred_u8_t = (pred_t.clamp(0.0, 1.0) * 255.0).round()
    pred_u8_np = pred_u8_t.squeeze(0).permute(1, 2, 0).to(torch.uint8).cpu().numpy()

    ref_rgb = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2RGB)
    ref_t = torch.from_numpy(ref_rgb).to(device=pred_t.device, dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)

    mse = F.mse_loss(pred_u8_t, ref_t).item()
    ps = 100.0 if mse < 1e-12 else float(10.0 * np.log10((255.0 ** 2) / mse))

    # Match skimage.metrics.structural_similarity(win_size=7, gaussian_weights=False, channel_axis=2)
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    mu_x = F.avg_pool2d(pred_u8_t, 7, stride=1)
    mu_y = F.avg_pool2d(ref_t, 7, stride=1)
    mu_x2 = mu_x * mu_x
    mu_y2 = mu_y * mu_y
    mu_xy = mu_x * mu_y
    N = 49.0
    corr_norm = N / (N - 1.0)
    sig_x2 = (F.avg_pool2d(pred_u8_t * pred_u8_t, 7, stride=1) - mu_x2) * corr_norm
    sig_y2 = (F.avg_pool2d(ref_t * ref_t, 7, stride=1) - mu_y2) * corr_norm
    sig_xy = (F.avg_pool2d(pred_u8_t * ref_t, 7, stride=1) - mu_xy) * corr_norm
    ssim_map = ((2.0 * mu_xy + c1) * (2.0 * sig_xy + c2)) / ((mu_x2 + mu_y2 + c1) * (sig_x2 + sig_y2 + c2))
    ss = float(ssim_map.mean().item())

    sh = laplacian_var(pred_u8_np)
    return ps, ss, sh


def main():
    t0_all = time.perf_counter()
    device = torch.device("cuda")
    sr_eng = os.path.join(MODELS_DIR, "realesr-general-x4v3_480x270_fp16.engine")
    rife_lr_eng = os.path.join(MODELS_DIR, "flownet_512x320_fp16.engine")
    rife_flow_eng = os.path.join(MODELS_DIR, "flownet_512x320_flow_fp16.engine")
    rife_hr_eng = os.path.join(MODELS_DIR, "flownet_1920x1088_fp16.engine")

    with tempfile.TemporaryDirectory() as td:
        clip_data = []
        for cp in EVAL_CLIPS:
            hr_f, lr_f, lr_mp4 = make_lr_h265_and_hr_frames(cp, td, max_frames=300)
            clip_data.append((cp, hr_f, lr_f, lr_mp4))
            print(f"Prepared {cp}: {len(lr_f)} frames ({LR_W}x{LR_H} -> {HR_W}x{HR_H})", flush=True)

        # Measure decode timing on clip 0
        t_dec0 = time.perf_counter()
        _ = load_frames_bgr(clip_data[0][3], max_frames=300)
        dec_300_ms = (time.perf_counter() - t_dec0) * 1000.0

        # ------------------------------------------------------------------
        # Stage 1: Load SR + LR RIFE + LR Flow (fits easily in 6 GB VRAM)
        # ------------------------------------------------------------------
        sr = TrtSRGeneric(sr_eng, LR_W, LR_H, device)
        rife_lr = TrtRifePad(rife_lr_eng, LR_W, LR_H, LR_PAD_W, LR_PAD_H, device, flow_only=False)
        rife_flow = TrtRifePad(rife_flow_eng, LR_W, LR_H, LR_PAD_W, LR_PAD_H, device, flow_only=True)

        # Warmup
        lr0_g = [bgr_to_gpu_tensor(f, device) for f in clip_data[0][2]]
        w_hr = sr.infer_gpu(lr0_g[0])
        _ = rife_lr.infer_multi_gpu(lr0_g[0], lr0_g[1], [0.5])
        _ = rife_flow.infer_flow_and_warp_hr(lr0_g[0], lr0_g[1], w_hr, w_hr, [0.5])
        torch.cuda.synchronize()

        # 1) Pyramid scale binding check at 480x270 (first 60 pairs across all 5 clips -> 150 pairs)
        p_wrong, s_wrong, p_right, s_right = [], [], [], []
        for _, _, lr_f, _ in clip_data:
            for i in range(0, min(60, len(lr_f) - 2), 2):
                f0 = bgr_to_gpu_tensor(lr_f[i], device)
                f2 = bgr_to_gpu_tensor(lr_f[i + 2], device)
                gt1 = lr_f[i + 1]
                rife_lr.set_scales(use_correct=False)
                out_w = rife_lr.infer_multi_gpu(f0, f2, [0.5])[0]
                rife_lr.set_scales(use_correct=True)
                out_r = rife_lr.infer_multi_gpu(f0, f2, [0.5])[0]
                pw, sw, _ = metrics_pair(out_w, gt1)
                pr, sr_v, _ = metrics_pair(out_r, gt1)
                p_wrong.append(pw); s_wrong.append(sw)
                p_right.append(pr); s_right.append(sr_v)
        scale_fix = {
            "wrong_psnr": float(np.mean(p_wrong)), "wrong_ssim": float(np.mean(s_wrong)),
            "right_psnr": float(np.mean(p_right)), "right_ssim": float(np.mean(s_right)),
        }
        print(f"\n[Scale Fix 480x270] Wrong PSNR={scale_fix['wrong_psnr']:.3f} SSIM={scale_fix['wrong_ssim']:.4f} -> Fixed PSNR={scale_fix['right_psnr']:.3f} SSIM={scale_fix['right_ssim']:.4f}", flush=True)

        # 2) Single-frame Real-ESRGAN (480x270->1920x1080) vs Bilinear 4x on 5 clips (every 10th frame = 150 frames)
        b_ps, b_ss, b_sh, sr_ps, sr_ss, sr_sh = [], [], [], [], [], []
        for _, hr_f, lr_f, _ in clip_data:
            for i in range(0, min(300, len(lr_f)), 10):
                up_bi = cv2.resize(lr_f[i], (HR_W, HR_H), interpolation=cv2.INTER_LINEAR)
                up_bi_t = bgr_to_gpu_tensor(up_bi, device)
                up_sr_t = sr.infer_gpu(bgr_to_gpu_tensor(lr_f[i], device))
                ps0, ss0, sh0 = metrics_pair(up_bi_t, hr_f[i])
                ps1, ss1, sh1 = metrics_pair(up_sr_t, hr_f[i])
                b_ps.append(ps0); b_ss.append(ss0); b_sh.append(sh0)
                sr_ps.append(ps1); sr_ss.append(ss1); sr_sh.append(sh1)
        single_sr_eval = {
            "bilinear": {"psnr": float(np.mean(b_ps)), "ssim": float(np.mean(b_ss)), "sharp": float(np.mean(b_sh))},
            "realesrgan": {"psnr": float(np.mean(sr_ps)), "ssim": float(np.mean(sr_ss)), "sharp": float(np.mean(sr_sh))},
        }
        print(f"[Single SR 480x270->1080p] Bilinear SSIM={single_sr_eval['bilinear']['ssim']:.4f} Sharp={single_sr_eval['bilinear']['sharp']:.1f} | SR SSIM={single_sr_eval['realesrgan']['ssim']:.4f} Sharp={single_sr_eval['realesrgan']['sharp']:.1f} (PSNR {single_sr_eval['realesrgan']['psnr']:.2f})", flush=True)

        # 3) Standalone LR RIFE K=1..5 (299 pairs, 480x270 pad 512x320)
        k_list = [1, 2, 3, 4, 5]
        rife_lr_scale = {}
        for k in k_list:
            ts = [j / (k + 1) for j in range(1, k + 1)]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for i in range(len(lr0_g) - 1):
                _ = rife_lr.infer_multi_gpu(lr0_g[i], lr0_g[i + 1], ts)
            torch.cuda.synchronize()
            ms = (time.perf_counter() - t0) * 1000.0
            rife_lr_scale[k] = {"total_ms": ms, "per_pair_ms": ms / (len(lr0_g) - 1)}
            print(f"  [RIFE LR 512x320 K={k}] total={ms:.2f} ms ({rife_lr_scale[k]['per_pair_ms']:.3f} ms/pair)", flush=True)

        # 4) RIFE -> SR and Hybrid GPU AI speed (300 frames, K=1..5)
        rife_sr_speed, hybrid_speed = {}, {}
        for k in k_list:
            ts = [j / (k + 1) for j in range(1, k + 1)]
            # RIFE -> SR
            rife_s, sr_s = 0.0, 0.0
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            _ = sr.infer_gpu(lr0_g[0])
            sr_s += time.perf_counter() - t0
            for i in range(len(lr0_g) - 1):
                ta = time.perf_counter()
                mids = rife_lr.infer_multi_gpu(lr0_g[i], lr0_g[i + 1], ts)
                tb = time.perf_counter()
                rife_s += tb - ta
                for m in mids:
                    _ = sr.infer_gpu(m)
                _ = sr.infer_gpu(lr0_g[i + 1])
                tc = time.perf_counter()
                sr_s += tc - tb
            tot = (time.perf_counter() - t0) * 1000.0
            rife_sr_speed[k] = {"total_ms": tot, "rife_ms": rife_s * 1000.0, "sr_ms": sr_s * 1000.0}

            # Hybrid
            sr_s, fl_s, wp_s = 0.0, 0.0, 0.0
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            prev_hr = sr.infer_gpu(lr0_g[0])
            sr_s += time.perf_counter() - t0
            for i in range(len(lr0_g) - 1):
                ta = time.perf_counter()
                cur_hr = sr.infer_gpu(lr0_g[i + 1])
                sr_s += time.perf_counter() - ta
                _, fs, ws = rife_flow.infer_flow_and_warp_hr(lr0_g[i], lr0_g[i + 1], prev_hr, cur_hr, ts)
                fl_s += fs; wp_s += ws
                prev_hr = cur_hr
            tot_h = (time.perf_counter() - t0) * 1000.0
            n_out = len(lr0_g) + (len(lr0_g) - 1) * k
            hybrid_speed[k] = {
                "total_ms": tot_h, "sr_ms": sr_s * 1000.0, "flow_ms": fl_s * 1000.0, "warp_ms": wp_s * 1000.0,
                "per_in_ms": tot_h / len(lr0_g), "out_fps": n_out / (tot_h / 1000.0),
                "speedup_vs_rifesr": rife_sr_speed[k]["total_ms"] / tot_h,
            }
            print(f"  [Pipeline K={k}] RIFE->SR={rife_sr_speed[k]['total_ms']:.1f} ms | Hybrid={tot_h:.1f} ms ({hybrid_speed[k]['speedup_vs_rifesr']:.3f}x)", flush=True)

        # 5) End-to-End 5 FPS -> 30 FPS (K=5, 300 keyframes -> 1795 output frames) H2D + AI + D2H timing
        def e2e_k5(mode: str) -> dict:
            ts = [j / 6.0 for j in range(1, 6)]
            h2d_s = sr_s = rife_s = warp_s = d2h_s = 0.0
            lr_raw = clip_data[0][2]
            t0_e = time.perf_counter()
            ta = time.perf_counter()
            prev_lr = bgr_to_gpu_tensor(lr_raw[0], device)
            torch.cuda.synchronize()
            h2d_s += time.perf_counter() - ta
            tb = time.perf_counter()
            prev_hr = sr.infer_gpu(prev_lr)
            sr_s += time.perf_counter() - tb
            tc = time.perf_counter()
            _ = (prev_hr.squeeze(0).permute(1, 2, 0).clamp(0, 1) * 255.0).to(torch.uint8).cpu().numpy()
            d2h_s += time.perf_counter() - tc
            for f_bgr in lr_raw[1:]:
                t1 = time.perf_counter()
                cur_lr = bgr_to_gpu_tensor(f_bgr, device)
                torch.cuda.synchronize()
                t2 = time.perf_counter()
                h2d_s += t2 - t1
                if mode == "rife_sr":
                    mids = rife_lr.infer_multi_gpu(prev_lr, cur_lr, ts)
                    t3 = time.perf_counter()
                    rife_s += t3 - t2
                    hr_outs = [sr.infer_gpu(m) for m in mids] + [sr.infer_gpu(cur_lr)]
                    t4 = time.perf_counter()
                    sr_s += t4 - t3
                else:
                    cur_hr = sr.infer_gpu(cur_lr)
                    t3 = time.perf_counter()
                    sr_s += t3 - t2
                    mids_hr, fs, ws = rife_flow.infer_flow_and_warp_hr(prev_lr, cur_lr, prev_hr, cur_hr, ts)
                    rife_s += fs; warp_s += ws
                    hr_outs = mids_hr + [cur_hr]
                    prev_hr = cur_hr
                    t4 = time.perf_counter()
                t5 = time.perf_counter()
                for ho in hr_outs:
                    _ = (ho.squeeze(0).permute(1, 2, 0).clamp(0, 1) * 255.0).to(torch.uint8).cpu().numpy()
                d2h_s += time.perf_counter() - t5
                prev_lr = cur_lr
            wall_ms = (time.perf_counter() - t0_e) * 1000.0 + dec_300_ms
            n_in = len(lr_raw)
            n_out = n_in + (n_in - 1) * 5
            return {
                "decode_per_in_ms": dec_300_ms / n_in,
                "h2d_per_in_ms": h2d_s * 1000.0 / n_in,
                "rife_or_flow_per_in_ms": rife_s * 1000.0 / n_in,
                "sr_per_in_ms": sr_s * 1000.0 / n_in,
                "warp_per_in_ms": warp_s * 1000.0 / n_in,
                "d2h_per_in_ms": d2h_s * 1000.0 / n_in,
                "e2e_per_in_ms": wall_ms / n_in,
                "e2e_per_out_ms": wall_ms / n_out,
                "realtime_mult_5to30": 200.0 / (wall_ms / n_in),
            }

        e2e_results = {"rife_sr": e2e_k5("rife_sr"), "hybrid": e2e_k5("hybrid")}
        print(f"[E2E 5->30 K=5] RIFE->SR={e2e_results['rife_sr']['e2e_per_in_ms']:.2f} ms/in ({e2e_results['rife_sr']['e2e_per_out_ms']:.2f} ms/out) | Hybrid={e2e_results['hybrid']['e2e_per_in_ms']:.2f} ms/in ({e2e_results['hybrid']['e2e_per_out_ms']:.2f} ms/out)", flush=True)

        # 6) Holdout Quality (K in {1, 2, 4, 5}) for RIFE->SR and Hybrid across 5 clips (first 120 frames/clip)
        q_res = {k: {"rife_sr": [], "hybrid": [], "sr_rife": []} for k in (1, 2, 4, 5)}
        for cp, hr_f, lr_f, _ in clip_data:
            n_q = min(120, len(lr_f))
            lr_g = [bgr_to_gpu_tensor(f, device) for f in lr_f[:n_q]]
            # Store SR keyframes on CPU float16 to avoid holding 120x 1080p tensors in GPU VRAM
            hr_sr_cpu = [sr.infer_gpu(x).cpu().half() for x in lr_g]
            for k in (1, 2, 4, 5):
                stride = k + 1
                ts = [j / stride for j in range(1, k + 1)]
                for i in range(0, n_q - stride, stride):
                    m_rs = [sr.infer_gpu(m) for m in rife_lr.infer_multi_gpu(lr_g[i], lr_g[i + stride], ts)]
                    h0 = hr_sr_cpu[i].to(device=device, dtype=torch.float32)
                    h1 = hr_sr_cpu[i + stride].to(device=device, dtype=torch.float32)
                    m_hy, _, _ = rife_flow.infer_flow_and_warp_hr(lr_g[i], lr_g[i + stride], h0, h1, ts)
                    for j, gt_idx in enumerate(range(i + 1, i + stride)):
                        q_res[k]["rife_sr"].append(metrics_pair(m_rs[j], hr_f[gt_idx]))
                        q_res[k]["hybrid"].append(metrics_pair(m_hy[j], hr_f[gt_idx]))

        # Unload LR RIFE/Flow to ensure maximum VRAM headroom for 1920x1088 HR RIFE!
        del rife_lr, rife_flow, lr0_g, w_hr
        gc.collect()
        torch.cuda.empty_cache()

        # ------------------------------------------------------------------
        # Stage 2: Load HR RIFE (1920x1088) for SR->RIFE speed & holdout quality
        # ------------------------------------------------------------------
        lr0_g = [bgr_to_gpu_tensor(f, device) for f in clip_data[0][2]]
        torch.cuda.synchronize()
        t_sr0 = time.perf_counter()
        hr0_cpu = []
        for x in lr0_g:
            hr0_cpu.append(sr.infer_gpu(x).cpu().half())
        torch.cuda.synchronize()
        sr_300_ms = (time.perf_counter() - t_sr0) * 1000.0

        # Unload SR engine before loading massive 556 MB 1920x1088 RIFE engine!
        del sr, lr0_g
        gc.collect()
        torch.cuda.empty_cache()

        rife_hr = TrtRifePad(rife_hr_eng, HR_W, HR_H, HR_PAD_W, HR_PAD_H, device, flow_only=False)
        w0 = hr0_cpu[0].to(device=device, dtype=torch.float32)
        w1 = hr0_cpu[1].to(device=device, dtype=torch.float32)
        _ = rife_hr.infer_multi_gpu(w0, w1, [0.5])
        torch.cuda.synchronize()
        del w0, w1

        rife_hr_scale = {}
        sr_rife_speed = {}
        for k in k_list:
            ts = [j / (k + 1) for j in range(1, k + 1)]
            rife_s = 0.0
            prev_hr = hr0_cpu[0].to(device=device, dtype=torch.float32)
            for i in range(len(hr0_cpu) - 1):
                cur_hr = hr0_cpu[i + 1].to(device=device, dtype=torch.float32)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                _ = rife_hr.infer_multi_gpu(prev_hr, cur_hr, ts)
                torch.cuda.synchronize()
                rife_s += time.perf_counter() - t0
                prev_hr = cur_hr
            ms = rife_s * 1000.0
            rife_hr_scale[k] = {"total_ms": ms, "per_pair_ms": ms / (len(hr0_cpu) - 1)}
            sr_rife_speed[k] = {"total_ms": sr_300_ms + ms, "sr_ms": sr_300_ms, "rife_ms": ms}
            print(f"  [RIFE HR 1920x1088 K={k}] total={ms:.2f} ms ({rife_hr_scale[k]['per_pair_ms']:.3f} ms/pair) | SR->RIFE={sr_rife_speed[k]['total_ms']:.1f} ms", flush=True)

        del hr0_cpu
        gc.collect()

        # Holdout quality for SR->RIFE across same 5 clips (need SR temporarily? No, reload SR or reuse cached cpu? Reload small 222MB SR cleanly)
        del rife_hr
        torch.cuda.empty_cache()
        sr = TrtSRGeneric(sr_eng, LR_W, LR_H, device)
        clip_hr_cpu = []
        for cp, hr_f, lr_f, _ in clip_data:
            n_q = min(120, len(lr_f))
            clip_hr_cpu.append([sr.infer_gpu(bgr_to_gpu_tensor(f, device)).cpu().half() for f in lr_f[:n_q]])
        del sr
        gc.collect()
        torch.cuda.empty_cache()

        rife_hr = TrtRifePad(rife_hr_eng, HR_W, HR_H, HR_PAD_W, HR_PAD_H, device, flow_only=False)
        for (_, hr_f, _, _), hr_sr_cpu in zip(clip_data, clip_hr_cpu):
            n_q = len(hr_sr_cpu)
            for k in (1, 2, 4, 5):
                stride = k + 1
                ts = [j / stride for j in range(1, k + 1)]
                for i in range(0, n_q - stride, stride):
                    h0 = hr_sr_cpu[i].to(device=device, dtype=torch.float32)
                    h1 = hr_sr_cpu[i + stride].to(device=device, dtype=torch.float32)
                    m_sr = rife_hr.infer_multi_gpu(h0, h1, ts)
                    for j, gt_idx in enumerate(range(i + 1, i + stride)):
                        q_res[k]["sr_rife"].append(metrics_pair(m_sr[j], hr_f[gt_idx]))

    summary_q = {}
    for k in (1, 2, 4, 5):
        summary_q[str(k)] = {}
        for m in ("sr_rife", "rife_sr", "hybrid"):
            arr = np.array(q_res[k][m])
            summary_q[str(k)][m] = {
                "psnr": round(float(np.mean(arr[:, 0])), 3),
                "ssim": round(float(np.mean(arr[:, 1])), 4),
                "sharp": round(float(np.mean(arr[:, 2])), 1),
            }

    out_path = "compression_test/results/stvsr_480x270_benchmarks.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "resolution": f"{LR_W}x{LR_H} -> {HR_W}x{HR_H}",
                "rife_padded_lr": f"{LR_PAD_W}x{LR_PAD_H}",
                "rife_padded_hr": f"{HR_PAD_W}x{HR_PAD_H}",
                "codec": "libx265 ultrafast zerolatency CRF=36 GOP=3 bframes=0 scenecut=0 info=0",
                "eval_clips": EVAL_CLIPS,
                "scale_binding_fix": scale_fix,
                "single_module_sr": single_sr_eval,
                "sr_300_frames_ms": sr_300_ms,
                "rife_scaling_lr": {str(k): v for k, v in rife_lr_scale.items()},
                "rife_scaling_hr": {str(k): v for k, v in rife_hr_scale.items()},
                "three_way_speed": {
                    str(k): {
                        "sr_rife_ms": round(sr_rife_speed[k]["total_ms"], 2),
                        "rife_sr_ms": round(rife_sr_speed[k]["total_ms"], 2),
                        "hybrid_ms": round(hybrid_speed[k]["total_ms"], 2),
                        "hybrid_sr_ms": round(hybrid_speed[k]["sr_ms"], 2),
                        "hybrid_flow_ms": round(hybrid_speed[k]["flow_ms"], 2),
                        "hybrid_warp_ms": round(hybrid_speed[k]["warp_ms"], 2),
                        "hybrid_per_in_ms": round(hybrid_speed[k]["per_in_ms"], 2),
                        "hybrid_out_fps": round(hybrid_speed[k]["out_fps"], 2),
                        "hybrid_speedup_vs_rifesr": round(rife_sr_speed[k]["total_ms"] / hybrid_speed[k]["total_ms"], 3),
                        "hybrid_speedup_vs_srrife": round(sr_rife_speed[k]["total_ms"] / hybrid_speed[k]["total_ms"], 3),
                    }
                    for k in k_list
                },
                "e2e_5fps_to_30fps_k5": e2e_results,
                "holdout_quality_5clips": summary_q,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )
    print(f"\nSaved {out_path} in {time.perf_counter() - t0_all:.1f}s")


if __name__ == "__main__":
    main()
