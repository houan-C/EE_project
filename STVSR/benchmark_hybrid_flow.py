"""Benchmark the Hybrid STVSR optimization: SR on keyframes + LR RIFE flow/mask upscaled 4x to warp HR keyframes.

Compares all three methods on 300-frame 320x180 H.265 CRF34 GOP2 clip:
  1. SR -> RIFE (HR RIFE)
  2. RIFE -> SR (SR on every output frame)
  3. Hybrid (SR keyframes once + LR flownet_flow -> 4x flow/mask upscale + HR grid_sample warp)
"""

import argparse
import json
import os
import time
import cv2
import numpy as np
import tensorrt as trt
import torch
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio as calc_psnr
from skimage.metrics import structural_similarity as calc_ssim

from benchmark_sr_rife import (
    MODELS_DIR,
    TrtRIFE,
    TrtSR,
    bgr_to_gpu_tensor,
    gpu_tensor_to_rgb_u8,
    load_frames_bgr,
)


class TrtRifeFlow:
    """TensorRT wrapper for pruned flownet_320x192_flow_fp16.engine (outputs LR flow + mask logits)."""

    def __init__(self, engine_path: str, width: int, height: int, pad_h: int, device: torch.device):
        self.device = device
        self.w = width
        self.h = height
        self.pad_h = pad_h
        logger = trt.Logger(trt.Logger.ERROR)
        with open(engine_path, "rb") as f, trt.Runtime(logger) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()

        self.imgs = torch.empty((1, 6, pad_h, width), dtype=torch.float32, device=device).contiguous()
        self.timestep = torch.full((1,), 0.5, dtype=torch.float32, device=device).contiguous()
        self.flow = torch.empty((1, 4, pad_h, width), dtype=torch.float32, device=device).contiguous()
        self.mask_logits = torch.empty((1, 1, pad_h, width), dtype=torch.float32, device=device).contiguous()
        self.scales = [torch.tensor(s, dtype=torch.int64, device=device) for s in (16, 8, 4, 2, 1)]

        self.ctx.set_input_shape("imgs", (1, 6, pad_h, width))
        self.ctx.set_input_shape("timestep", (1,))
        self.ctx.set_tensor_address("imgs", int(self.imgs.data_ptr()))
        self.ctx.set_tensor_address("timestep", int(self.timestep.data_ptr()))
        for idx, t in enumerate(self.scales, start=2):
            self.ctx.set_tensor_address(f"onnx::Cast_{idx}", int(t.data_ptr()))
        self.ctx.infer_shapes()
        self.ctx.set_tensor_address("onnx::Slice_2553", int(self.flow.data_ptr()))
        self.ctx.set_tensor_address("onnx::Sigmoid_2552", int(self.mask_logits.data_ptr()))

        # Precompute HR (720x1280) normalized backwarp grid once
        hr_h, hr_w = height * 4, width * 4
        self.hr_h = hr_h
        self.hr_w = hr_w
        ten_h = torch.linspace(-1.0, 1.0, hr_w, device=device).view(1, 1, 1, hr_w).expand(1, 1, hr_h, hr_w)
        ten_v = torch.linspace(-1.0, 1.0, hr_h, device=device).view(1, 1, hr_h, 1).expand(1, 1, hr_h, hr_w)
        self.hr_grid = torch.cat([ten_h, ten_v], dim=1)  # (1, 2, 720, 1280)
        self.norm_x = (hr_w - 1.0) / 2.0
        self.norm_y = (hr_h - 1.0) / 2.0

    def stage_pair(self, f0_lr: torch.Tensor, f1_lr: torch.Tensor):
        self.imgs[:, :3, : self.h, :].copy_(f0_lr)
        self.imgs[:, 3:, : self.h, :].copy_(f1_lr)
        if self.pad_h > self.h:
            self.imgs[:, :3, self.h :, :].copy_(f0_lr[:, :, self.h - 1 : self.h, :])
            self.imgs[:, 3:, self.h :, :].copy_(f1_lr[:, :, self.h - 1 : self.h, :])

    def infer_flow_and_warp_hr(
        self,
        f0_lr: torch.Tensor,
        f1_lr: torch.Tensor,
        f0_hr: torch.Tensor,
        f1_hr: torch.Tensor,
        timesteps: list[float],
        align_corners_interp: bool = False,
    ) -> tuple[list[torch.Tensor], float, float]:
        """Run LR flow for each timestep and warp HR keyframes. Returns (outputs, flow_s, warp_s)."""
        self.stage_pair(f0_lr, f1_lr)
        outs = []
        flow_s = 0.0
        warp_s = 0.0
        for ts in timesteps:
            t0 = time.perf_counter()
            self.timestep.fill_(float(ts))
            self.ctx.execute_async_v3(stream_handle=self.stream.cuda_stream)
            self.stream.synchronize()
            t1 = time.perf_counter()
            flow_s += t1 - t0

            # Crop valid 180x320 region and upscale 4x -> 720x1280
            fl_lr = self.flow[:, :, : self.h, :]
            mk_lr = torch.sigmoid(self.mask_logits[:, :, : self.h, :])
            fl_hr = (
                F.interpolate(fl_lr, size=(self.hr_h, self.hr_w), mode="bilinear", align_corners=align_corners_interp)
                * 4.0
            )
            mk_hr = F.interpolate(mk_lr, size=(self.hr_h, self.hr_w), mode="bilinear", align_corners=align_corners_interp)

            g0 = torch.cat(
                [
                    self.hr_grid[:, 0:1] + fl_hr[:, 0:1] / self.norm_x,
                    self.hr_grid[:, 1:2] + fl_hr[:, 1:2] / self.norm_y,
                ],
                dim=1,
            ).permute(0, 2, 3, 1)
            g1 = torch.cat(
                [
                    self.hr_grid[:, 0:1] + fl_hr[:, 2:3] / self.norm_x,
                    self.hr_grid[:, 1:2] + fl_hr[:, 3:4] / self.norm_y,
                ],
                dim=1,
            ).permute(0, 2, 3, 1)

            w0 = F.grid_sample(f0_hr, g0, mode="bilinear", padding_mode="border", align_corners=True)
            w1 = F.grid_sample(f1_hr, g1, mode="bilinear", padding_mode="border", align_corners=True)
            out = (w0 * mk_hr + w1 * (1.0 - mk_hr)).clamp(0.0, 1.0)
            torch.cuda.synchronize()
            t2 = time.perf_counter()
            warp_s += t2 - t1
            outs.append(out)
        return outs, flow_s, warp_s


def bench_hybrid(
    frames_lr_gpu: list[torch.Tensor],
    sr: TrtSR,
    rife_flow: TrtRifeFlow,
    k_list: list[int],
) -> dict[int, dict]:
    n_in = len(frames_lr_gpu)
    n_pairs = n_in - 1

    # Warmup
    w_hr = sr.infer_gpu(frames_lr_gpu[0])
    _ = rife_flow.infer_flow_and_warp_hr(frames_lr_gpu[0], frames_lr_gpu[1], w_hr, w_hr, [0.5])
    torch.cuda.synchronize()

    res = {}
    for k in k_list:
        timesteps = [j / (k + 1) for j in range(1, k + 1)]
        n_out = n_in + n_pairs * k
        sr_s = 0.0
        flow_s = 0.0
        warp_s = 0.0

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        prev_hr = sr.infer_gpu(frames_lr_gpu[0])
        sr_s += time.perf_counter() - t0

        for i in range(1, n_in):
            ta = time.perf_counter()
            cur_hr = sr.infer_gpu(frames_lr_gpu[i])
            sr_s += time.perf_counter() - ta

            _, fs, ws = rife_flow.infer_flow_and_warp_hr(
                frames_lr_gpu[i - 1], frames_lr_gpu[i], prev_hr, cur_hr, timesteps
            )
            flow_s += fs
            warp_s += ws
            prev_hr = cur_hr

        ai_s = sr_s + flow_s + warp_s
        res[k] = {
            "k": k,
            "n_out": n_out,
            "sr_ms": sr_s * 1000.0,
            "flow_ms": flow_s * 1000.0,
            "warp_ms": warp_s * 1000.0,
            "ai_ms": ai_s * 1000.0,
            "ms_per_in_frame": (ai_s * 1000.0) / n_in,
            "out_fps": n_out / ai_s,
        }
    return res


def bench_hybrid_e2e_k4(video_path: str, sr: TrtSR, rife_flow: TrtRifeFlow, device: torch.device, max_frames: int = 300):
    """Full E2E timing at K=4 including H.265 decode, H2D, SR, LR flow, HR warp, and D2H uint8."""
    # Warmup
    cap = cv2.VideoCapture(video_path)
    f0 = bgr_to_gpu_tensor(cap.read()[1], device)
    h0 = sr.infer_gpu(f0)
    _ = rife_flow.infer_flow_and_warp_hr(f0, f0, h0, h0, [0.2, 0.4, 0.6, 0.8])
    torch.cuda.synchronize()
    cap.release()

    cap = cv2.VideoCapture(video_path)
    dec_ms = h2d_ms = sr_ms = flow_ms = warp_ms = d2h_ms = 0.0
    prev_lr = prev_hr = None
    n_in = n_out = 0
    timesteps = [0.2, 0.4, 0.6, 0.8]
    t_all_0 = time.perf_counter()
    while n_in < max_frames:
        ta = time.perf_counter()
        ret, frame = cap.read()
        if not ret:
            break
        tb = time.perf_counter()
        dec_ms += (tb - ta) * 1000.0

        cur_lr = bgr_to_gpu_tensor(frame, device)
        torch.cuda.synchronize()
        tc = time.perf_counter()
        h2d_ms += (tc - tb) * 1000.0

        ts0 = time.perf_counter()
        cur_hr = sr.infer_gpu(cur_lr)
        ts1 = time.perf_counter()
        sr_ms += (ts1 - ts0) * 1000.0

        if prev_lr is not None:
            outs, fs, ws = rife_flow.infer_flow_and_warp_hr(prev_lr, cur_lr, prev_hr, cur_hr, timesteps)
            flow_ms += fs * 1000.0
            warp_ms += ws * 1000.0
            for o in outs:
                td0 = time.perf_counter()
                _ = (o.squeeze(0).permute(1, 2, 0) * 255.0).byte().cpu().numpy()
                d2h_ms += (time.perf_counter() - td0) * 1000.0
                n_out += 1

        td0 = time.perf_counter()
        _ = (cur_hr.squeeze(0).permute(1, 2, 0) * 255.0).byte().cpu().numpy()
        d2h_ms += (time.perf_counter() - td0) * 1000.0
        n_out += 1

        prev_lr, prev_hr = cur_lr, cur_hr
        n_in += 1

    cap.release()
    tot_ms = (time.perf_counter() - t_all_0) * 1000.0
    return {
        "n_in": n_in,
        "n_out": n_out,
        "decode_ms": dec_ms,
        "h2d_ms": h2d_ms,
        "sr_ms": sr_ms,
        "flow_ms": flow_ms,
        "warp_ms": warp_ms,
        "d2h_ms": d2h_ms,
        "total_e2e_ms": tot_ms,
        "ms_per_in_interval": tot_ms / n_in,
        "ms_per_out_frame": tot_ms / n_out,
    }


def eval_quality_stride(
    lr_gpu: list[torch.Tensor],
    ref_bgr: list[np.ndarray],
    sr: TrtSR,
    rife_180: TrtRIFE,
    rife_720: TrtRIFE,
    rife_flow: TrtRifeFlow,
    k: int,
):
    """Compare quality of SR->RIFE, RIFE->SR, and Hybrid on stride-(K+1) holdout."""
    stride = k + 1
    timesteps = [j / stride for j in range(1, stride)]
    methods = ["sr_rife", "rife_sr", "hybrid_acFalse", "hybrid_acTrue"]
    acc = {m: {"psnr": [], "ssim": [], "sharp": []} for m in methods}

    for idx in range(0, len(lr_gpu) - stride, stride):
        f0_lr, f1_lr = lr_gpu[idx], lr_gpu[idx + stride]
        f0_hr, f1_hr = sr.infer_gpu(f0_lr), sr.infer_gpu(f1_lr)

        preds = {}
        preds["sr_rife"] = [gpu_tensor_to_rgb_u8(t) for t in rife_720.infer_multi_gpu(f0_hr, f1_hr, timesteps)]
        preds["rife_sr"] = [gpu_tensor_to_rgb_u8(sr.infer_gpu(m)) for m in rife_180.infer_multi_gpu(f0_lr, f1_lr, timesteps)]
        preds["hybrid_acFalse"] = [
            gpu_tensor_to_rgb_u8(t)
            for t in rife_flow.infer_flow_and_warp_hr(f0_lr, f1_lr, f0_hr, f1_hr, timesteps, align_corners_interp=False)[0]
        ]
        preds["hybrid_acTrue"] = [
            gpu_tensor_to_rgb_u8(t)
            for t in rife_flow.infer_flow_and_warp_hr(f0_lr, f1_lr, f0_hr, f1_hr, timesteps, align_corners_interp=True)[0]
        ]

        for j in range(k):
            gt_rgb = cv2.cvtColor(ref_bgr[idx + 1 + j], cv2.COLOR_BGR2RGB)
            for m in methods:
                p = preds[m][j]
                acc[m]["psnr"].append(calc_psnr(gt_rgb, p, data_range=255))
                acc[m]["ssim"].append(calc_ssim(gt_rgb, p, channel_axis=2, data_range=255))
                gray = cv2.cvtColor(p, cv2.COLOR_RGB2GRAY)
                acc[m]["sharp"].append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))

    return {m: {k2: float(np.mean(v2)) for k2, v2 in d.items()} for m, d in acc.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr-video", required=True)
    parser.add_argument("--ref-video", required=True)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    device = torch.device("cuda")
    sr = TrtSR(os.path.join(MODELS_DIR, "realesr-general-x4v3_320x180_fp16.engine"), device)
    rife_180 = TrtRIFE(os.path.join(MODELS_DIR, "flownet_320x192_fp16.engine"), 320, 180, 192, device)
    rife_720 = TrtRIFE(os.path.join(MODELS_DIR, "flownet_1280x768_fp16.engine"), 1280, 720, 768, device)
    rife_flow = TrtRifeFlow(os.path.join(MODELS_DIR, "flownet_320x192_flow_fp16.engine"), 320, 180, 192, device)

    lr_bgr = load_frames_bgr(args.lr_video, args.frames)
    ref_bgr = load_frames_bgr(args.ref_video, args.frames)
    lr_gpu = [bgr_to_gpu_tensor(f, device) for f in lr_bgr]
    torch.cuda.synchronize()

    k_list = [1, 2, 3, 4]
    hybrid_speed = bench_hybrid(lr_gpu, sr, rife_flow, k_list)
    hybrid_e2e_k4 = bench_hybrid_e2e_k4(args.lr_video, sr, rife_flow, device, args.frames)

    print("\n=== Hybrid (SR-Keyframe + LR-Flow -> 4x Upscale + HR Warp) GPU Speed (300 frames) ===")
    for k in k_list:
        r = hybrid_speed[k]
        print(
            f"  K={k} ({k+1}x FPS, {r['n_out']} out): "
            f"SR={r['sr_ms']:7.2f} ms | LR-Flow={r['flow_ms']:6.2f} ms | HR-Warp={r['warp_ms']:6.2f} ms | "
            f"Total AI={r['ai_ms']:7.2f} ms ({r['ms_per_in_frame']:5.2f} ms/in, {r['out_fps']:6.2f} out-FPS)"
        )

    print("\n=== Hybrid K=4 Full E2E (incl. Decode + H2D + D2H 720p) ===")
    e = hybrid_e2e_k4
    print(
        f"  Decode={e['decode_ms']:.2f}ms | H2D={e['h2d_ms']:.2f}ms | SR={e['sr_ms']:.2f}ms | "
        f"LR-Flow={e['flow_ms']:.2f}ms | HR-Warp={e['warp_ms']:.2f}ms | D2H={e['d2h_ms']:.2f}ms"
    )
    print(
        f"  Total E2E={e['total_e2e_ms']:.2f}ms ({e['ms_per_in_interval']:.2f} ms/in-interval, "
        f"{e['ms_per_out_frame']:.2f} ms/out-frame)"
    )

    q_results = {}
    for k in (1, 2, 4):
        q = eval_quality_stride(lr_gpu, ref_bgr, sr, rife_180, rife_720, rife_flow, k)
        q_results[k] = q
        print(f"\n=== Quality Holdout K={k} (Stride-{k+1} vs 1280x720 Ref) ===")
        for m, vals in q.items():
            print(f"  {m:15s}: PSNR={vals['psnr']:.3f} dB | SSIM={vals['ssim']:.4f} | Sharpness={vals['sharp']:.1f}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "hybrid_speed": hybrid_speed,
                    "hybrid_e2e_k4": hybrid_e2e_k4,
                    "quality": q_results,
                },
                f,
                indent=2,
            )


if __name__ == "__main__":
    main()
