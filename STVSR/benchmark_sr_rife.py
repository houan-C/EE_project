"""Benchmark Real-ESRGAN (4x) + RIFE (2x FPS) TensorRT pipelines on RTX 2060.

Compares:
  1. SR -> RIFE: Real-ESRGAN (320x180 -> 1280x720) then RIFE (1280x720 padded 1280x768)
  2. RIFE -> SR: RIFE (320x180 padded 320x192) then Real-ESRGAN (320x180 -> 1280x720)
"""

import argparse
import os
import time
import cv2
import numpy as np
import tensorrt as trt
import torch
from skimage.metrics import peak_signal_noise_ratio as calc_psnr
from skimage.metrics import structural_similarity as calc_ssim

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
MODELS_DIR = os.path.join(REPO_ROOT, "models")


class TrtSR:
    """TensorRT wrapper for realesr-general-x4v3 (320x180 -> 1280x720)."""

    def __init__(self, engine_path: str, device: torch.device):
        self.device = device
        logger = trt.Logger(trt.Logger.ERROR)
        with open(engine_path, "rb") as f, trt.Runtime(logger) as rt:
            self.engine = rt.deserialize_cuda_engine(f.read())
        self.ctx = self.engine.create_execution_context()
        self.stream = torch.cuda.Stream()
        self.inp = torch.empty((1, 3, 180, 320), dtype=torch.float32, device=device).contiguous()
        self.out = torch.empty((1, 3, 720, 1280), dtype=torch.float32, device=device).contiguous()
        self.ctx.set_tensor_address("input", int(self.inp.data_ptr()))
        self.ctx.set_tensor_address("output", int(self.out.data_ptr()))

    def infer_gpu(self, rgb_chw_01: torch.Tensor) -> torch.Tensor:
        """Run SR on a (1, 3, 180, 320) float32 CUDA tensor in [0, 1]. Returns cloned (1, 3, 720, 1280) tensor."""
        self.inp.copy_(rgb_chw_01)
        self.ctx.execute_async_v3(stream_handle=self.stream.cuda_stream)
        self.stream.synchronize()
        return self.out.clamp(0.0, 1.0).clone()


class TrtRIFE:
    """TensorRT wrapper for RIFE flownet."""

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
        self.out = torch.empty((1, 3, pad_h, width), dtype=torch.float32, device=device).contiguous()
        self.scales = [
            torch.tensor(s, dtype=torch.int64, device=device) for s in (16, 8, 4, 2, 1)
        ]

        self.ctx.set_input_shape("imgs", (1, 6, pad_h, width))
        self.ctx.set_input_shape("timestep", (1,))
        self.ctx.set_tensor_address("imgs", int(self.imgs.data_ptr()))
        self.ctx.set_tensor_address("timestep", int(self.timestep.data_ptr()))
        for idx, t in enumerate(self.scales, start=2):
            self.ctx.set_tensor_address(f"onnx::Cast_{idx}", int(t.data_ptr()))
        self.ctx.infer_shapes()
        self.ctx.set_tensor_address("2787", int(self.out.data_ptr()))

    def infer_gpu(self, f0: torch.Tensor, f1: torch.Tensor, timestep: float = 0.5) -> torch.Tensor:
        """Interpolate at normalized timestep in (0, 1) between two (1, 3, H, W) CUDA float32 tensors."""
        self.timestep.fill_(float(timestep))
        self.imgs[:, :3, : self.h, :].copy_(f0)
        self.imgs[:, 3:, : self.h, :].copy_(f1)
        if self.pad_h > self.h:
            self.imgs[:, :3, self.h :, :].copy_(f0[:, :, self.h - 1 : self.h, :])
            self.imgs[:, 3:, self.h :, :].copy_(f1[:, :, self.h - 1 : self.h, :])
        self.ctx.execute_async_v3(stream_handle=self.stream.cuda_stream)
        self.stream.synchronize()
        return self.out[:, :, : self.h, :].clamp(0.0, 1.0).clone()

    def infer_multi_gpu(self, f0: torch.Tensor, f1: torch.Tensor, timesteps: list[float]) -> list[torch.Tensor]:
        """Interpolate multiple intraframes between f0 and f1, uploading imgs once."""
        self.imgs[:, :3, : self.h, :].copy_(f0)
        self.imgs[:, 3:, : self.h, :].copy_(f1)
        if self.pad_h > self.h:
            self.imgs[:, :3, self.h :, :].copy_(f0[:, :, self.h - 1 : self.h, :])
            self.imgs[:, 3:, self.h :, :].copy_(f1[:, :, self.h - 1 : self.h, :])
        outs = []
        for ts in timesteps:
            self.timestep.fill_(float(ts))
            self.ctx.execute_async_v3(stream_handle=self.stream.cuda_stream)
            self.stream.synchronize()
            outs.append(self.out[:, :, : self.h, :].clamp(0.0, 1.0).clone())
        return outs


def load_frames_bgr(video_path: str, max_frames: int | None = None) -> list[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    frames = []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
        if max_frames and len(frames) >= max_frames:
            break
    cap.release()
    return frames


def bgr_to_gpu_tensor(bgr: np.ndarray, device: torch.device) -> torch.Tensor:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    t = torch.from_numpy(rgb).to(device=device, dtype=torch.float32)
    return t.permute(2, 0, 1).unsqueeze(0).contiguous() / 255.0


def gpu_tensor_to_rgb_u8(t: torch.Tensor) -> np.ndarray:
    return (t.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0).cpu().numpy() * 255.0).round().astype(np.uint8)


def benchmark_sr_then_rife(frames_bgr: list[np.ndarray], sr: TrtSR, rife_720: TrtRIFE, device: torch.device):
    """Run SR (N frames) -> RIFE (N-1 pairs at 1280x720)."""
    # Warmup
    w0 = bgr_to_gpu_tensor(frames_bgr[0], device)
    w_sr = sr.infer_gpu(w0)
    _ = rife_720.infer_gpu(w_sr, w_sr)
    torch.cuda.synchronize()

    upload_s = 0.0
    sr_s = 0.0
    rife_s = 0.0
    prev_sr = None

    t_total_0 = time.perf_counter()
    for frame in frames_bgr:
        t0 = time.perf_counter()
        gpu_in = bgr_to_gpu_tensor(frame, device)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        upload_s += t1 - t0

        cur_sr = sr.infer_gpu(gpu_in)
        t2 = time.perf_counter()
        sr_s += t2 - t1

        if prev_sr is not None:
            _ = rife_720.infer_gpu(prev_sr, cur_sr)
            t3 = time.perf_counter()
            rife_s += t3 - t2
        prev_sr = cur_sr
    total_s = time.perf_counter() - t_total_0
    return {
        "in_frames": len(frames_bgr),
        "out_frames": len(frames_bgr) * 2 - 1,
        "upload_s": upload_s,
        "sr_s": sr_s,
        "rife_s": rife_s,
        "ai_s": sr_s + rife_s,
        "total_s": total_s,
    }


def benchmark_rife_then_sr(frames_bgr: list[np.ndarray], sr: TrtSR, rife_180: TrtRIFE, device: torch.device):
    """Run RIFE (N-1 pairs at 320x180) -> SR (2N-1 frames)."""
    # Warmup
    w0 = bgr_to_gpu_tensor(frames_bgr[0], device)
    w_mid = rife_180.infer_gpu(w0, w0)
    _ = sr.infer_gpu(w_mid)
    torch.cuda.synchronize()

    upload_s = 0.0
    rife_s = 0.0
    sr_s = 0.0
    prev_lr = None

    t_total_0 = time.perf_counter()
    for frame in frames_bgr:
        t0 = time.perf_counter()
        cur_lr = bgr_to_gpu_tensor(frame, device)
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        upload_s += t1 - t0

        if prev_lr is not None:
            mid_lr = rife_180.infer_gpu(prev_lr, cur_lr)
            t2 = time.perf_counter()
            rife_s += t2 - t1

            _ = sr.infer_gpu(mid_lr)
            t3 = time.perf_counter()
            sr_s += t3 - t2

            _ = sr.infer_gpu(cur_lr)
            t4 = time.perf_counter()
            sr_s += t4 - t3
        else:
            _ = sr.infer_gpu(cur_lr)
            t2 = time.perf_counter()
            sr_s += t2 - t1

        prev_lr = cur_lr
    total_s = time.perf_counter() - t_total_0
    return {
        "in_frames": len(frames_bgr),
        "out_frames": len(frames_bgr) * 2 - 1,
        "upload_s": upload_s,
        "sr_s": sr_s,
        "rife_s": rife_s,
        "ai_s": sr_s + rife_s,
        "total_s": total_s,
    }


def evaluate_quality_holdout(
    lr_frames: list[np.ndarray],
    hr_ref_frames: list[np.ndarray],
    sr: TrtSR,
    rife_180: TrtRIFE,
    rife_720: TrtRIFE,
    device: torch.device,
):
    """Interpolate odd frames from even frames (0, 2, 4...) and compare against 1280x720 reference."""
    metrics = {"sr_rife": {"psnr": [], "ssim": [], "sharp": []},
               "rife_sr": {"psnr": [], "ssim": [], "sharp": []}}

    for idx in range(0, len(lr_frames) - 2, 2):
        f0 = bgr_to_gpu_tensor(lr_frames[idx], device)
        f2 = bgr_to_gpu_tensor(lr_frames[idx + 2], device)
        gt_rgb = cv2.cvtColor(hr_ref_frames[idx + 1], cv2.COLOR_BGR2RGB)

        # SR -> RIFE
        sr0 = sr.infer_gpu(f0)
        sr2 = sr.infer_gpu(f2)
        pred_sr_rife = gpu_tensor_to_rgb_u8(rife_720.infer_gpu(sr0, sr2))

        # RIFE -> SR
        mid_lr = rife_180.infer_gpu(f0, f2)
        pred_rife_sr = gpu_tensor_to_rgb_u8(sr.infer_gpu(mid_lr))

        for key, pred in (("sr_rife", pred_sr_rife), ("rife_sr", pred_rife_sr)):
            metrics[key]["psnr"].append(calc_psnr(gt_rgb, pred, data_range=255))
            metrics[key]["ssim"].append(calc_ssim(gt_rgb, pred, channel_axis=2, data_range=255))
            gray = cv2.cvtColor(pred, cv2.COLOR_RGB2GRAY)
            metrics[key]["sharp"].append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))

    return {
        k: {m: float(np.mean(vals)) for m, vals in d.items()}
        for k, d in metrics.items()
    }


def print_timing(name: str, r: dict):
    n_in = r["in_frames"]
    n_out = r["out_frames"]
    print(f"\n--- {name} ({n_in} input frames -> {n_out} output frames) ---")
    print(f"  SR total time   : {r['sr_s']*1000:8.2f} ms  ({r['sr_s']*1000/(n_in if 'SR ->' in name else n_out):.2f} ms/call)")
    print(f"  RIFE total time : {r['rife_s']*1000:8.2f} ms  ({r['rife_s']*1000/(n_in-1):.2f} ms/call)")
    print(f"  Total AI (GPU)  : {r['ai_s']*1000:8.2f} ms  ({r['ai_s']*1000/n_in:.2f} ms/in-frame, {n_in/r['ai_s']:.2f} in-FPS, {n_out/r['ai_s']:.2f} out-FPS)")
    print(f"  Total incl H2D  : {r['total_s']*1000:8.2f} ms  ({r['total_s']*1000/n_in:.2f} ms/in-frame, {n_in/r['total_s']:.2f} in-FPS, {n_out/r['total_s']:.2f} out-FPS)")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr-video", required=True)
    parser.add_argument("--ref-video", default=None)
    parser.add_argument("--frames", type=int, default=300)
    args = parser.parse_args()

    device = torch.device("cuda")
    sr = TrtSR(os.path.join(MODELS_DIR, "realesr-general-x4v3_320x180_fp16.engine"), device)
    rife_180 = TrtRIFE(os.path.join(MODELS_DIR, "flownet_320x192_fp16.engine"), 320, 180, 192, device)
    rife_720 = TrtRIFE(os.path.join(MODELS_DIR, "flownet_1280x768_fp16.engine"), 1280, 720, 768, device)

    lr_frames = load_frames_bgr(args.lr_video, args.frames)
    print(f"Loaded {len(lr_frames)} frames from {args.lr_video} ({lr_frames[0].shape[1]}x{lr_frames[0].shape[0]})")

    res_a = benchmark_sr_then_rife(lr_frames, sr, rife_720, device)
    res_b = benchmark_rife_then_sr(lr_frames, sr, rife_180, device)

    print_timing("Pipeline A: SR -> RIFE", res_a)
    print_timing("Pipeline B: RIFE -> SR", res_b)

    speedup = res_a["ai_s"] / res_b["ai_s"]
    print(f"\n=== Speed Summary ===")
    if speedup > 1.0:
        print(f"RIFE -> SR is {speedup:.2f}x FASTER than SR -> RIFE (AI time: {res_b['ai_s']:.3f}s vs {res_a['ai_s']:.3f}s)")
    else:
        print(f"SR -> RIFE is {1.0/speedup:.2f}x FASTER than RIFE -> SR (AI time: {res_a['ai_s']:.3f}s vs {res_b['ai_s']:.3f}s)")

    if args.ref_video:
        ref_frames = load_frames_bgr(args.ref_video, args.frames)
        q = evaluate_quality_holdout(lr_frames, ref_frames, sr, rife_180, rife_720, device)
        print("\n=== Quality Comparison on Interpolated Frames (Odd-Frame Holdout vs 1280x720 Ref) ===")
        for key, label in (("sr_rife", "SR -> RIFE"), ("rife_sr", "RIFE -> SR")):
            print(f"  {label:12s}: PSNR={q[key]['psnr']:.3f} dB | SSIM={q[key]['ssim']:.4f} | Sharpness={q[key]['sharp']:.1f}")


if __name__ == "__main__":
    main()
