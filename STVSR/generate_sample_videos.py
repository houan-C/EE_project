"""Generate 4 K=4 (5x FPS, 10s) comparison videos in STVSR/sample/ from 300-frame 320x180 H.265 CRF34 GOP2 input.

Outputs (all 1280x720, 1496 frames @ 150000/1001 fps = 9.98s):
  1. 01_no_ai_bilinear_1280x720.mp4
  2. 02_sr_then_rife_k4_1280x720.mp4
  3. 03_rife_then_sr_k4_1280x720.mp4
  4. 04_hybrid_lr_flow_hr_warp_k4_1280x720.mp4
"""

import argparse
import os
import subprocess
import time
import cv2
import numpy as np
import torch

from benchmark_hybrid_flow import TrtRifeFlow
from benchmark_sr_rife import (
    MODELS_DIR,
    TrtRIFE,
    TrtSR,
    bgr_to_gpu_tensor,
    load_frames_bgr,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


def gpu_rgb_to_bgr_u8(t: torch.Tensor) -> np.ndarray:
    rgb = (t.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0) * 255.0).round().byte().cpu().numpy()
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


class FfmpegPipeWriter:
    """Stream 1280x720 BGR24 frames into libx264 MP4."""

    def __init__(self, out_path: str, width: int = 1280, height: int = 720, fps_str: str = "30", max_frames: int | None = None):
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{width}x{height}",
            "-r",
            fps_str,
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            out_path,
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.count = 0
        self.max_frames = max_frames

    def write(self, bgr: np.ndarray):
        if self.max_frames is not None and self.count >= self.max_frames:
            return
        self.proc.stdin.write(bgr.tobytes())
        self.count += 1

    def close(self):
        self.proc.stdin.close()
        rc = self.proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with code {rc}")
        return self.count


def render_no_ai(frames_bgr: list[np.ndarray], out_path: str, k: int = 4, fps_str: str = "30", max_frames: int | None = None):
    writer = FfmpegPipeWriter(out_path, fps_str=fps_str, max_frames=max_frames)
    n = len(frames_bgr)
    for idx, f in enumerate(frames_bgr):
        up = cv2.resize(f, (1280, 720), interpolation=cv2.INTER_LINEAR)
        repeats = (k + 1) if idx < n - 1 else 1
        for _ in range(repeats):
            writer.write(up)
    return writer.close()


def render_sr_then_rife(frames_bgr: list[np.ndarray], sr: TrtSR, rife_720: TrtRIFE, device: torch.device, out_path: str, k: int = 4, fps_str: str = "30", max_frames: int | None = None):
    timesteps = [j / (k + 1) for j in range(1, k + 1)]
    writer = FfmpegPipeWriter(out_path, fps_str=fps_str, max_frames=max_frames)
    prev_hr = None
    for f in frames_bgr:
        cur_hr = sr.infer_gpu(bgr_to_gpu_tensor(f, device))
        if prev_hr is not None:
            mids = rife_720.infer_multi_gpu(prev_hr, cur_hr, timesteps)
            for m in mids:
                writer.write(gpu_rgb_to_bgr_u8(m))
        writer.write(gpu_rgb_to_bgr_u8(cur_hr))
        prev_hr = cur_hr
    return writer.close()


def render_rife_then_sr(frames_bgr: list[np.ndarray], sr: TrtSR, rife_180: TrtRIFE, device: torch.device, out_path: str, k: int = 4, fps_str: str = "30", max_frames: int | None = None):
    timesteps = [j / (k + 1) for j in range(1, k + 1)]
    writer = FfmpegPipeWriter(out_path, fps_str=fps_str, max_frames=max_frames)
    prev_lr = None
    for f in frames_bgr:
        cur_lr = bgr_to_gpu_tensor(f, device)
        if prev_lr is not None:
            mids = rife_180.infer_multi_gpu(prev_lr, cur_lr, timesteps)
            for m in mids:
                writer.write(gpu_rgb_to_bgr_u8(sr.infer_gpu(m)))
        writer.write(gpu_rgb_to_bgr_u8(sr.infer_gpu(cur_lr)))
        prev_lr = cur_lr
    return writer.close()


def render_hybrid(frames_bgr: list[np.ndarray], sr: TrtSR, rife_flow: TrtRifeFlow, device: torch.device, out_path: str, k: int = 4, fps_str: str = "30", max_frames: int | None = None):
    timesteps = [j / (k + 1) for j in range(1, k + 1)]
    writer = FfmpegPipeWriter(out_path, fps_str=fps_str, max_frames=max_frames)
    prev_lr = prev_hr = None
    for f in frames_bgr:
        cur_lr = bgr_to_gpu_tensor(f, device)
        cur_hr = sr.infer_gpu(cur_lr)
        if prev_lr is not None:
            mids, _, _ = rife_flow.infer_flow_and_warp_hr(
                prev_lr, cur_lr, prev_hr, cur_hr, timesteps, align_corners_interp=True
            )
            for m in mids:
                writer.write(gpu_rgb_to_bgr_u8(m))
        writer.write(gpu_rgb_to_bgr_u8(cur_hr))
        prev_lr, prev_hr = cur_lr, cur_hr
    return writer.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr-video", required=True)
    parser.add_argument("--out-dir", default=os.path.join(SCRIPT_DIR, "sample"))
    parser.add_argument("--frames", type=int, default=61)
    parser.add_argument("--max-out-frames", type=int, default=300)
    parser.add_argument("--fps", type=str, default="30")
    parser.add_argument("--k", type=int, default=4)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    frames_bgr = load_frames_bgr(args.lr_video, args.frames)
    print(f"Loaded {len(frames_bgr)} frames from {args.lr_video}")

    device = torch.device("cuda")
    sr = TrtSR(os.path.join(MODELS_DIR, "realesr-general-x4v3_320x180_fp16.engine"), device)
    rife_180 = TrtRIFE(os.path.join(MODELS_DIR, "flownet_320x192_fp16.engine"), 320, 180, 192, device)
    rife_720 = TrtRIFE(os.path.join(MODELS_DIR, "flownet_1280x768_fp16.engine"), 1280, 720, 768, device)
    rife_flow = TrtRifeFlow(os.path.join(MODELS_DIR, "flownet_320x192_flow_fp16.engine"), 320, 180, 192, device)

    tasks = [
        ("01_no_ai_bilinear_1280x720.mp4", lambda p: render_no_ai(frames_bgr, p, args.k, args.fps, args.max_out_frames)),
        ("02_sr_then_rife_k4_1280x720.mp4", lambda p: render_sr_then_rife(frames_bgr, sr, rife_720, device, p, args.k, args.fps, args.max_out_frames)),
        ("03_rife_then_sr_k4_1280x720.mp4", lambda p: render_rife_then_sr(frames_bgr, sr, rife_180, device, p, args.k, args.fps, args.max_out_frames)),
        ("04_hybrid_lr_flow_hr_warp_k4_1280x720.mp4", lambda p: render_hybrid(frames_bgr, sr, rife_flow, device, p, args.k, args.fps, args.max_out_frames)),
    ]

    for fname, fn in tasks:
        out_path = os.path.join(args.out_dir, fname)
        t0 = time.perf_counter()
        cnt = fn(out_path)
        dt = time.perf_counter() - t0
        mb = os.path.getsize(out_path) / (1024 * 1024)
        print(f"Generated {fname}: {cnt} frames, {mb:.2f} MB in {dt:.2f}s")


if __name__ == "__main__":
    main()
