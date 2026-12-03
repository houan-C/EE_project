"""Benchmark RIFE multi-intraframe scaling (K = 1, 2, 3, 4 inserted frames per pair).

Measures:
  1. RIFE-only timing & scaling factor at 320x180 (padded 320x192) and 1280x720 (padded 1280x768)
  2. Full pipeline (SR -> RIFE vs RIFE -> SR) timing for K = 1..4 (2x..5x FPS)
  3. Quality verification for K = 2 (t = 1/3, 2/3) using stride-3 holdout against 1280x720 reference
"""

import argparse
import json
import os
import time
import cv2
import numpy as np
import torch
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


def bench_rife_only(frames_gpu: list[torch.Tensor], rife: TrtRIFE, k_list: list[int]) -> dict[int, dict]:
    """Measure RIFE-only GPU time across all consecutive pairs for each K in k_list."""
    # Warmup
    _ = rife.infer_multi_gpu(frames_gpu[0], frames_gpu[1], [0.5])
    torch.cuda.synchronize()

    n_pairs = len(frames_gpu) - 1
    results = {}
    for k in k_list:
        timesteps = [j / (k + 1) for j in range(1, k + 1)]
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for i in range(n_pairs):
            _ = rife.infer_multi_gpu(frames_gpu[i], frames_gpu[i + 1], timesteps)
        torch.cuda.synchronize()
        elapsed_s = time.perf_counter() - t0
        results[k] = {
            "k": k,
            "fps_mult": k + 1,
            "n_pairs": n_pairs,
            "n_interp": n_pairs * k,
            "total_ms": elapsed_s * 1000.0,
            "ms_per_pair": (elapsed_s * 1000.0) / n_pairs,
            "ms_per_interp_frame": (elapsed_s * 1000.0) / (n_pairs * k),
        }
    return results


def bench_full_pipelines_k(
    frames_lr_gpu: list[torch.Tensor],
    sr: TrtSR,
    rife_180: TrtRIFE,
    rife_720: TrtRIFE,
    k_list: list[int],
) -> dict:
    """Measure end-to-end GPU AI time for SR->RIFE and RIFE->SR for K = 1..4."""
    n_in = len(frames_lr_gpu)
    n_pairs = n_in - 1

    # Warmup
    w_sr = sr.infer_gpu(frames_lr_gpu[0])
    _ = rife_180.infer_gpu(frames_lr_gpu[0], frames_lr_gpu[1], 0.5)
    _ = rife_720.infer_gpu(w_sr, w_sr, 0.5)
    torch.cuda.synchronize()

    out = {"sr_rife": {}, "rife_sr": {}}

    for k in k_list:
        timesteps = [j / (k + 1) for j in range(1, k + 1)]
        n_out = n_in + n_pairs * k

        # --- Pipeline A: SR -> RIFE ---
        torch.cuda.synchronize()
        t_sr_0 = time.perf_counter()
        prev_sr = sr.infer_gpu(frames_lr_gpu[0])
        sr_time = time.perf_counter() - t_sr_0
        rife_time = 0.0
        for i in range(1, n_in):
            t0 = time.perf_counter()
            cur_sr = sr.infer_gpu(frames_lr_gpu[i])
            t1 = time.perf_counter()
            sr_time += t1 - t0
            _ = rife_720.infer_multi_gpu(prev_sr, cur_sr, timesteps)
            t2 = time.perf_counter()
            rife_time += t2 - t1
            prev_sr = cur_sr
        ai_s = sr_time + rife_time
        out["sr_rife"][k] = {
            "k": k,
            "n_out": n_out,
            "sr_ms": sr_time * 1000.0,
            "rife_ms": rife_time * 1000.0,
            "ai_ms": ai_s * 1000.0,
            "ms_per_in_frame": (ai_s * 1000.0) / n_in,
            "out_fps": n_out / ai_s,
        }

        # --- Pipeline B: RIFE -> SR ---
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        _ = sr.infer_gpu(frames_lr_gpu[0])
        sr_time_b = time.perf_counter() - t0
        rife_time_b = 0.0
        for i in range(1, n_in):
            ta = time.perf_counter()
            mids = rife_180.infer_multi_gpu(frames_lr_gpu[i - 1], frames_lr_gpu[i], timesteps)
            tb = time.perf_counter()
            rife_time_b += tb - ta
            for m in mids:
                _ = sr.infer_gpu(m)
            _ = sr.infer_gpu(frames_lr_gpu[i])
            tc = time.perf_counter()
            sr_time_b += tc - tb
        ai_s_b = sr_time_b + rife_time_b
        out["rife_sr"][k] = {
            "k": k,
            "n_out": n_out,
            "sr_ms": sr_time_b * 1000.0,
            "rife_ms": rife_time_b * 1000.0,
            "ai_ms": ai_s_b * 1000.0,
            "ms_per_in_frame": (ai_s_b * 1000.0) / n_in,
            "out_fps": n_out / ai_s_b,
        }

    return out


def verify_k2_quality(
    lr_frames_gpu: list[torch.Tensor],
    ref_frames_bgr: list[np.ndarray],
    sr: TrtSR,
    rife_180: TrtRIFE,
    rife_720: TrtRIFE,
):
    """Verify K=2 (t=1/3, t=2/3) interpolation on stride-3 triplets (0, 3) -> (1, 2)."""
    stats = {
        "rife_sr_t13": {"psnr": [], "ssim": []},
        "rife_sr_t23": {"psnr": [], "ssim": []},
        "sr_rife_t13": {"psnr": [], "ssim": []},
        "sr_rife_t23": {"psnr": [], "ssim": []},
    }
    timesteps = [1.0 / 3.0, 2.0 / 3.0]
    for idx in range(0, len(lr_frames_gpu) - 3, 3):
        f0 = lr_frames_gpu[idx]
        f3 = lr_frames_gpu[idx + 3]
        gt1 = cv2.cvtColor(ref_frames_bgr[idx + 1], cv2.COLOR_BGR2RGB)
        gt2 = cv2.cvtColor(ref_frames_bgr[idx + 2], cv2.COLOR_BGR2RGB)

        # RIFE -> SR
        m1, m2 = rife_180.infer_multi_gpu(f0, f3, timesteps)
        p1 = gpu_tensor_to_rgb_u8(sr.infer_gpu(m1))
        p2 = gpu_tensor_to_rgb_u8(sr.infer_gpu(m2))
        stats["rife_sr_t13"]["psnr"].append(calc_psnr(gt1, p1, data_range=255))
        stats["rife_sr_t13"]["ssim"].append(calc_ssim(gt1, p1, channel_axis=2, data_range=255))
        stats["rife_sr_t23"]["psnr"].append(calc_psnr(gt2, p2, data_range=255))
        stats["rife_sr_t23"]["ssim"].append(calc_ssim(gt2, p2, channel_axis=2, data_range=255))

        # SR -> RIFE
        s0 = sr.infer_gpu(f0)
        s3 = sr.infer_gpu(f3)
        q1, q2 = rife_720.infer_multi_gpu(s0, s3, timesteps)
        r1 = gpu_tensor_to_rgb_u8(q1)
        r2 = gpu_tensor_to_rgb_u8(q2)
        stats["sr_rife_t13"]["psnr"].append(calc_psnr(gt1, r1, data_range=255))
        stats["sr_rife_t13"]["ssim"].append(calc_ssim(gt1, r1, channel_axis=2, data_range=255))
        stats["sr_rife_t23"]["psnr"].append(calc_psnr(gt2, r2, data_range=255))
        stats["sr_rife_t23"]["ssim"].append(calc_ssim(gt2, r2, channel_axis=2, data_range=255))

    return {k: {m: float(np.mean(v)) for m, v in d.items()} for k, d in stats.items()}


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

    lr_bgr = load_frames_bgr(args.lr_video, args.frames)
    ref_bgr = load_frames_bgr(args.ref_video, args.frames)
    lr_gpu = [bgr_to_gpu_tensor(f, device) for f in lr_bgr]
    hr_gpu = [sr.infer_gpu(f) for f in lr_gpu]
    torch.cuda.synchronize()

    k_list = [1, 2, 3, 4]
    rife_only_180 = bench_rife_only(lr_gpu, rife_180, k_list)
    rife_only_720 = bench_rife_only(hr_gpu, rife_720, k_list)
    pipelines = bench_full_pipelines_k(lr_gpu, sr, rife_180, rife_720, k_list)
    k2_quality = verify_k2_quality(lr_gpu, ref_bgr, sr, rife_180, rife_720)

    print("\n=== RIFE-Only Scaling (320x192 vs 1280x768, 299 pairs) ===")
    for label, res in (("320x180 (pad 320x192)", rife_only_180), ("1280x720 (pad 1280x768)", rife_only_720)):
        print(f"\n  [{label}]")
        base_pair = res[1]["ms_per_pair"]
        for k in k_list:
            r = res[k]
            ratio = r["ms_per_pair"] / base_pair
            print(
                f"    K={k} ({k+1}x FPS): {r['total_ms']:8.2f} ms total | "
                f"{r['ms_per_pair']:6.3f} ms/pair ({ratio:.3f}x vs K=1) | "
                f"{r['ms_per_interp_frame']:6.3f} ms/interp-frame"
            )

    print("\n=== Full Pipeline Scaling (SR->RIFE vs RIFE->SR, 300 input frames) ===")
    for k in k_list:
        a = pipelines["sr_rife"][k]
        b = pipelines["rife_sr"][k]
        speedup = a["ai_ms"] / b["ai_ms"]
        print(
            f"  K={k} ({k+1}x FPS, {a['n_out']} out frames): "
            f"SR->RIFE={a['ai_ms']:8.2f} ms ({a['ms_per_in_frame']:5.2f} ms/in) | "
            f"RIFE->SR={b['ai_ms']:8.2f} ms ({b['ms_per_in_frame']:5.2f} ms/in) | "
            f"RIFE->SR is {speedup:.3f}x faster"
        )

    print("\n=== K=2 (t=1/3, t=2/3) Stride-3 Quality Verification ===")
    for key, vals in k2_quality.items():
        print(f"  {key:14s}: PSNR={vals['psnr']:.3f} dB | SSIM={vals['ssim']:.4f}")

    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "rife_only_180": rife_only_180,
                    "rife_only_720": rife_only_720,
                    "pipelines": pipelines,
                    "k2_quality": k2_quality,
                },
                f,
                indent=2,
            )


if __name__ == "__main__":
    main()
