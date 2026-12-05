"""CPU/DirectML/XPU quality evaluation for STVSR pipelines with PSNR, SSIM, LPIPS, and Sharpness.

Runs all quality holdout tests from benchmark_sr_rife.py, benchmark_multiframe.py,
and benchmark_hybrid_flow.py without requiring NVIDIA CUDA or TensorRT:
  - K=1 (Stride-2, t = 0.5)
  - K=2 (Stride-3, t = 1/3, 2/3 — including per-timestep breakdown)
  - K=4 (Stride-5, t = 0.2, 0.4, 0.6, 0.8)

Methods compared:
  1. sr_rife        : SR on keyframes -> RIFE at 1280x720 (pad 1280x768)
  2. rife_sr        : RIFE at 320x180 (pad 320x192) -> SR on interpolated frame
  3. hybrid_acFalse : SR on keyframes + LR RIFE flow/mask -> 4x upscale (align_corners=False) + HR warp
  4. hybrid_acTrue  : SR on keyframes + LR RIFE flow/mask -> 4x upscale (align_corners=True)  + HR warp
"""

import argparse
import json
import os
import sys
import time

import cv2
import lpips
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from skimage.metrics import peak_signal_noise_ratio as calc_psnr
from skimage.metrics import structural_similarity as calc_ssim

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(SCRIPT_DIR)
MODELS_DIR = os.path.join(REPO_ROOT, "models")


def get_torch_device() -> torch.device:
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def make_ort_session(onnx_path: str, use_dml: bool = True) -> ort.InferenceSession:
    so = ort.SessionOptions()
    so.enable_mem_pattern = False
    providers = ["DmlExecutionProvider", "CPUExecutionProvider"] if use_dml else ["CPUExecutionProvider"]
    available = ort.get_available_providers()
    providers = [p for p in providers if p in available]
    return ort.InferenceSession(onnx_path, sess_options=so, providers=providers)


class OnnxSR:
    """ONNX Runtime wrapper for realesr-general-x4v3 (320x180 -> 1280x720)."""

    def __init__(self, onnx_path: str, use_dml: bool = True):
        self.sess = make_ort_session(onnx_path, use_dml=use_dml)
        self.in_name = self.sess.get_inputs()[0].name
        self.out_name = self.sess.get_outputs()[0].name

    def infer(self, rgb_chw_01: np.ndarray) -> np.ndarray:
        out = self.sess.run([self.out_name], {self.in_name: rgb_chw_01})[0]
        return np.clip(out, 0.0, 1.0)


class OnnxRIFE:
    """ONNX Runtime wrapper for flownet.onnx (supports both full frame output and flow+mask)."""

    def __init__(self, onnx_path: str, use_dml: bool = True):
        self.sess = make_ort_session(onnx_path, use_dml=use_dml)
        self.scales = {
            f"onnx::Cast_{idx}": np.array(s, dtype=np.int64)
            for idx, s in enumerate((16, 8, 4, 2, 1), start=2)
        }

    @staticmethod
    def _pad_pair(f0: np.ndarray, f1: np.ndarray, pad_h: int) -> np.ndarray:
        _, _, h, w = f0.shape
        imgs = np.empty((1, 6, pad_h, w), dtype=np.float32)
        imgs[:, :3, :h, :] = f0
        imgs[:, 3:, :h, :] = f1
        if pad_h > h:
            imgs[:, :3, h:, :] = f0[:, :, h - 1 : h, :]
            imgs[:, 3:, h:, :] = f1[:, :, h - 1 : h, :]
        return imgs

    def infer_frame_multi(
        self, f0: np.ndarray, f1: np.ndarray, pad_h: int, timesteps: list[float]
    ) -> list[np.ndarray]:
        h = f0.shape[2]
        imgs = self._pad_pair(f0, f1, pad_h)
        outs = []
        for ts in timesteps:
            feeds = {"imgs": imgs, "timestep": np.array([ts], dtype=np.float32), **self.scales}
            (out,) = self.sess.run(["2787"], feeds)
            outs.append(np.clip(out[:, :, :h, :], 0.0, 1.0))
        return outs

    def infer_lr_frame_and_flow_multi(
        self, f0: np.ndarray, f1: np.ndarray, pad_h: int, timesteps: list[float]
    ) -> tuple[list[np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
        """Single-pass LR inference returning both interpolated LR frames and (flow, mask_logits)."""
        h = f0.shape[2]
        imgs = self._pad_pair(f0, f1, pad_h)
        frames = []
        flows = []
        for ts in timesteps:
            feeds = {"imgs": imgs, "timestep": np.array([ts], dtype=np.float32), **self.scales}
            out, flow, mask_logits = self.sess.run(
                ["2787", "onnx::Slice_2553", "onnx::Sigmoid_2552"], feeds
            )
            frames.append(np.clip(out[:, :, :h, :], 0.0, 1.0))
            flows.append((flow[:, :, :h, :], mask_logits[:, :, :h, :]))
        return frames, flows


class HrWarper:
    """Bilinearly upscales LR flow/mask 4x and warps HR keyframes on PyTorch device."""

    def __init__(self, hr_h: int, hr_w: int, device: torch.device):
        self.hr_h = hr_h
        self.hr_w = hr_w
        self.device = device
        ten_h = torch.linspace(-1.0, 1.0, hr_w, device=device).view(1, 1, 1, hr_w).expand(1, 1, hr_h, hr_w)
        ten_v = torch.linspace(-1.0, 1.0, hr_h, device=device).view(1, 1, hr_h, 1).expand(1, 1, hr_h, hr_w)
        self.hr_grid = torch.cat([ten_h, ten_v], dim=1)
        self.norm_x = (hr_w - 1.0) / 2.0
        self.norm_y = (hr_h - 1.0) / 2.0

    @torch.no_grad()
    def warp(
        self,
        f0_hr_t: torch.Tensor,
        f1_hr_t: torch.Tensor,
        flow_lr: np.ndarray,
        mask_logits_lr: np.ndarray,
        align_corners_interp: bool,
    ) -> np.ndarray:
        fl_lr = torch.from_numpy(flow_lr).to(self.device)
        mk_lr = torch.sigmoid(torch.from_numpy(mask_logits_lr).to(self.device))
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

        w0 = F.grid_sample(f0_hr_t, g0, mode="bilinear", padding_mode="border", align_corners=True)
        w1 = F.grid_sample(f1_hr_t, g1, mode="bilinear", padding_mode="border", align_corners=True)
        out = (w0 * mk_hr + w1 * (1.0 - mk_hr)).clamp(0.0, 1.0)
        return (out.squeeze(0).permute(1, 2, 0).cpu().numpy() * 255.0).round().astype(np.uint8)


def load_frames_bgr(video_path: str, max_frames: int) -> list[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")
    frames = []
    while len(frames) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frames.append(frame)
    cap.release()
    return frames


def bgr_to_nchw_f32(bgr: np.ndarray) -> np.ndarray:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    return np.ascontiguousarray(rgb.transpose(2, 0, 1)[None, ...])


def nchw_f32_to_rgb_u8(arr: np.ndarray) -> np.ndarray:
    return (np.clip(arr[0].transpose(1, 2, 0), 0.0, 1.0) * 255.0).round().astype(np.uint8)


def rgb_u8_to_lpips_tensor(rgb_u8: np.ndarray, device: torch.device) -> torch.Tensor:
    t = torch.from_numpy(rgb_u8).to(device=device, dtype=torch.float32)
    return (t.permute(2, 0, 1).unsqueeze(0) / 127.5) - 1.0


def eval_quality_stride(
    lr_nchw: list[np.ndarray],
    ref_rgb: list[np.ndarray],
    sr: OnnxSR,
    rife_180: OnnxRIFE,
    rife_720: OnnxRIFE,
    warper: HrWarper,
    lpips_fn: lpips.LPIPS,
    device: torch.device,
    sr_cache: dict[int, np.ndarray],
    k: int,
):
    stride = k + 1
    timesteps = [j / stride for j in range(1, stride)]
    methods = ["sr_rife", "rife_sr", "hybrid_acFalse", "hybrid_acTrue"]
    acc = {m: {"psnr": [], "ssim": [], "lpips": [], "sharp": []} for m in methods}
    per_t = (
        {m: [{"psnr": [], "ssim": [], "lpips": [], "sharp": []} for _ in range(k)] for m in methods}
        if k == 2
        else None
    )

    indices = list(range(0, len(lr_nchw) - stride, stride))
    t_start = time.perf_counter()

    def get_sr(i: int) -> np.ndarray:
        if i not in sr_cache:
            sr_cache[i] = sr.infer(lr_nchw[i])
        return sr_cache[i]

    for step_num, idx in enumerate(indices, start=1):
        f0_lr = lr_nchw[idx]
        f1_lr = lr_nchw[idx + stride]
        f0_hr = get_sr(idx)
        f1_hr = get_sr(idx + stride)

        f0_hr_t = torch.from_numpy(f0_hr).to(device)
        f1_hr_t = torch.from_numpy(f1_hr).to(device)

        # 1. SR -> RIFE (HR)
        sr_rife_outs = rife_720.infer_frame_multi(f0_hr, f1_hr, 768, timesteps)
        preds_sr_rife = [nchw_f32_to_rgb_u8(o) for o in sr_rife_outs]

        # 2 & 3. LR RIFE (single pass for both RIFE->SR and Hybrid flow/mask)
        lr_mids, lr_flows = rife_180.infer_lr_frame_and_flow_multi(f0_lr, f1_lr, 192, timesteps)
        preds_rife_sr = [nchw_f32_to_rgb_u8(sr.infer(m)) for m in lr_mids]
        preds_hybrid_f = [warper.warp(f0_hr_t, f1_hr_t, fl, mk, False) for fl, mk in lr_flows]
        preds_hybrid_t = [warper.warp(f0_hr_t, f1_hr_t, fl, mk, True) for fl, mk in lr_flows]

        preds = {
            "sr_rife": preds_sr_rife,
            "rife_sr": preds_rife_sr,
            "hybrid_acFalse": preds_hybrid_f,
            "hybrid_acTrue": preds_hybrid_t,
        }

        with torch.no_grad():
            for j in range(k):
                gt = ref_rgb[idx + 1 + j]
                gt_t = rgb_u8_to_lpips_tensor(gt, device)
                for m in methods:
                    p = preds[m][j]
                    psnr_v = float(calc_psnr(gt, p, data_range=255))
                    ssim_v = float(calc_ssim(gt, p, channel_axis=2, data_range=255))
                    lpips_v = float(lpips_fn(rgb_u8_to_lpips_tensor(p, device), gt_t).item())
                    gray = cv2.cvtColor(p, cv2.COLOR_RGB2GRAY)
                    sharp_v = float(cv2.Laplacian(gray, cv2.CV_64F).var())

                    acc[m]["psnr"].append(psnr_v)
                    acc[m]["ssim"].append(ssim_v)
                    acc[m]["lpips"].append(lpips_v)
                    acc[m]["sharp"].append(sharp_v)
                    if per_t is not None:
                        per_t[m][j]["psnr"].append(psnr_v)
                        per_t[m][j]["ssim"].append(ssim_v)
                        per_t[m][j]["lpips"].append(lpips_v)
                        per_t[m][j]["sharp"].append(sharp_v)

        if step_num % 15 == 0 or step_num == len(indices):
            elapsed = time.perf_counter() - t_start
            print(f"  [K={k}] {step_num}/{len(indices)} pairs done ({elapsed:.1f}s)", flush=True)

    summary = {m: {k2: float(np.mean(v2)) for k2, v2 in d.items()} for m, d in acc.items()}
    k2_breakdown = None
    if per_t is not None:
        k2_breakdown = {}
        for m in methods:
            k2_breakdown[f"{m}_t13"] = {k2: float(np.mean(v2)) for k2, v2 in per_t[m][0].items()}
            k2_breakdown[f"{m}_t23"] = {k2: float(np.mean(v2)) for k2, v2 in per_t[m][1].items()}
    return summary, k2_breakdown


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--lr-video", required=True)
    parser.add_argument("--ref-video", required=True)
    parser.add_argument("--frames", type=int, default=300)
    parser.add_argument("--lpips-net", default="alex", choices=["alex", "vgg", "squeeze"])
    parser.add_argument("--cpu-only", action="store_true")
    parser.add_argument("--json-out", default=None)
    args = parser.parse_args()

    device = torch.device("cpu") if args.cpu_only else get_torch_device()
    use_dml = not args.cpu_only

    sr = OnnxSR(os.path.join(MODELS_DIR, "realesr-general-x4v3_320x180.onnx"), use_dml=use_dml)
    rife_180 = OnnxRIFE(os.path.join(MODELS_DIR, "flownet.onnx"), use_dml=use_dml)
    rife_720 = OnnxRIFE(os.path.join(MODELS_DIR, "flownet.onnx"), use_dml=use_dml)
    warper = HrWarper(720, 1280, device)
    lpips_fn = lpips.LPIPS(net=args.lpips_net).to(device).eval()

    print(
        f"PyTorch device: {device} | ORT SR: {sr.sess.get_providers()} | ORT RIFE: {rife_180.sess.get_providers()}",
        flush=True,
    )

    lr_bgr = load_frames_bgr(args.lr_video, args.frames)
    ref_bgr = load_frames_bgr(args.ref_video, args.frames)
    lr_nchw = [bgr_to_nchw_f32(f) for f in lr_bgr]
    ref_rgb = [cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in ref_bgr]
    print(f"Loaded {len(lr_nchw)} LR frames and {len(ref_rgb)} Ref frames.", flush=True)

    sr_cache: dict[int, np.ndarray] = {}
    q_results = {}
    k2_breakdown = None

    for k in (1, 2, 4):
        print(f"\nRunning K={k} (Stride-{k+1}) quality holdout...", flush=True)
        q, bd = eval_quality_stride(
            lr_nchw, ref_rgb, sr, rife_180, rife_720, warper, lpips_fn, device, sr_cache, k
        )
        q_results[str(k)] = q
        if bd is not None:
            k2_breakdown = bd
        print(f"\n=== Quality Holdout K={k} (Stride-{k+1} vs 1280x720 Ref) ===")
        for m, vals in q.items():
            print(
                f"  {m:15s}: PSNR={vals['psnr']:.3f} dB | SSIM={vals['ssim']:.4f} | "
                f"LPIPS({args.lpips_net})={vals['lpips']:.4f} | Sharpness={vals['sharp']:.1f}"
            )

    if k2_breakdown is not None:
        print("\n=== K=2 Per-Timestep Breakdown (t=1/3, t=2/3) ===")
        for key, vals in k2_breakdown.items():
            print(
                f"  {key:20s}: PSNR={vals['psnr']:.3f} dB | SSIM={vals['ssim']:.4f} | "
                f"LPIPS({args.lpips_net})={vals['lpips']:.4f} | Sharpness={vals['sharp']:.1f}"
            )

    if args.json_out:
        payload = {
            "source_video": "STVSR/GH010511.MP4",
            "lr_video": args.lr_video,
            "ref_video": args.ref_video,
            "frames": len(lr_nchw),
            "lpips_net": args.lpips_net,
            "quality": q_results,
            "k2_per_timestep": k2_breakdown,
        }
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
        print(f"\nSaved results to {args.json_out}")


if __name__ == "__main__":
    main()
