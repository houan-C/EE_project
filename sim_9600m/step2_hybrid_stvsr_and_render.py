#!/usr/bin/env python3
"""
step2_hybrid_stvsr_and_render.py — Hybrid STVSR (Real-ESRGAN 4x + LR RIFE Flow -> HR Warp) 與影片渲染評估

對 step1 選出的兩條代表性合成序列 (steady / burst)，分別模擬與渲染：
  1. control       : r=0 (無 FEC), 雙線性放大 1280x720 (無 AI 插幀)
  2. fec_r2        : r=2 (FEC),   雙線性放大 1280x720 (無 AI 插幀)
  3. fec_r2_stvsr  : r=2 (FEC) + 時間對齊自適應 Hybrid STVSR (1280x720 @ 59.94 fps)
並額外計算 ideal_r2_stvsr (0 掉包基準) 作為上限參考。

輸出：
  - sim_9600m/videos/{steady,burst}_{control,fec_r2,fec_r2_stvsr}.mp4  (乾淨無疊字成品)
  - sim_9600m/videos/{steady,burst}_compare_3way.mp4                   (三組並排對比，含上方標籤)
  - sim_9600m/videos/{steady,burst}_compare_control_vs_stvsr.mp4       (r=0 無AI vs r=2 Hybrid STVSR 並排對比)
  - sim_9600m/video_metrics.json, video_metrics.csv, quality_comparison.png
"""

import csv
import json
import math
import os
import shutil
import subprocess
import sys
import time

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import onnxruntime as ort
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageFont

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
WORK_DIR = os.path.join(OUT_DIR, "work")
SR_CACHE_DIR = os.path.join(WORK_DIR, "sr_cache")
MID_CACHE_DIR = os.path.join(WORK_DIR, "mid_cache")
VIDEOS_DIR = os.path.join(OUT_DIR, "videos")
MODELS_DIR = os.path.join(REPO_ROOT, "models")

SRC_VIDEO = os.path.join(REPO_ROOT, "DJI_9600m.MP4")
FFMPEG_EXE = r"C:\Users\jim94\miniconda3\Lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v9.0.2.exe"

LR_W, LR_H, PAD_H = 320, 180, 192
HR_W, HR_H = 1280, 720
PPS = 113
SRC_FPS_60 = 60000.0 / 1001.0
SRC_FPS_30 = 30000.0 / 1001.0
RIFE_DIFF_TH = 60.0
DISPLAY_Q_MAX_60 = 14  # 約 0.23 秒，防止排隊累積造成額外延遲


# ---------------------------------------------------------------------------
# Hybrid STVSR 推論引擎 (ONNX DirectML/CPU + PyTorch XPU/CPU HR Warp)
# ---------------------------------------------------------------------------
class HybridSTVSR:
    def __init__(self):
        avail = ort.get_available_providers()
        prov = ["DmlExecutionProvider", "CPUExecutionProvider"] if "DmlExecutionProvider" in avail else ["CPUExecutionProvider"]

        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.sr_sess = ort.InferenceSession(os.path.join(MODELS_DIR, "realesr-general-x4v3_320x180.onnx"), so, providers=prov)
        self.sr_in_name = self.sr_sess.get_inputs()[0].name

        self.flow_sess = ort.InferenceSession(os.path.join(MODELS_DIR, "flownet.onnx"), so, providers=prov)
        self.flow_outs = ["onnx::Slice_2553", "onnx::Sigmoid_2552"]
        self.scales = {f"onnx::Cast_{i}": np.array(s, dtype=np.int64) for i, s in enumerate((16, 8, 4, 2, 1), start=2)}

        self.device = torch.device("xpu" if hasattr(torch, "xpu") and torch.xpu.is_available() else "cpu")
        ten_h = torch.linspace(-1.0, 1.0, HR_W, device=self.device).view(1, 1, 1, HR_W).expand(1, 1, HR_H, HR_W)
        ten_v = torch.linspace(-1.0, 1.0, HR_H, device=self.device).view(1, 1, HR_H, 1).expand(1, 1, HR_H, HR_W)
        self.hr_grid = torch.cat([ten_h, ten_v], dim=1)
        self.norm_x = (HR_W - 1.0) / 2.0
        self.norm_y = (HR_H - 1.0) / 2.0

        self.t_sr = 0.0
        self.t_flow = 0.0
        self.t_warp = 0.0
        self.n_sr = 0
        self.n_mid = 0
        print(f"[HybridSTVSR] ONNX providers={self.sr_sess.get_providers()}, Warp device={self.device}")

    @staticmethod
    def _bgr_to_chw01(bgr: np.ndarray) -> np.ndarray:
        return np.ascontiguousarray(bgr[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0

    @staticmethod
    def _rgb01_to_bgr_u8(rgb_t: torch.Tensor) -> np.ndarray:
        rgb = (rgb_t.squeeze(0).permute(1, 2, 0).clamp(0.0, 1.0) * 255.0).round().byte().cpu().numpy()
        return np.ascontiguousarray(rgb[:, :, ::-1])

    def run_sr_bgr(self, lr_bgr: np.ndarray) -> np.ndarray:
        """對單張 320x180 BGR 幀做 4x SR，回傳 1280x720 BGR uint8。"""
        t0 = time.perf_counter()
        inp = self._bgr_to_chw01(lr_bgr)
        out = self.sr_sess.run(None, {self.sr_in_name: inp})[0]
        rgb = np.clip(out[0].transpose(1, 2, 0), 0.0, 1.0)
        bgr_u8 = np.ascontiguousarray((rgb[:, :, ::-1] * 255.0).round().astype(np.uint8))
        self.t_sr += time.perf_counter() - t0
        self.n_sr += 1
        return bgr_u8

    def get_sr_cached(self, idx: int, dec_frames: np.ndarray) -> np.ndarray:
        p = os.path.join(SR_CACHE_DIR, f"sr_{idx:04d}.npy")
        if os.path.exists(p):
            return np.load(p)
        hr = self.run_sr_bgr(dec_frames[idx])
        np.save(p, hr)
        return hr

    def _hr_bgr_to_tensor(self, hr_bgr: np.ndarray) -> torch.Tensor:
        rgb = np.ascontiguousarray(hr_bgr[:, :, ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.0
        return torch.from_numpy(rgb).to(self.device)

    def run_hybrid_interp(self, idx_a: int, idx_b: int, timesteps: list[float], dec_frames: np.ndarray) -> dict[float, np.ndarray]:
        """計算 (idx_a, idx_b) 在指定 timesteps 的 Hybrid 插幀 (1280x720 BGR uint8)。"""
        # 檢查哪些 timesteps 已經快取
        res = {}
        todo_ts = []
        for ts in timesteps:
            key = f"mid_{idx_a:04d}_{idx_b:04d}_{int(round(ts * 10000)):04d}.npy"
            p = os.path.join(MID_CACHE_DIR, key)
            if os.path.exists(p):
                res[ts] = np.load(p)
            else:
                todo_ts.append(ts)
        if not todo_ts:
            return res

        # 準備 LR pair input (1, 6, 192, 320)
        f0_lr = self._bgr_to_chw01(dec_frames[idx_a])[0]
        f1_lr = self._bgr_to_chw01(dec_frames[idx_b])[0]
        imgs = np.zeros((1, 6, PAD_H, LR_W), dtype=np.float32)
        imgs[0, :3, :LR_H] = f0_lr
        imgs[0, 3:, :LR_H] = f1_lr
        imgs[0, :3, LR_H:] = f0_lr[:, LR_H - 1 : LR_H, :]
        imgs[0, 3:, LR_H:] = f1_lr[:, LR_H - 1 : LR_H, :]

        # 載入 HR 關鍵幀並搬至 XPU/CPU
        f0_hr_t = self._hr_bgr_to_tensor(self.get_sr_cached(idx_a, dec_frames))
        f1_hr_t = self._hr_bgr_to_tensor(self.get_sr_cached(idx_b, dec_frames))

        for ts in todo_ts:
            t0 = time.perf_counter()
            feed = dict(imgs=imgs, timestep=np.array([ts], dtype=np.float32), **self.scales)
            flow_lr_np, mask_logits_np = self.flow_sess.run(self.flow_outs, feed)
            t1 = time.perf_counter()
            self.t_flow += t1 - t0

            fl_lr = torch.from_numpy(flow_lr_np[:, :, :LR_H, :]).to(self.device)
            mk_lr = torch.sigmoid(torch.from_numpy(mask_logits_np[:, :, :LR_H, :]).to(self.device))

            # 4x bilinear upscale (align_corners=True, 依據 stvsr_report.tex 最佳設定)
            fl_hr = F.interpolate(fl_lr, size=(HR_H, HR_W), mode="bilinear", align_corners=True) * 4.0
            mk_hr = F.interpolate(mk_lr, size=(HR_H, HR_W), mode="bilinear", align_corners=True)

            g0 = torch.cat(
                [self.hr_grid[:, 0:1] + fl_hr[:, 0:1] / self.norm_x, self.hr_grid[:, 1:2] + fl_hr[:, 1:2] / self.norm_y],
                dim=1,
            ).permute(0, 2, 3, 1)
            g1 = torch.cat(
                [self.hr_grid[:, 0:1] + fl_hr[:, 2:3] / self.norm_x, self.hr_grid[:, 1:2] + fl_hr[:, 3:4] / self.norm_y],
                dim=1,
            ).permute(0, 2, 3, 1)

            w0 = F.grid_sample(f0_hr_t, g0, mode="bilinear", padding_mode="border", align_corners=True)
            w1 = F.grid_sample(f1_hr_t, g1, mode="bilinear", padding_mode="border", align_corners=True)
            out_t = (w0 * mk_hr + w1 * (1.0 - mk_hr)).clamp(0.0, 1.0)
            if self.device.type == "xpu":
                torch.xpu.synchronize()
            self.t_warp += time.perf_counter() - t1
            self.n_mid += 1

            out_bgr = self._rgb01_to_bgr_u8(out_t)
            key = f"mid_{idx_a:04d}_{idx_b:04d}_{int(round(ts * 10000)):04d}.npy"
            np.save(os.path.join(MID_CACHE_DIR, key), out_bgr)
            res[ts] = out_bgr
        return res


# ---------------------------------------------------------------------------
# 排程與 59.94 Hz 顯示時間軸規劃
# ---------------------------------------------------------------------------
def schedule_tx(k_arr: np.ndarray, r: int, total_slots: int):
    U = len(k_arr)
    avail = (np.arange(U) * 2 + 1) / SRC_FPS_30
    out = []
    t, cur, last = 0.0, 0, -1
    while True:
        local = int(np.searchsorted(avail, t, side="right")) - 1
        if local <= last:
            u = last + 1
            if u >= U:
                break
            t = float(avail[u])
        else:
            u = local
            if u >= U:
                break
        s = max(cur, math.ceil(t * PPS - 1e-9))
        n_pkt = int(k_arr[u]) + r
        if s + n_pkt > total_slots:
            break
        out.append((u, s, n_pkt))
        cur = s + n_pkt
        t = cur / PPS
        last = u
    return out


def build_display_plan(mask: np.ndarray, k_arr: np.ndarray, r: int, use_stvsr: bool, dec_frames: np.ndarray, n_ticks_60: int):
    """
    建立 59.94 Hz 顯示時間軸規劃：
      - 若 use_stvsr=False: 每個解碼幀佔 2 個 59.94Hz tick (相當於 29.97 fps 正常播放)
      - 若 use_stvsr=True :
          相鄰抵達解碼幀 idx_a -> idx_b (29.97 fps 間隔 gap_30 = idx_b - idx_a):
            - 若 mean(absdiff) < 60:
                gap_30 <= 4 -> 插入 K = 2*gap_30 - 1 張均勻 timesteps (正常相鄰即 K=1, t=0.5)
                gap_30 > 4  -> 插入 K = 3 張過渡幀 (t=0.25, 0.5, 0.75) 避免突發掉包恢復時產生過大延遲
            - 再放入 ('dec', idx_b)
    """
    sched = schedule_tx(k_arr, r, len(mask))
    cs = np.concatenate(([0], np.cumsum(mask, dtype=np.int32)))

    arrivals = []  # (arrival_time_s, tx_frame_idx)
    blocks_ok = 0
    for u, s, n_pkt in sched:
        if cs[s + n_pkt] - cs[s] <= r:
            blocks_ok += 1
            tc = float((s + n_pkt) / PPS)
            arrivals.append((tc, 2 * u))
            arrivals.append((tc, 2 * u + 1))

    disp_q = []
    contents = []
    cid_map = {}

    def get_cid(item):
        if item not in cid_map:
            cid_map[item] = len(contents)
            contents.append(item)
        return cid_map[item]

    ticks = [-1] * n_ticks_60
    new_flags = [False] * n_ticks_60
    prev_idx = None
    cur_cid = -1
    ai_i = 0
    n_mid_inserted = 0
    n_disp_drops = 0

    for j in range(n_ticks_60):
        tj = j / SRC_FPS_60
        while ai_i < len(arrivals) and arrivals[ai_i][0] <= tj:
            idx = arrivals[ai_i][1]
            if not use_stvsr:
                # 29.97 fps -> 59.94 Hz 顯示各佔 2 ticks
                c = get_cid(("dec", idx))
                disp_q.append(c)
                disp_q.append(c)
            else:
                if prev_idx is not None:
                    diff = float(np.mean(cv2.absdiff(dec_frames[prev_idx], dec_frames[idx])))
                    gap_30 = idx - prev_idx
                    if diff < RIFE_DIFF_TH and gap_30 >= 1:
                        K = (2 * gap_30 - 1) if gap_30 <= 4 else 3
                        for m in range(1, K + 1):
                            ts = round(m / (K + 1), 4)
                            disp_q.append(get_cid(("mid", prev_idx, idx, ts)))
                            n_mid_inserted += 1
                disp_q.append(get_cid(("dec", idx)))
                prev_idx = idx
            ai_i += 1

        if disp_q:
            nxt = disp_q.pop(0)
            while len(disp_q) > DISPLAY_Q_MAX_60:
                nxt = disp_q.pop(0)
                n_disp_drops += 1
            if nxt != cur_cid:
                new_flags[j] = True
            cur_cid = nxt
        ticks[j] = cur_cid

    # 統計凍結與有效顯示 FPS
    T = n_ticks_60 / SRC_FPS_60
    runs = []
    cur_run = 0
    for nw in new_flags:
        if nw:
            if cur_run > 0:
                runs.append(cur_run)
            cur_run = 0
        else:
            cur_run += 1
    if cur_run > 0:
        runs.append(cur_run)
    runs_s = np.array(runs, dtype=np.float64) / SRC_FPS_60 if runs else np.array([0.0])

    shown = [contents[ticks[j]] for j in range(n_ticks_60) if new_flags[j] and ticks[j] >= 0]
    n_shown_mid = sum(1 for c in shown if c[0] == "mid")
    n_shown_dec = len(shown) - n_shown_mid

    return dict(
        r=r,
        use_stvsr=use_stvsr,
        blocks_sent=len(sched),
        blocks_ok=blocks_ok,
        block_sr_pct=float(100.0 * blocks_ok / len(sched)) if sched else 0.0,
        decoded_frames=len(arrivals),
        mid_inserted=n_mid_inserted,
        disp_drops=n_disp_drops,
        new_display_frames=int(sum(new_flags)),
        shown_decoded=n_shown_dec,
        shown_stvsr_mid=n_shown_mid,
        effective_display_fps=float(sum(new_flags) / T),
        freeze_longest_s=float(runs_s.max()) if len(runs_s) else 0.0,
        freeze_ge1s_s=float(runs_s[runs_s >= 1.0].sum()),
        freeze_ge05s_s=float(runs_s[runs_s >= 0.5].sum()),
        ticks=ticks,
        new_flags=new_flags,
        contents=contents,
    )


# ---------------------------------------------------------------------------
# GPU 批次 PSNR / SSIM 計算 (與 skimage win_size=7 box filter 一致)
# ---------------------------------------------------------------------------
def batch_psnr_ssim(ref_list: list[np.ndarray], pred_list: list[np.ndarray], device: torch.device, batch_size: int = 16):
    """回傳 (psnr_list, ssim_list)，與 skimage structural_similarity(win_size=7) 誤差 < 1e-5。"""
    psnrs, ssims = [], []
    C1 = (0.01 * 255.0) ** 2
    C2 = (0.03 * 255.0) ** 2
    n = len(ref_list)
    for st in range(0, n, batch_size):
        ed = min(n, st + batch_size)
        r_np = np.stack(ref_list[st:ed])[:, :, :, ::-1].transpose(0, 3, 1, 2)
        p_np = np.stack(pred_list[st:ed])[:, :, :, ::-1].transpose(0, 3, 1, 2)
        x = torch.from_numpy(np.ascontiguousarray(r_np)).to(device=device, dtype=torch.float32)
        y = torch.from_numpy(np.ascontiguousarray(p_np)).to(device=device, dtype=torch.float32)

        mse = ((x - y) ** 2).mean(dim=(1, 2, 3))
        b_psnr = torch.where(mse > 0, 10.0 * torch.log10((255.0 * 255.0) / mse), torch.full_like(mse, 100.0))

        mu1 = F.avg_pool2d(x, 7, 1)
        mu2 = F.avg_pool2d(y, 7, 1)
        s1 = F.avg_pool2d(x * x, 7, 1) - mu1 * mu1
        s2 = F.avg_pool2d(y * y, 7, 1) - mu2 * mu2
        s12 = F.avg_pool2d(x * y, 7, 1) - mu1 * mu2
        num = (2.0 * mu1 * mu2 + C1) * (2.0 * s12 + C2)
        den = (mu1 * mu1 + mu2 * mu2 + C1) * (s1 + s2 + C2)
        b_ssim = (num / den).mean(dim=(1, 2, 3))

        psnrs.extend(b_psnr.cpu().tolist())
        ssims.extend(b_ssim.cpu().tolist())
    return psnrs, ssims


# ---------------------------------------------------------------------------
# 影片渲染、Ground Truth 指標計算與並排合成
# ---------------------------------------------------------------------------
def load_gt_720p() -> list[np.ndarray]:
    """讀取 DJI_9600m.MP4 全部 1163 幀並縮放為 1280x720 作為 59.94 fps Ground Truth。"""
    cap = cv2.VideoCapture(SRC_VIDEO)
    gt = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        gt.append(cv2.resize(f, (HR_W, HR_H), interpolation=cv2.INTER_AREA))
    cap.release()
    print(f"[GT] 已載入 {len(gt)} 幀 {HR_W}x{HR_H} @ 59.94 fps 參考畫面")
    return gt


def precompute_stvsr_for_plans(plans: list[dict], dec_frames: np.ndarray, stvsr: HybridSTVSR):
    """預先批次計算所有 plan 需要的 SR 與 Hybrid 插幀並快取。"""
    sr_indices = set()
    pair_ts = {}
    for P in plans:
        if not P["use_stvsr"]:
            continue
        for c in P["contents"]:
            if c[0] == "dec":
                sr_indices.add(c[1])
            elif c[0] == "mid":
                sr_indices.add(c[1])
                sr_indices.add(c[2])
                pair_ts.setdefault((c[1], c[2]), set()).add(c[3])

    print(f"[STVSR 快取] 需要 SR 關鍵幀 {len(sr_indices)} 張, 插幀對 {len(pair_ts)} 組")
    for idx in sorted(sr_indices):
        stvsr.get_sr_cached(idx, dec_frames)
    for (a, b), ts_set in sorted(pair_ts.items()):
        stvsr.run_hybrid_interp(a, b, sorted(ts_set), dec_frames)


def render_clean_and_eval(trace_name: str, group_name: str, plan: dict, dec_frames: np.ndarray, gt_720: list[np.ndarray], device: torch.device):
    """渲染乾淨無疊字成品影片，同時以 GPU 批次計算 viewer / quality PSNR, SSIM, Sharpness。"""
    out_mp4 = os.path.join(VIDEOS_DIR, f"{trace_name}_{group_name}.mp4")
    enc = subprocess.Popen(
        [
            FFMPEG_EXE, "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{HR_W}x{HR_H}", "-r", "60000/1001", "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "16", "-pix_fmt", "yuv420p", out_mp4,
        ],
        stdin=subprocess.PIPE,
    )

    ticks = plan["ticks"]
    new_flags = plan["new_flags"]
    contents = plan["contents"]
    use_stvsr = plan["use_stvsr"]
    n_ticks = len(ticks)

    black = np.zeros((HR_H, HR_W, 3), dtype=np.uint8)

    def fetch_img(cid: int) -> np.ndarray:
        if cid < 0:
            return black
        c = contents[cid]
        if not use_stvsr:
            return cv2.resize(dec_frames[c[1]], (HR_W, HR_H), interpolation=cv2.INTER_LINEAR)
        if c[0] == "dec":
            return np.load(os.path.join(SR_CACHE_DIR, f"sr_{c[1]:04d}.npy"))
        key = f"mid_{c[1]:04d}_{c[2]:04d}_{int(round(c[3] * 10000)):04d}.npy"
        return np.load(os.path.join(MID_CACHE_DIR, key))

    def gt_idx_for_content(cid: int, tick_j: int) -> int:
        if cid < 0:
            return tick_j
        c = contents[cid]
        if c[0] == "dec":
            return min(len(gt_720) - 1, 2 * c[1])
        a, b, ts = c[1], c[2], c[3]
        return min(len(gt_720) - 1, int(round(2.0 * (a + ts * (b - a)))))

    # 邊寫入 ffmpeg 邊累積小批次到 GPU 算 PSNR/SSIM (不佔過多 RAM)
    viewer_psnr, viewer_ssim = [], []
    qual_psnr, qual_ssim, qual_sharp = [], [], []
    v_ref_buf, v_pred_buf = [], []
    q_ref_buf, q_pred_buf = [], []

    last_cid = None
    last_img = None

    for j in range(n_ticks):
        cid = ticks[j]
        if cid != last_cid:
            last_img = fetch_img(cid)
            last_cid = cid
        enc.stdin.write(last_img.tobytes())

        v_ref_buf.append(gt_720[j])
        v_pred_buf.append(last_img)
        if len(v_ref_buf) >= 16:
            bp, bs = batch_psnr_ssim(v_ref_buf, v_pred_buf, device, 16)
            viewer_psnr.extend(bp)
            viewer_ssim.extend(bs)
            v_ref_buf.clear()
            v_pred_buf.clear()

        if new_flags[j] and cid >= 0:
            q_ref_buf.append(gt_720[gt_idx_for_content(cid, j)])
            q_pred_buf.append(last_img)
            gray = cv2.cvtColor(last_img, cv2.COLOR_BGR2GRAY)
            qual_sharp.append(float(cv2.Laplacian(gray, cv2.CV_64F).var()))
            if len(q_ref_buf) >= 16:
                bp, bs = batch_psnr_ssim(q_ref_buf, q_pred_buf, device, 16)
                qual_psnr.extend(bp)
                qual_ssim.extend(bs)
                q_ref_buf.clear()
                q_pred_buf.clear()

    if v_ref_buf:
        bp, bs = batch_psnr_ssim(v_ref_buf, v_pred_buf, device, 16)
        viewer_psnr.extend(bp)
        viewer_ssim.extend(bs)
    if q_ref_buf:
        bp, bs = batch_psnr_ssim(q_ref_buf, q_pred_buf, device, 16)
        qual_psnr.extend(bp)
        qual_ssim.extend(bs)

    enc.stdin.close()
    enc.wait()
    if enc.returncode != 0:
        raise RuntimeError(f"ffmpeg 寫入失敗: {out_mp4}")

    metrics = dict(
        trace=trace_name,
        group=group_name,
        r=plan["r"],
        use_stvsr=use_stvsr,
        blocks_sent=plan["blocks_sent"],
        blocks_ok=plan["blocks_ok"],
        block_sr_pct=plan["block_sr_pct"],
        decoded_frames=plan["decoded_frames"],
        shown_decoded=plan["shown_decoded"],
        shown_stvsr_mid=plan["shown_stvsr_mid"],
        new_display_frames=plan["new_display_frames"],
        effective_display_fps=plan["effective_display_fps"],
        freeze_longest_s=plan["freeze_longest_s"],
        freeze_ge1s_s=plan["freeze_ge1s_s"],
        freeze_ge05s_s=plan["freeze_ge05s_s"],
        viewer_psnr_db=float(np.mean(viewer_psnr)),
        viewer_ssim=float(np.mean(viewer_ssim)),
        quality_psnr_db=float(np.mean(qual_psnr)) if qual_psnr else 0.0,
        quality_ssim=float(np.mean(qual_ssim)) if qual_ssim else 0.0,
        quality_sharpness=float(np.mean(qual_sharp)) if qual_sharp else 0.0,
        video_path=out_mp4,
    )
    print(
        f"  [{trace_name}/{group_name}] 新顯示={metrics['new_display_frames']} ({metrics['effective_display_fps']:.2f} fps, "
        f"插幀={metrics['shown_stvsr_mid']}) | 最長凍結={metrics['freeze_longest_s']:.3f}s | "
        f"觀看端 PSNR={metrics['viewer_psnr_db']:.2f}dB SSIM={metrics['viewer_ssim']:.4f} | "
        f"畫質 PSNR={metrics['quality_psnr_db']:.2f}dB SSIM={metrics['quality_ssim']:.4f} 銳利度={metrics['quality_sharpness']:.1f}",
        flush=True,
    )
    return metrics


def make_labeled_side_by_side(trace_name: str, trace_subtitle: str):
    """製作加註標籤的並排對比影片 (僅並排影片加標籤，單支成品影片保持無疊字)。"""
    p_ctrl = os.path.join(VIDEOS_DIR, f"{trace_name}_control.mp4")
    p_fec = os.path.join(VIDEOS_DIR, f"{trace_name}_fec_r2.mp4")
    p_stvsr = os.path.join(VIDEOS_DIR, f"{trace_name}_fec_r2_stvsr.mp4")

    # 1. 三組並排: 1920x420 (每個面板 640x360 + 頂部 60px 標題列)
    out_3way = os.path.join(VIDEOS_DIR, f"{trace_name}_compare_3way.mp4")
    caps = [cv2.VideoCapture(p) for p in (p_ctrl, p_fec, p_stvsr)]
    enc3 = subprocess.Popen(
        [
            FFMPEG_EXE, "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x420", "-r", "60000/1001", "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", out_3way,
        ],
        stdin=subprocess.PIPE,
    )
    # 預繪製靜態標題列
    try:
        font_title = ImageFont.truetype("C:/Windows/Fonts/msjh.ttc", 24)
        font_sub = ImageFont.truetype("C:/Windows/Fonts/msjh.ttc", 18)
    except Exception:
        font_title = ImageFont.load_default()
        font_sub = ImageFont.load_default()

    header = Image.new("RGB", (1920, 60), (20, 24, 30))
    draw = ImageDraw.Draw(header)
    labels = [
        ("Control: H.265 GOP2, r=0 (無 FEC / Bilinear)", (235, 110, 100)),
        ("FEC Only: H.265 GOP2, r=2 (Bilinear)", (245, 200, 90)),
        ("FEC (r=2) + Hybrid STVSR (4x SR + 59.94fps 插幀)", (95, 225, 145)),
    ]
    for idx_p, (txt, col) in enumerate(labels):
        draw.text((idx_p * 640 + 18, 8), txt, font=font_title, fill=col)
    draw.text((18, 36), trace_subtitle, font=font_sub, fill=(195, 205, 215))
    header_bgr = np.asarray(header)[:, :, ::-1]

    while True:
        frames = [c.read()[1] for c in caps]
        if any(f is None for f in frames):
            break
        row = np.hstack([cv2.resize(f, (640, 360), interpolation=cv2.INTER_AREA) for f in frames])
        canvas = np.vstack([header_bgr, row])
        enc3.stdin.write(canvas.tobytes())
    enc3.stdin.close()
    enc3.wait()
    for c in caps:
        c.release()

    # 2. 雙組大畫面並排: Control vs FEC(r=2)+Hybrid STVSR (1920x600: 兩個 960x540 + 頂部 60px 標籤)
    out_2way = os.path.join(VIDEOS_DIR, f"{trace_name}_compare_control_vs_stvsr.mp4")
    c0, c2 = cv2.VideoCapture(p_ctrl), cv2.VideoCapture(p_stvsr)
    enc2 = subprocess.Popen(
        [
            FFMPEG_EXE, "-v", "error", "-y",
            "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", "1920x600", "-r", "60000/1001", "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p", out_2way,
        ],
        stdin=subprocess.PIPE,
    )
    h2 = Image.new("RGB", (1920, 60), (20, 24, 30))
    d2 = ImageDraw.Draw(h2)
    d2.text((24, 8), "對照組: H.265 GOP2 (CRF=38), r=0 無 FEC, Bilinear 放大", font=font_title, fill=(235, 110, 100))
    d2.text((984, 8), "優化組: H.265 GOP2 (CRF=38) + FEC(r=2) + Hybrid STVSR (59.94 fps)", font=font_title, fill=(95, 225, 145))
    d2.text((24, 36), trace_subtitle, font=font_sub, fill=(195, 205, 215))
    h2_bgr = np.asarray(h2)[:, :, ::-1]

    while True:
        f0, f2 = c0.read()[1], c2.read()[1]
        if f0 is None or f2 is None:
            break
        row = np.hstack([cv2.resize(f0, (960, 540), interpolation=cv2.INTER_AREA),
                         cv2.resize(f2, (960, 540), interpolation=cv2.INTER_AREA)])
        enc2.stdin.write(np.vstack([h2_bgr, row]).tobytes())
    enc2.stdin.close()
    enc2.wait()
    c0.release()
    c2.release()
    print(f"  [{trace_name}] 已產生並排對比影片: {os.path.basename(out_3way)}, {os.path.basename(out_2way)}")


def plot_quality_comparison(all_metrics: list[dict]):
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    traces = ["steady", "burst"]
    groups = ["control", "fec_r2", "fec_r2_stvsr"]
    g_labels = ["Control (r=0, 無AI)", "FEC (r=2, 無AI)", "FEC (r=2) + Hybrid STVSR"]
    colors = ["#e74c3c", "#f39c12", "#27ae60"]

    lookup = {(m["trace"], m["group"]): m for m in all_metrics}
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.5))
    specs = [
        ("effective_display_fps", "有效顯示 FPS (59.94 Hz)"),
        ("viewer_ssim", "觀看端 SSIM (vs 59.94fps GT)"),
        ("quality_psnr_db", "畫質 PSNR (dB, vs GT)"),
        ("quality_sharpness", "畫面銳利度 Var(Laplacian)"),
    ]
    x = np.arange(len(traces))
    w = 0.25
    for ax, (key, title) in zip(axes, specs):
        for gi, (g, gl, col) in enumerate(zip(groups, g_labels, colors)):
            vals = [lookup[(t, g)][key] for t in traces]
            bars = ax.bar(x + (gi - 1) * w, vals, width=w, label=gl, color=col, alpha=0.88)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.2f}" if v < 100 else f"{v:.1f}",
                        ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels(["Steady (平穩段)", "Burst (突發掉包段)"])
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)
    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle("9600m 實測分佈傳輸 + Hybrid STVSR 畫質與流暢度對比", fontsize=12)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "quality_comparison.png"), dpi=160)
    plt.close(fig)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-cache", action="store_true")
    args = ap.parse_args()

    os.makedirs(SR_CACHE_DIR, exist_ok=True)
    os.makedirs(MID_CACHE_DIR, exist_ok=True)
    os.makedirs(VIDEOS_DIR, exist_ok=True)

    dec_frames = np.load(os.path.join(WORK_DIR, "decoded_320x180.npy"))
    block_info = json.load(open(os.path.join(WORK_DIR, "blocks.json")))
    k_arr = np.array([b["k"] for b in block_info], dtype=np.int32)
    rep_traces = json.load(open(os.path.join(WORK_DIR, "rep_traces.json")))
    gt_720 = load_gt_720p()
    n_ticks_60 = len(gt_720)

    # 規劃所有模擬情境
    plans = {}
    for tname in ("steady", "burst"):
        mask = np.frombuffer(rep_traces[tname]["mask_bits"].encode(), dtype=np.uint8) - ord("0")
        plans[(tname, "control")] = build_display_plan(mask, k_arr, 0, False, dec_frames, n_ticks_60)
        plans[(tname, "fec_r2")] = build_display_plan(mask, k_arr, 2, False, dec_frames, n_ticks_60)
        plans[(tname, "fec_r2_stvsr")] = build_display_plan(mask, k_arr, 2, True, dec_frames, n_ticks_60)

    # 理想無掉包基準
    zero_mask = np.zeros(len(rep_traces["steady"]["mask_bits"]), dtype=np.uint8)
    plans[("ideal_noloss", "fec_r2_stvsr")] = build_display_plan(zero_mask, k_arr, 2, True, dec_frames, n_ticks_60)

    # 執行 Hybrid STVSR 推論並快取
    stvsr = HybridSTVSR()
    t_ai0 = time.perf_counter()
    precompute_stvsr_for_plans(list(plans.values()), dec_frames, stvsr)
    ai_total_s = time.perf_counter() - t_ai0
    print(
        f"[STVSR 推論耗時] SR {stvsr.n_sr}張 ({stvsr.t_sr:.1f}s, {1000*stvsr.t_sr/max(1,stvsr.n_sr):.1f}ms/張) | "
        f"Flow {stvsr.n_mid}張 ({stvsr.t_flow:.1f}s, {1000*stvsr.t_flow/max(1,stvsr.n_mid):.1f}ms/張) | "
        f"HR Warp ({stvsr.t_warp:.1f}s, {1000*stvsr.t_warp/max(1,stvsr.n_mid):.1f}ms/張) | 總計={ai_total_s:.1f}s"
    )

    # 渲染乾淨成品影片與計算指標
    all_metrics = []
    for tname in ("steady", "burst"):
        print(f"\n=== 渲染與評估: {tname} (trial #{rep_traces[tname]['trial']}, PSR={rep_traces[tname]['summary']['channel_psr_pct']:.2f}%) ===", flush=True)
        for gname in ("control", "fec_r2", "fec_r2_stvsr"):
            m = render_clean_and_eval(tname, gname, plans[(tname, gname)], dec_frames, gt_720, stvsr.device)
            all_metrics.append(m)
        sub = (
            f"9600m 合成通道 ({tname}, trial #{rep_traces[tname]['trial']}) | "
            f"PSR={rep_traces[tname]['summary']['channel_psr_pct']:.2f}% | "
            f"最低秒 PSR={rep_traces[tname]['summary']['min_sec_psr_pct']:.1f}%"
        )
        make_labeled_side_by_side(tname, sub)

    # 額外評估理想不掉包上限 (僅算指標與影片)
    print("\n=== 理想無掉包上限 (ideal_noloss / fec_r2_stvsr) ===", flush=True)
    m_ideal = render_clean_and_eval("ideal_noloss", "fec_r2_stvsr", plans[("ideal_noloss", "fec_r2_stvsr")], dec_frames, gt_720, stvsr.device)
    all_metrics.append(m_ideal)

    # 儲存報表與圖表
    json.dump(
        dict(
            stvsr_timing=dict(
                sr_count=stvsr.n_sr, sr_total_s=stvsr.t_sr, sr_ms_per_frame=1000 * stvsr.t_sr / max(1, stvsr.n_sr),
                mid_count=stvsr.n_mid, flow_total_s=stvsr.t_flow, flow_ms_per_frame=1000 * stvsr.t_flow / max(1, stvsr.n_mid),
                warp_total_s=stvsr.t_warp, warp_ms_per_frame=1000 * stvsr.t_warp / max(1, stvsr.n_mid),
            ),
            metrics=all_metrics,
        ),
        open(os.path.join(OUT_DIR, "video_metrics.json"), "w", encoding="utf-8"),
        indent=2,
        ensure_ascii=False,
    )
    with open(os.path.join(OUT_DIR, "video_metrics.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(all_metrics[0].keys()))
        w.writeheader()
        w.writerows(all_metrics)

    plot_quality_comparison([m for m in all_metrics if m["trace"] in ("steady", "burst")])

    if not args.keep_cache:
        shutil.rmtree(SR_CACHE_DIR, ignore_errors=True)
        shutil.rmtree(MID_CACHE_DIR, ignore_errors=True)
        print("[清理] 已移除暫存 sr_cache / mid_cache")


if __name__ == "__main__":
    main()
