#!/usr/bin/env python3
"""
step1_prepare_and_mc.py — 9600m 實測分佈模擬 (H.265 GOP2, CRF=38, FEC r=2 vs r=0)

步驟：
  1. 讀取 DJI_9600m.MP4 (2720x1530, 59.94 fps, 1163 frames)，降取樣為 29.97 fps (582 frames = 291 GOP2 區塊)
     並縮放至 320x180 (INTER_AREA)。
  2. 使用與 v4.1 TX_H265_FEC.py (高流暢模式) 完全相同的 libx265 參數編碼：
     ultrafast, zerolatency, CRF=38, keyint=2, min-keyint=2, bframes=0, scenecut=0, info=0。
  3. 依 Annex B NAL 切分 Access Unit，計算每幀位元組大小與 FEC 資料包數 k = ceil((I+40+P+40)/222)，
     並逐一驗證每組 (I+P) 加上參數集後可獨立解碼，且解碼結果與整條串流完全一致。
  4. 讀取 results/test_20261206_021812 的 per_second.csv 與 bursts.csv，建立兩階段經驗抽樣通道模型：
     - Stage 1: 每秒從 per_second.csv (150 秒) 抽樣該秒掉包數 d_s
     - Stage 2: 依 bursts.csv 經驗 burst 長度分佈將 d_s 個掉包無重疊放入 113 個時槽
  5. 執行 N=200 次 Monte Carlo 模擬，比較 r=0 (無 FEC) 與 r=2 (FEC r=2)，輸出統計報表、圖表與 2 條代表性序列：
     - steady: 不含嚴重突發掉包秒 (min_sec_psr >= 90%) 的代表性序列
     - burst : 含有嚴重突發掉包秒 (min_sec_psr < 90%) 的代表性序列
"""

import csv
import json
import math
import os
import subprocess
import sys
import tempfile

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
WORK_DIR = os.path.join(OUT_DIR, "work")

SRC_VIDEO = os.path.join(REPO_ROOT, "DJI_9600m.MP4")
MEAS_DIR = os.path.join(REPO_ROOT, "results", "test_20261206_021812")
FFMPEG_EXE = r"C:\Users\jim94\miniconda3\Lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v9.0.2.exe"

sys.path.insert(0, os.path.join(REPO_ROOT, "v4.1"))
import h265fec_common as C  # noqa: E402

W, H = 320, 180
CRF = 38
GOP = 2
PPS = 113
PAY = 222
OVH = 40
SRC_FPS_60 = 60000.0 / 1001.0
SRC_FPS_30 = 30000.0 / 1001.0
N_MC = 200
SEED = 20261207


def extract_tx_frames():
    """從 DJI_9600m.MP4 擷取偶數幀 (29.97 fps) 並縮放至 320x180 (INTER_AREA)。"""
    cap = cv2.VideoCapture(SRC_VIDEO)
    if not cap.isOpened():
        raise RuntimeError(f"無法開啟來源影片: {SRC_VIDEO}")
    orig_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    orig_fps = float(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    tx_frames = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if idx % 2 == 0:
            tx_frames.append(cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA))
        idx += 1
    cap.release()

    # GOP=2 需要偶數張幀 (I+P 成對)
    if len(tx_frames) % 2 == 1:
        tx_frames = tx_frames[:-1]
    arr = np.ascontiguousarray(np.stack(tx_frames), dtype=np.uint8)
    np.save(os.path.join(WORK_DIR, "tx_320x180_2997.npy"), arr)
    meta = dict(
        orig_w=orig_w,
        orig_h=orig_h,
        orig_fps=orig_fps,
        orig_frames=idx,
        orig_duration_s=idx / SRC_FPS_60,
        tx_fps=SRC_FPS_30,
        tx_frames=len(arr),
        tx_blocks=len(arr) // 2,
        tx_duration_s=len(arr) / SRC_FPS_30,
        enc_w=W,
        enc_h=H,
    )
    print(
        f"[來源] {orig_w}x{orig_h} @ {orig_fps:.3f}fps ({idx} 幀, {meta['orig_duration_s']:.3f}s) "
        f"-> TX 29.97fps {W}x{H}: {len(arr)} 幀 ({len(arr)//2} 組 GOP2, {meta['tx_duration_s']:.3f}s)"
    )
    return arr, meta


def split_access_units(hevc_bytes: bytes):
    """與 v4.1/selftest_v41.py 相同方式切分 Annex B Access Units 與判斷 I/P 類型。"""
    aus, cur = [], []
    for t, nb in C.split_nals(hevc_bytes):
        sc = 4 if nb[:4] == b"\x00\x00\x00\x01" else 3
        first_slice = t <= 21 and (nb[sc + 2] & 0x80)
        starts_au = (t in (32, 35)) or (first_slice and not (cur and cur[-1][0] in (32, 33, 34)))
        if starts_au and any(tt <= 21 for tt, _ in cur):
            aus.append(b"".join(x for _, x in cur))
            cur = []
        cur.append((t, nb))
    if cur:
        aus.append(b"".join(x for _, x in cur))
    types = ["I" if any(t in (19, 20, 21) for t, _ in C.split_nals(au)) else "P" for au in aus]
    return aus, types


def extract_param_sets(au_bytes: bytes) -> bytes:
    """從第一個 I 幀 AU 抽出 VPS/SPS/PPS (NAL type 32/33/34)。"""
    ps = bytearray()
    for t, nb in C.split_nals(au_bytes):
        if 32 <= t <= 34:
            ps.extend(nb)
    return bytes(ps)


def encode_and_verify(tx_frames: np.ndarray):
    """使用 libx265 CRF=38 GOP=2 編碼並驗證每組 I+P 皆可獨立解碼。"""
    hevc_path = os.path.join(WORK_DIR, "gop2_crf38.hevc")
    cmd = [
        FFMPEG_EXE, "-v", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W}x{H}", "-r", "30000/1001", "-i", "-",
        "-pix_fmt", "yuv420p", "-c:v", "libx265",
        "-preset", "ultrafast", "-tune", "zerolatency", "-crf", str(CRF),
        "-x265-params", C.X265_PARAMS,
        "-f", "hevc", hevc_path,
    ]
    subprocess.run(cmd, input=tx_frames.tobytes(), check=True)
    hevc_bytes = open(hevc_path, "rb").read()
    aus, types = split_access_units(hevc_bytes)
    n = len(tx_frames)
    assert len(aus) == n, f"AU 數量 {len(aus)} != {n}"
    assert all(types[0::2][i] == "I" and types[1::2][i] == "P" for i in range(n // 2)), "I/P 交錯格式不符"

    # 解碼完整串流
    raw_dec = subprocess.run(
        [FFMPEG_EXE, "-v", "error", "-i", hevc_path, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
        capture_output=True, check=True,
    ).stdout
    dec = np.frombuffer(raw_dec, np.uint8).reshape(-1, H, W, 3)
    assert len(dec) == n, f"解碼幀數 {len(dec)} != {n}"
    np.save(os.path.join(WORK_DIR, "decoded_320x180.npy"), dec)

    # 計算編碼後 SSIM (320x180 解碼 vs 320x180 原始)
    from skimage.metrics import structural_similarity as calc_ssim
    from skimage.metrics import peak_signal_noise_ratio as calc_psnr
    enc_ssims = [calc_ssim(tx_frames[i], dec[i], channel_axis=2, data_range=255) for i in range(n)]
    enc_psnrs = [calc_psnr(tx_frames[i], dec[i], data_range=255) for i in range(n)]

    # 逐一檢查每組 I+P 可否加上 VPS/SPS/PPS 獨立解碼，並驗證 RS(k, r=2) 編解碼正確性
    ps = extract_param_sets(aus[0])
    assert ps, "找不到 VPS/SPS/PPS"
    block_info = []
    with tempfile.TemporaryDirectory() as td:
        tmp_hevc = os.path.join(td, "blk.hevc")
        for b in range(n // 2):
            i_au = aus[2 * b]
            p_au = aus[2 * b + 1]
            # 確保沒有重複參數集或保留各自攜帶的參數集皆可解碼
            blk_stream = (i_au if extract_param_sets(i_au) else ps + i_au) + p_au
            open(tmp_hevc, "wb").write(blk_stream)
            raw_b = subprocess.run(
                [FFMPEG_EXE, "-v", "error", "-i", tmp_hevc, "-f", "rawvideo", "-pix_fmt", "bgr24", "-"],
                capture_output=True, check=True,
            ).stdout
            got = np.frombuffer(raw_b, np.uint8).reshape(-1, H, W, 3)
            assert len(got) == 2 and np.array_equal(got, dec[2 * b : 2 * b + 2]), f"第 {b} 組獨立解碼不符"

            # 依照 v4.1 封包開銷計算 k
            total_bytes = len(i_au) + OVH + len(p_au) + OVH
            k = math.ceil(total_bytes / PAY)
            block_info.append(dict(block=b, i_bytes=len(i_au), p_bytes=len(p_au), total_bytes=total_bytes, k=k))

    # RS(k, r=2) 實作抽樣驗證
    rng = np.random.default_rng(SEED)
    for binfo in block_info[:20]:
        k = binfo["k"]
        dp = [rng.integers(0, 256, PAY, dtype=np.uint8).tobytes() for _ in range(k)]
        parity = C.rs_encode(dp, 2)
        all_p = dp + parity
        drop = rng.choice(k + 2, size=min(2, k + 2), replace=False)
        keep = {i: all_p[i] for i in range(k + 2) if i not in set(drop)}
        assert C.rs_decode(keep, k, 2) == dp

    ks = np.array([b["k"] for b in block_info])
    ib = np.array([b["i_bytes"] for b in block_info])
    pb = np.array([b["p_bytes"] for b in block_info])
    enc_meta = dict(
        crf=CRF,
        gop=GOP,
        n_frames=n,
        n_blocks=n // 2,
        tx_duration_s=n / SRC_FPS_30,
        mean_i_bytes=float(ib.mean()),
        mean_p_bytes=float(pb.mean()),
        mean_frame_bytes=float((ib.sum() + pb.sum()) / n),
        mean_k=float(ks.mean()),
        min_k=int(ks.min()),
        max_k=int(ks.max()),
        encode_ssim_mean=float(np.mean(enc_ssims)),
        encode_psnr_mean=float(np.mean(enc_psnrs)),
        bitrate_kbps_30fps=float((ib.sum() + pb.sum()) * 8 / (n / SRC_FPS_30) / 1000.0),
    )
    json.dump(block_info, open(os.path.join(WORK_DIR, "blocks.json"), "w"), indent=2)
    json.dump(enc_meta, open(os.path.join(WORK_DIR, "encode_meta.json"), "w"), indent=2)
    print(
        f"[編碼驗證] {n//2} 組 GOP2 全部獨立解碼通過 | "
        f"I平均={enc_meta['mean_i_bytes']:.1f}B, P平均={enc_meta['mean_p_bytes']:.1f}B | "
        f"k平均={enc_meta['mean_k']:.2f} (範圍 {enc_meta['min_k']}~{enc_meta['max_k']}) | "
        f"編碼SSIM={enc_meta['encode_ssim_mean']:.4f}, 碼率={enc_meta['bitrate_kbps_30fps']:.1f} kbps"
    )
    return block_info, enc_meta


def load_empirical_channel_data():
    """讀取 per_second.csv 與 bursts.csv。"""
    per_sec_losses = []
    with open(os.path.join(MEAS_DIR, "per_second.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            exp = int(row["expected"])
            rec = int(row["received"])
            per_sec_losses.append(exp - rec)

    burst_counts = {}
    with open(os.path.join(MEAS_DIR, "bursts.csv"), newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            burst_counts[int(row["burst_length"])] = int(row["count"])

    # 統計平穩秒 (lost <= 4) 的總掉包數，區分「平穩秒單包 pool」與「突發秒 burst pool」
    # 實測中平穩秒 146 秒合計 47 個掉包全為 L=1；其餘 35 個 L=1 與所有 L>=2 均位於突發秒。
    normal_single = sum(d for d in per_sec_losses if d <= 4)
    heavy_pool = dict(burst_counts)
    heavy_pool[1] = max(1, heavy_pool.get(1, 0) - normal_single)
    return np.array(per_sec_losses, dtype=np.int32), burst_counts, heavy_pool


def place_bursts_in_second(d_s: int, pool: dict[int, int], rng: np.random.Generator) -> np.ndarray:
    """在 113 個時槽內依經驗 burst 分佈放置總計 d_s 個掉包（burst 之間至少間隔 1 個成功封包）。"""
    sec = np.zeros(PPS, dtype=np.uint8)
    if d_s <= 0:
        return sec
    if d_s >= PPS:
        sec[:] = 1
        return sec

    # Step A: 抽樣 burst 長度序列使總和 == d_s
    rem = d_s
    lens = []
    all_L = np.array(sorted(pool.keys()), dtype=np.int32)
    all_W = np.array([pool[L] for L in all_L], dtype=np.float64)
    while rem > 0:
        # 保留足夠空間讓其他 burst 之間至少隔 1 個 0: 粗略限制 L <= rem
        valid = all_L <= rem
        cands = all_L[valid]
        w = all_W[valid]
        w = w / w.sum()
        L = int(rng.choice(cands, p=w))
        lens.append(L)
        rem -= L

    # 若 burst 太多導致無法插入間隔 (sum(L) + len(lens) - 1 > PPS)，合併部分小 burst
    while sum(lens) + len(lens) - 1 > PPS:
        lens.sort()
        a = lens.pop(0)
        b = lens.pop(0)
        lens.append(a + b)

    # Step B: 用 stars-and-bars 在剩餘的 good slots 中隨機分配間隔 (內部間隔 >= 1)
    rng.shuffle(lens)
    m = len(lens)
    n_good = PPS - d_s
    extra_good = n_good - (m - 1)  # 可自由分配給 m+1 個區間的 0 數量
    cuts = np.sort(rng.integers(0, extra_good + 1, size=m))
    gaps = np.empty(m + 1, dtype=np.int32)
    prev = 0
    for i, c in enumerate(cuts):
        gaps[i] = c - prev + (1 if i > 0 else 0)
        prev = c
    gaps[m] = extra_good - prev

    pos = 0
    for i, L in enumerate(lens):
        pos += gaps[i]
        sec[pos : pos + L] = 1
        pos += L
    return sec


def sample_synthetic_trace(total_slots: int, per_sec_losses: np.ndarray, burst_all: dict, heavy_pool: dict, rng: np.random.Generator):
    """兩階段經驗抽樣生成長度 total_slots 的掉包遮罩與每秒 PSR 紀錄。"""
    n_sec = math.ceil(total_slots / PPS)
    drawn_losses = rng.choice(per_sec_losses, size=n_sec, replace=True)
    secs = []
    for d_s in drawn_losses:
        d_int = int(d_s)
        pool = heavy_pool if d_int > 4 else burst_all
        secs.append(place_bursts_in_second(d_int, pool, rng))
    mask = np.concatenate(secs)[:total_slots]
    sec_psrs = [100.0 * (1.0 - float(s.mean())) for s in secs]
    return mask, sec_psrs, drawn_losses.tolist()


def schedule_tx(k_arr: np.ndarray, r: int, total_slots: int):
    """與 fec_field/fec_field_sim.py 一致的「只送最新區塊」排程器。"""
    U = len(k_arr)
    avail = (np.arange(U) * 2 + 1) / SRC_FPS_30  # P 幀拍完的時刻
    starts, lens, blk_ids = [], [], []
    t, cur, last = 0.0, 0, -1
    while True:
        # 找出 t 時刻已拍完的最新區塊 (不循環，19.4s 播完即止)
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
        starts.append(s)
        lens.append(n_pkt)
        blk_ids.append(u)
        cur = s + n_pkt
        t = cur / PPS
        last = u
    return np.array(starts, dtype=np.int32), np.array(lens, dtype=np.int32), np.array(blk_ids, dtype=np.int32)


def eval_trace(mask: np.ndarray, sched, r: int, total_slots: int):
    st, ln, bids = sched
    cs = np.concatenate(([0], np.cumsum(mask, dtype=np.int32)))
    lost = cs[st + ln] - cs[st]
    ok = lost <= r
    done_t = (st + ln) / PPS
    T = total_slots / PPS

    ok_t = done_t[ok]
    edges = np.concatenate(([0.0], ok_t, [T]))
    gaps = np.diff(edges)
    freeze_max = float(gaps.max()) if len(gaps) else T
    freeze_ge1 = float(gaps[gaps >= 1.0].sum())

    nsec = int(T)
    per_sec_frames = np.bincount(np.minimum(ok_t.astype(int), nsec - 1), weights=np.full(len(ok_t), 2.0), minlength=nsec)[:nsec]
    pct_ge10 = float((per_sec_frames >= 10.0).mean() * 100.0) if nsec > 0 else 0.0

    n_sent = len(st)
    n_ok = int(ok.sum())
    return dict(
        blocks_sent=int(n_sent),
        blocks_ok=n_ok,
        block_sr_pct=float(100.0 * n_ok / n_sent) if n_sent else 0.0,
        eff_fps=float(2.0 * n_ok / T),
        freeze_longest_s=freeze_max,
        freeze_ge1s_s=freeze_ge1,
        pct_sec_fps_ge10=pct_ge10,
    )


def burst_lengths_of(mask: np.ndarray):
    x = np.asarray(mask, dtype=np.int8)
    d = np.diff(np.concatenate(([0], x, [0])))
    return (np.where(d == -1)[0] - np.where(d == 1)[0]).tolist()


def run_monte_carlo(block_info, enc_meta):
    per_sec_losses, burst_all, heavy_pool = load_empirical_channel_data()
    k_arr = np.array([b["k"] for b in block_info], dtype=np.int32)
    total_slots = math.ceil(enc_meta["tx_duration_s"] * PPS)

    sched_r0 = schedule_tx(k_arr, 0, total_slots)
    sched_r2 = schedule_tx(k_arr, 2, total_slots)
    print(
        f"[排程上限] 總時槽={total_slots} ({total_slots/PPS:.2f}s) | "
        f"r=0 排程 {len(sched_r0[0])}/{len(k_arr)} 區塊 ({2*len(sched_r0[0])/(total_slots/PPS):.2f} fps 上限) | "
        f"r=2 排程 {len(sched_r2[0])}/{len(k_arr)} 區塊 ({2*len(sched_r2[0])/(total_slots/PPS):.2f} fps 上限)"
    )

    rng = np.random.default_rng(SEED)
    mc_rows = []
    traces = []
    all_bursts = []
    all_sec_psrs = []

    for trial in range(N_MC):
        mask, sec_psrs, drawn_losses = sample_synthetic_trace(total_slots, per_sec_losses, burst_all, heavy_pool, rng)
        ch_psr = 100.0 * (1.0 - float(mask.mean()))
        min_sec_psr = float(min(sec_psrs))
        bl = burst_lengths_of(mask)
        all_bursts.extend(bl)
        all_sec_psrs.extend(sec_psrs)

        res_r0 = eval_trace(mask, sched_r0, 0, total_slots)
        res_r2 = eval_trace(mask, sched_r2, 2, total_slots)
        mc_rows.append(
            dict(
                trial=trial,
                channel_psr_pct=ch_psr,
                min_sec_psr_pct=min_sec_psr,
                has_burst_outage=int(min_sec_psr < 90.0),
                lost_pkts=int(mask.sum()),
                n_bursts=len(bl),
                r0_eff_fps=res_r0["eff_fps"],
                r0_block_sr_pct=res_r0["block_sr_pct"],
                r0_blocks_ok=res_r0["blocks_ok"],
                r0_blocks_sent=res_r0["blocks_sent"],
                r0_freeze_longest_s=res_r0["freeze_longest_s"],
                r0_freeze_ge1s_s=res_r0["freeze_ge1s_s"],
                r0_pct_sec_fps_ge10=res_r0["pct_sec_fps_ge10"],
                r2_eff_fps=res_r2["eff_fps"],
                r2_block_sr_pct=res_r2["block_sr_pct"],
                r2_blocks_ok=res_r2["blocks_ok"],
                r2_blocks_sent=res_r2["blocks_sent"],
                r2_freeze_longest_s=res_r2["freeze_longest_s"],
                r2_freeze_ge1s_s=res_r2["freeze_ge1s_s"],
                r2_pct_sec_fps_ge10=res_r2["pct_sec_fps_ge10"],
            )
        )
        traces.append((trial, mask, sec_psrs, drawn_losses))

    # 儲存 CSV
    csv_path = os.path.join(OUT_DIR, "mc_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(mc_rows[0].keys()))
        w.writeheader()
        w.writerows(mc_rows)

    # 彙整統計
    def stats(vals):
        a = np.asarray(vals, dtype=np.float64)
        return dict(
            mean=float(a.mean()),
            std=float(a.std()),
            min=float(a.min()),
            p10=float(np.percentile(a, 10)),
            p50=float(np.percentile(a, 50)),
            p90=float(np.percentile(a, 90)),
            max=float(a.max()),
        )

    steady_trials = [r for r in mc_rows if r["has_burst_outage"] == 0]
    burst_trials = [r for r in mc_rows if r["has_burst_outage"] == 1]

    # 挑選 2 條代表性序列：
    # 1. steady: 不含突發秒中最接近中位數 r2_eff_fps（或中位數 PSR）者
    steady_sorted = sorted(steady_trials, key=lambda r: (r["r2_eff_fps"], r["channel_psr_pct"]))
    rep_steady_row = steady_sorted[len(steady_sorted) // 2]
    # 2. burst: 含突發秒中最接近該群組中位數 r2_eff_fps 者
    burst_sorted = sorted(burst_trials, key=lambda r: (r["r2_eff_fps"], -r["r2_freeze_longest_s"]))
    rep_burst_row = burst_sorted[len(burst_sorted) // 2]

    rep_payload = {}
    for key, row in [("steady", rep_steady_row), ("burst", rep_burst_row)]:
        tr_idx, mask, sec_psrs, drawn_losses = traces[row["trial"]]
        rep_payload[key] = dict(
            label=key,
            trial=tr_idx,
            total_slots=int(total_slots),
            summary=row,
            sec_psrs=sec_psrs,
            drawn_losses=drawn_losses,
            mask_bits="".join(str(int(b)) for b in mask),
        )
    json.dump(rep_payload, open(os.path.join(WORK_DIR, "rep_traces.json"), "w"), indent=2)

    all_b = np.array(all_bursts, dtype=np.float64)
    summary = dict(
        n_trials=N_MC,
        total_slots=int(total_slots),
        duration_s=float(total_slots / PPS),
        channel_check=dict(
            mc_psr_mean_pct=float(np.mean([r["channel_psr_pct"] for r in mc_rows])),
            mc_sec_psr_std_pct=float(np.std(all_sec_psrs)),
            mc_mean_burst_L=float(all_b.mean()) if len(all_b) else 0.0,
            mc_single_burst_ratio_pct=float(100.0 * (all_b == 1).mean()) if len(all_b) else 0.0,
            meas_psr_pct=98.348,
            meas_sec_psr_std_pct=9.52,
            meas_mean_burst_L=2.692,
            meas_single_burst_ratio_pct=78.8,
        ),
        n_steady_trials=len(steady_trials),
        n_burst_trials=len(burst_trials),
        r0=dict(
            eff_fps=stats([r["r0_eff_fps"] for r in mc_rows]),
            block_sr_pct=stats([r["r0_block_sr_pct"] for r in mc_rows]),
            freeze_longest_s=stats([r["r0_freeze_longest_s"] for r in mc_rows]),
            pct_sec_fps_ge10=stats([r["r0_pct_sec_fps_ge10"] for r in mc_rows]),
        ),
        r2=dict(
            eff_fps=stats([r["r2_eff_fps"] for r in mc_rows]),
            block_sr_pct=stats([r["r2_block_sr_pct"] for r in mc_rows]),
            freeze_longest_s=stats([r["r2_freeze_longest_s"] for r in mc_rows]),
            pct_sec_fps_ge10=stats([r["r2_pct_sec_fps_ge10"] for r in mc_rows]),
        ),
        r2_burst_subset=dict(
            eff_fps=stats([r["r2_eff_fps"] for r in burst_trials]),
            r0_eff_fps=stats([r["r0_eff_fps"] for r in burst_trials]),
            freeze_longest_s=stats([r["r2_freeze_longest_s"] for r in burst_trials]),
            r0_freeze_longest_s=stats([r["r0_freeze_longest_s"] for r in burst_trials]),
        ),
        representative=dict(steady=rep_steady_row, burst=rep_burst_row),
    )
    json.dump(summary, open(os.path.join(OUT_DIR, "mc_summary.json"), "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    # 繪圖
    plot_mc_summary(mc_rows, rep_payload, summary)
    print(
        f"[Monte Carlo {N_MC}次] 通道檢核: PSR={summary['channel_check']['mc_psr_mean_pct']:.3f}% "
        f"(實測 98.348%), L={summary['channel_check']['mc_mean_burst_L']:.2f} (實測 2.69), "
        f"L=1佔比={summary['channel_check']['mc_single_burst_ratio_pct']:.1f}% (實測 78.8%)"
    )
    print(
        f"[r=0 vs r=2] 有效FPS均值: {summary['r0']['eff_fps']['mean']:.2f} -> {summary['r2']['eff_fps']['mean']:.2f} | "
        f"突發子集({len(burst_trials)}次): {summary['r2_burst_subset']['r0_eff_fps']['mean']:.2f} -> "
        f"{summary['r2_burst_subset']['eff_fps']['mean']:.2f} fps | "
        f"最長凍結均值(突發子集): {summary['r2_burst_subset']['r0_freeze_longest_s']['mean']:.2f}s -> "
        f"{summary['r2_burst_subset']['freeze_longest_s']['mean']:.2f}s"
    )
    print(
        f"[代表性序列] steady=trial#{rep_steady_row['trial']} (PSR={rep_steady_row['channel_psr_pct']:.2f}%, "
        f"r0={rep_steady_row['r0_eff_fps']:.2f}fps, r2={rep_steady_row['r2_eff_fps']:.2f}fps) | "
        f"burst=trial#{rep_burst_row['trial']} (PSR={rep_burst_row['channel_psr_pct']:.2f}%, "
        f"r0={rep_burst_row['r0_eff_fps']:.2f}fps, r2={rep_burst_row['r2_eff_fps']:.2f}fps)"
    )


def plot_mc_summary(mc_rows, rep_payload, summary):
    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    fig, axes = plt.subplots(2, 2, figsize=(13, 9))
    r0_fps = [r["r0_eff_fps"] for r in mc_rows]
    r2_fps = [r["r2_eff_fps"] for r in mc_rows]
    psr = [r["channel_psr_pct"] for r in mc_rows]
    r0_frz = [r["r0_freeze_longest_s"] for r in mc_rows]
    r2_frz = [r["r2_freeze_longest_s"] for r in mc_rows]

    # 1. 有效 FPS 分佈
    ax = axes[0, 0]
    bins = np.linspace(min(r0_fps + r2_fps) - 0.5, 30.5, 25)
    ax.hist(r0_fps, bins=bins, alpha=0.6, label=f"r=0 (均值 {np.mean(r0_fps):.2f} fps)", color="#e74c3c")
    ax.hist(r2_fps, bins=bins, alpha=0.6, label=f"r=2 (均值 {np.mean(r2_fps):.2f} fps)", color="#2ecc71")
    ax.set_title("200 次 Monte Carlo 有效接收 FPS 分佈")
    ax.set_xlabel("有效 FPS")
    ax.set_ylabel("次數")
    ax.legend()
    ax.grid(alpha=0.25)

    # 2. 通道 PSR vs 有效 FPS
    ax = axes[0, 1]
    ax.scatter(psr, r0_fps, alpha=0.65, s=22, label="r=0 (無 FEC)", color="#e74c3c")
    ax.scatter(psr, r2_fps, alpha=0.65, s=22, label="r=2 (FEC r=2)", color="#2ecc71")
    ax.set_title("合成通道 PSR vs 有效接收 FPS")
    ax.set_xlabel("通道封包成功率 PSR (%)")
    ax.set_ylabel("有效 FPS")
    ax.legend()
    ax.grid(alpha=0.25)

    # 3. 最長凍結時間分佈
    ax = axes[1, 0]
    bins_f = np.linspace(0, max(r0_frz + r2_frz) + 0.2, 25)
    ax.hist(r0_frz, bins=bins_f, alpha=0.6, label=f"r=0 (P90={np.percentile(r0_frz,90):.2f}s)", color="#e67e22")
    ax.hist(r2_frz, bins=bins_f, alpha=0.6, label=f"r=2 (P90={np.percentile(r2_frz,90):.2f}s)", color="#3498db")
    ax.set_title("最長連續凍結時間分佈 (秒)")
    ax.set_xlabel("最長凍結時間 (秒)")
    ax.set_ylabel("次數")
    ax.legend()
    ax.grid(alpha=0.25)

    # 4. 兩條代表性合成序列每秒 PSR
    ax = axes[1, 1]
    for name, col, ls in [("steady", "#2980b9", "-"), ("burst", "#c0392b", "--")]:
        sp = rep_payload[name]["sec_psrs"]
        t_s = np.arange(len(sp))
        ax.plot(t_s, sp, marker="o", markersize=4, linewidth=1.8, linestyle=ls, color=col,
                label=f"{name} (trial #{rep_payload[name]['trial']}, PSR={rep_payload[name]['summary']['channel_psr_pct']:.2f}%)")
    ax.set_title("代表性合成序列每秒 PSR 時間軸")
    ax.set_xlabel("時間 (秒)")
    ax.set_ylabel("每秒 PSR (%)")
    ax.set_ylim(0, 105)
    ax.legend()
    ax.grid(alpha=0.25)

    fig.suptitle("9600m 實測分佈 Monte Carlo 模擬 (DJI_9600m.MP4, H.265 GOP2 CRF=38, 113 pps)", fontsize=13)
    plt.tight_layout()
    plt.savefig(os.path.join(OUT_DIR, "mc_distributions.png"), dpi=160)
    plt.close(fig)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-encode", action="store_true")
    args = ap.parse_args()
    os.makedirs(WORK_DIR, exist_ok=True)
    blk_path = os.path.join(WORK_DIR, "blocks.json")
    meta_path = os.path.join(WORK_DIR, "encode_meta.json")
    if args.skip_encode and os.path.exists(blk_path) and os.path.exists(meta_path):
        block_info = json.load(open(blk_path))
        enc_meta = json.load(open(meta_path))
        if "tx_duration_s" not in enc_meta:
            enc_meta["tx_duration_s"] = enc_meta["n_frames"] / SRC_FPS_30
            json.dump(enc_meta, open(meta_path, "w"), indent=2)
    else:
        tx_frames, src_meta = extract_tx_frames()
        block_info, enc_meta = encode_and_verify(tx_frames)
        enc_meta.update(src_meta)
        json.dump(enc_meta, open(meta_path, "w"), indent=2)
    run_monte_carlo(block_info, enc_meta)


if __name__ == "__main__":
    main()
