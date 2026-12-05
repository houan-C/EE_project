#!/usr/bin/env python3
"""
render_video.py — 把真正的影片丟進 4 km 實測通道，產生對照組 / 優化組影片，並計算 SSIM 與平均 FPS。

三組（都是 H.265 GOP2、SSIM 0.895 的編碼，4 km 實測掉包序列，起點 0 秒，150 秒）：
  control  對照組：不加 FEC（r=0），沒有 AI
  fec      優化組（第一階段）：加 FEC（fly_1 r=4、fly_2 r=2，見 out/best_r.csv）
  fec_ai   優化組（第二階段）：加 FEC + RIFE 補幀 + Real-ESRGAN 4 倍超解析
第二階段的對照組就是 control（沒有 AI、沒有 FEC）。

流程（和 TX / RX 程式一致的部分都有註明）：
  1. 編碼：與 make_frame_bytes.py 相同（INTER_AREA 縮到 320x180、x265 ultrafast/zerolatency、info=0、GOP2），
     並檢查每幀大小與 frame_bytes_ssim895.csv 完全相同、I 幀是 IDR（每組 I+P 可獨立解碼）。
  2. 傳輸：與 fec_field_sim.py 相同的排程（只送最新區塊、每秒 113 時槽）；區塊掉包數 <= r 就收到整組 I+P。
  3. RX：照 Qt_RX_H265/rx_bridge_h265.py：
       - 解碼後的幀進入 RIFE 佇列（上限 30，滿了丟棄）
       - RIFE 開啟時：前一幀與這一幀的平均絕對差 < 60，就先插入中間幀，再放這一幀
       - 顯示：每個顯示週期（29.97 Hz）從顯示佇列取一張；佇列超過 17 張時丟到只剩 17 張；沒有新幀就維持上一張
       - Real-ESRGAN 開啟時對每張新顯示的幀做 4 倍放大；否則用 INTER_LINEAR 放大到 1280x720
     RX 程式把畫面縮成 320x240（4:3）再丟模型；這裡的影片是 16:9，所以改成「下方補邊到模型尺寸、輸出再裁掉」，
     不拉伸畫面。
  4. 指標：
       平均 FPS      ＝ 150 秒內「新顯示的幀數」÷ 150（AI 組另外列出其中 RIFE 補的幀數）
       畫面上的 FPS  ＝ 過去 1 秒新顯示的幀數
       觀看端 SSIM   ＝ 每個顯示週期，畫面（縮到 640x360）vs 同一時刻攝影機拍到的原始 640x360 畫面
                       （包含凍結、延遲、掉幀的影響；ffmpeg ssim All）
       畫質 SSIM     ＝ 畫面 vs 該畫面內容本身對應的原始幀（只看畫質，不看時間）

用法：
  python render_video.py prepare --video fly_1
  python render_video.py render  --video fly_1 --group control      （可中斷，重跑會從沒做完的段落接著做）
  python render_video.py finalize --video fly_1
"""
import argparse
import glob
import json
import math
import os
import subprocess
import sys
import tempfile
import time

import cv2
import numpy as np

import fec_field_sim as F
import make_frame_bytes as MFB

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.join(HERE, 'render_work')            # 中間檔（可刪）
OUTV = os.path.join(HERE, 'result_video')           # 交付影片
MODELS = os.path.join(HERE, '..', 'models')
TRACE = '4km'
BEST_R = {'fly_1': 4, 'fly_2': 2}                    # out/best_r.csv：4km、GOP2、實測序列
GROUPS = {
    'control': dict(r=0, ai=False, label='對照組：GOP2，不加 FEC，無 AI'),
    'fec':     dict(r=None, ai=False, label='優化組：GOP2 + FEC（r = {r}）'),
    'fec_ai':  dict(r=None, ai=True, label='優化組：FEC（r = {r}）+ RIFE + Real-ESRGAN'),
}
W, H = 320, 180
OUT_W, OUT_H = 1280, 720
SSIM_W, SSIM_H = 640, 360
RIFE_Q_MAX = 30          # rx_bridge: rife_input_q maxsize
DISPLAY_Q_MAX = 17       # rx_bridge: while display_q.qsize() > 17
RIFE_DIFF_TH = 60        # rx_bridge: mean_diff < 60
CHUNK = 450              # 每段 450 個顯示週期（約 15 秒）
FONT = None


def font(size):
    from PIL import ImageFont
    for f in ['C:/Windows/Fonts/msjh.ttc', '/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc']:
        if os.path.exists(f):
            return ImageFont.truetype(f, size)
    return ImageFont.load_default()


# ---------------------------------------------------------------------------
# 1. 編碼與解碼
# ---------------------------------------------------------------------------
def nal_types(hevc_bytes):
    """回傳每個 VCL NAL 的類型（Annex B）。"""
    b = hevc_bytes
    out = []
    i = 0
    n = len(b)
    while True:
        j = b.find(b'\x00\x00\x01', i)
        if j < 0 or j + 3 >= n:
            break
        t = (b[j + 3] >> 1) & 0x3F
        if t < 32:
            out.append(t)
        i = j + 3
    return out


def check_independent(stream, enc, dec):
    """把每組 I+P 的位元組（前面只接參數集 VPS/SPS/PPS）單獨解碼，逐像素比對。全部組都檢查。"""
    r = subprocess.run(['ffprobe', '-v', 'error', '-select_streams', 'v', '-show_entries', 'packet=pos,size',
                        '-of', 'csv=p=0', enc], capture_output=True, text=True, check=True)
    pk = [tuple(int(x) for x in l.split(',')[::-1]) if False else tuple(map(int, l.split(','))) for l in r.stdout.split()]
    # ffprobe 欄位順序是 size,pos
    pk = [(pos, size) for size, pos in pk]
    first = stream[pk[0][0]:pk[0][0] + pk[0][1]]
    ps = b''
    i = 0
    while True:                                       # 取出第一個封包裡的 VPS/SPS/PPS（type 32/33/34）
        j = first.find(b'\x00\x00\x01', i)
        if j < 0:
            break
        k = first.find(b'\x00\x00\x01', j + 3)
        end = len(first) if k < 0 else (k - 1 if first[k - 1] == 0 else k)
        if 32 <= ((first[j + 3] >> 1) & 0x3F) <= 34:
            ps += b'\x00' + first[j:end]
        i = j + 3
    assert ps, '找不到參數集'
    n = len(dec)
    with tempfile.TemporaryDirectory() as td:
        for m in range(0, n // 2):
            blk = ps + b''.join(stream[pos:pos + size] for pos, size in pk[2 * m:2 * m + 2])
            p = os.path.join(td, 'b.hevc')
            open(p, 'wb').write(blk)
            raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', p, '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                                 capture_output=True, check=True).stdout
            got = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
            assert len(got) == 2 and np.array_equal(got, dec[2 * m:2 * m + 2]), f'第 {m} 組單獨解碼結果不同'
    return n // 2


def prepare(video):
    os.makedirs(os.path.join(WORK, video), exist_ok=True)
    st = json.load(open(os.path.join(HERE, 'encode_settings.json'), encoding='utf-8'))
    crf = next(r['crf'] for r in st['results'] if r['video'] == video and r['gop'] == 2)
    import pandas as pd
    fb = pd.read_csv(os.path.join(HERE, 'frame_bytes_ssim895.csv'))
    fb = fb[(fb.video == video) & (fb.gop == 2)].sort_values('frame')
    with tempfile.TemporaryDirectory() as td:
        ref, n = MFB.make_reference(video, td)
        enc = os.path.join(WORK, video, 'gop2.hevc')
        MFB.encode(ref, 2, crf, enc)
        sizes, types = MFB.frame_sizes(enc)
        s = MFB.ssim(enc, ref)
    assert sizes == fb.bytes.tolist(), '每幀大小與 frame_bytes_ssim895.csv 不同'
    stream = open(enc, 'rb').read()
    nt = nal_types(stream)
    irap = [t for t in nt if 16 <= t <= 23]
    assert len(irap) == (n + 1) // 2 and set(nt) <= {1, 19, 20, 21}, f'NAL 類型不符預期：{set(nt)}'
    # 解碼
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', enc, '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-'],
                         capture_output=True, check=True).stdout
    dec = np.frombuffer(raw, np.uint8).reshape(-1, H, W, 3)
    assert len(dec) == n
    # 實際驗證：每一組 I+P 單獨解碼（只加上參數集），結果要和整條串流解碼完全相同
    n_checked = check_independent(stream, enc, dec)
    np.save(os.path.join(WORK, video, 'decoded.npy'), dec)
    info = dict(video=video, crf=crf, encode_ssim=s, frames=n, irap_frames=len(irap),
                nal_types=sorted(set(nt)), independent_blocks_checked=n_checked,
                sizes_match_csv=True, mean_bytes=float(np.mean(sizes)))
    json.dump(info, open(os.path.join(WORK, video, 'encode_check.json'), 'w'), indent=2)
    print(f'[{video}] CRF {crf}，SSIM {s:.4f}，{n} 幀，IRAP {len(irap)} 個（NAL 類型 {sorted(set(nt))}），'
          f'每幀大小與 csv 相同，{n_checked} 組 I+P 單獨解碼結果與整條串流相同', flush=True)
    for g in GROUPS:
        plan(video, g, dec)


# ---------------------------------------------------------------------------
# 2. 傳輸與 RX 模擬 → 每個顯示週期顯示什麼
# ---------------------------------------------------------------------------
def schedule_units(k, frames, avail, vid_dur, r, total_slots):
    """與 fec_field_sim.schedule 完全相同，另外回傳送出的區塊編號（全域，含影片循環）。"""
    U = len(k)
    out = []
    t, cur, last = 0.0, 0, -1
    while True:
        loop = int(t // vid_dur)
        local = np.searchsorted(avail, t - loop * vid_dur, side='right') - 1
        newest = loop * U + local if local >= 0 else loop * U - 1
        if newest <= last:
            u = last + 1
            t = (u // U) * vid_dur + avail[u % U]
        else:
            u = newest
        s = max(cur, math.ceil(t * F.PPS - 1e-9))
        n = int(k[u % U]) + r
        if s + n > total_slots:
            break
        out.append((u, s, n))
        cur = s + n
        t = cur / F.PPS
        last = u
    return out


def group_r(video, g):
    r = GROUPS[g]['r']
    return BEST_R[video] if r is None else r


def plan(video, g, dec, mask=None, save=True):
    """
    回傳 dict：ticks（每個顯示週期顯示的內容 id，-1 = 還沒有畫面）、new（這個週期是否換了新畫面）、
    contents（內容 id → ('dec', 全域幀號) 或 ('mid', 全域幀號 a, 全域幀號 b)）。
    全域幀號 = 循環次數 × 影片幀數 + 影片內幀號（用來決定原始參考幀）。
    """
    r = group_r(video, g)
    ai = GROUPS[g]['ai']
    tr = F.load_trace(TRACE) if mask is None else mask
    Ts = len(tr)
    k, frames, avail, vdur = F.load_units(video, 2)
    U = len(k)
    nf = len(dec)
    sched = schedule_units(k, frames, avail, vdur, r, Ts)
    chk = F.schedule(k, frames, avail, vdur, r, Ts)
    assert np.array_equal(chk[0], [s for _, s, _ in sched]) and np.array_equal(chk[1], [n for _, _, n in sched])
    cs = np.concatenate(([0], np.cumsum(tr, dtype=np.int64)))
    arrivals = []                                    # (時間, 全域幀號)
    for u, s, n in sched:
        if cs[s + n] - cs[s] <= r:
            tc = float((s + n) / F.PPS)
            loop, j = divmod(int(u), U)
            g0 = int(loop * nf + 2 * j)
            arrivals += [(tc, g0), (tc, g0 + 1)]     # 解碼器一次輸出 I、P 兩幀
    n_ticks = int(Ts / F.PPS * F.SRC)
    contents, cid = [], {}

    def content(key):
        if key not in cid:
            cid[key] = len(contents)
            contents.append(key)
        return cid[key]

    rife_q, disp_q = [], []
    prev = None
    ticks = np.full(n_ticks, -1, np.int64)
    new = np.zeros(n_ticks, bool)
    n_rife_drop = n_disp_drop = n_mid = 0
    ai_i = 0
    cur = -1
    for j in range(n_ticks):
        tj = j / F.SRC
        while ai_i < len(arrivals) and arrivals[ai_i][0] <= tj:
            if len(rife_q) >= RIFE_Q_MAX:
                n_rife_drop += 1
            else:
                rife_q.append(arrivals[ai_i][1])
            ai_i += 1
        # RIFE 執行緒：把佇列中的解碼幀依序送進顯示佇列（必要時先插中間幀）
        while rife_q:
            gidx = rife_q.pop(0)
            if prev is not None and ai:
                d = float(np.mean(cv2.absdiff(dec[prev % nf], dec[gidx % nf])))
                if d < RIFE_DIFF_TH:
                    disp_q.append(content(('mid', prev, gidx)))
                    n_mid += 1
            disp_q.append(content(('dec', gidx)))
            prev = gidx
        # 顯示迴圈：取一張；超過 17 張就丟到剩 17
        if disp_q:
            cur = disp_q.pop(0)
            new[j] = True
            while len(disp_q) > DISPLAY_Q_MAX:
                cur = disp_q.pop(0)
                n_disp_drop += 1
        ticks[j] = cur
    res = dict(video=video, group=g, r=r, ai=ai, n_ticks=n_ticks, ticks=ticks.tolist(), new=new.tolist(),
               contents=[list(c) for c in contents], blocks_sent=len(sched),
               blocks_ok=int(sum(cs[s + n] - cs[s] <= r for _, s, n in sched)),
               decoded_frames=len(arrivals), mid_inserted=n_mid, rife_queue_drops=n_rife_drop,
               display_drops=n_disp_drop, new_frames=int(new.sum()),
               avg_fps=float(new.sum() / (Ts / F.PPS)))
    if save:
        json.dump(res, open(os.path.join(WORK, video, f'plan_{g}.json'), 'w'))
        print(f'  [{g}] r={r}，送出 {res["blocks_sent"]} 組、收到 {res["blocks_ok"]} 組，'
              f'新顯示 {res["new_frames"]} 張（RIFE 補 {n_mid}），平均 {res["avg_fps"]:.2f} fps', flush=True)
    return res


# ---------------------------------------------------------------------------
# 3. 渲染
# ---------------------------------------------------------------------------
class Models:
    def __init__(self):
        import onnxruntime as ort
        so = ort.SessionOptions()
        self.sr = ort.InferenceSession(os.path.join(MODELS, 'realesr-general-x4v3.onnx'), so,
                                       providers=['CPUExecutionProvider'])
        self.rife = ort.InferenceSession(os.path.join(MODELS, 'flownet.onnx'), so,
                                         providers=['CPUExecutionProvider'])
        self.sr_h, self.sr_w = self.sr.get_inputs()[0].shape[2:]
        self.rife_extra = {i.name: np.array(1, np.int64) for i in self.rife.get_inputs()
                           if i.name.startswith('onnx::Cast')}

    def interp(self, a, b):
        """rx_bridge infer_rife：RGB/255，高度補到 32 的倍數（重複最後一列），timestep 0.5，取輸出 2787。"""
        ph = int(math.ceil(H / 32) * 32)
        x = np.zeros((1, 6, ph, W), np.float32)
        x[0, 0:3, :H] = a[:, :, ::-1].transpose(2, 0, 1) / 255.0
        x[0, 3:6, :H] = b[:, :, ::-1].transpose(2, 0, 1) / 255.0
        x[0, :, H:] = x[0, :, H - 1:H]
        out = self.rife.run(['2787'], dict(imgs=x, timestep=np.array([0.5], np.float32), **self.rife_extra))[0]
        rgb = np.clip(out[0, :, :H].transpose(1, 2, 0), 0, 1)
        return (rgb[:, :, ::-1] * 255).astype(np.uint8)

    def upscale(self, bgr):
        """rx_bridge infer_sr：RGB/255。模型輸入固定 320x240，這裡下方補邊（重複最後一列）再裁回。"""
        x = np.zeros((1, 3, self.sr_h, self.sr_w), np.float32)
        x[0, :, :H] = bgr[:, :, ::-1].transpose(2, 0, 1) / 255.0
        x[0, :, H:] = x[0, :, H - 1:H]
        out = self.sr.run(None, {self.sr.get_inputs()[0].name: x})[0]
        rgb = np.clip(out[0, :, :H * 4].transpose(1, 2, 0), 0, 1)
        return (rgb[:, :, ::-1] * 255).astype(np.uint8)


def overlay(img, label, fps, t, extra=''):
    from PIL import Image, ImageDraw
    global FONT
    if FONT is None:
        FONT = (font(34), font(56), font(26))
    im = Image.fromarray(img[:, :, ::-1])
    d = ImageDraw.Draw(im, 'RGBA')
    d.rectangle([16, 16, 760, 190], fill=(0, 0, 0, 150))
    d.text((32, 24), label, font=FONT[0], fill=(255, 255, 255))
    d.text((32, 68), f'FPS {fps:4.1f}', font=FONT[1], fill=(255, 214, 90))
    d.text((32, 142), f'4 km 實測通道　t = {t:6.2f} s{extra}', font=FONT[2], fill=(220, 220, 220))
    return np.asarray(im)[:, :, ::-1]


def render(video, g):
    P = json.load(open(os.path.join(WORK, video, f'plan_{g}.json')))
    dec = np.load(os.path.join(WORK, video, 'decoded.npy'))
    nf = len(dec)
    src = load_source(video)
    ai = P['ai']
    label = GROUPS[g]['label'].format(r=P['r'])
    models = None                                    # AI 結果一律讀 GPU 預先算好的 PNG（ai_trt/run_ai.py）
    ticks = np.array(P['ticks'])
    new = np.array(P['new'])
    contents = [tuple(c) for c in P['contents']]
    is_mid = np.array([c[0] == 'mid' for c in contents] + [False])
    n_ticks = len(ticks)
    d = os.path.join(WORK, video, g)
    os.makedirs(d, exist_ok=True)
    cache_dir = os.path.join(WORK, video, 'sr_cache_gpu')
    if ai:
        done = os.path.join(WORK, video, 'ai_done.json')
        if not os.path.exists(done) or json.load(open(done))['missing']:
            sys.exit('[錯誤] 還沒有完整的 GPU 推論結果，請先在 Windows 執行 ai_trt/run_ai.py')
    # 1 秒視窗 FPS
    cnew = np.concatenate(([0], np.cumsum(new)))
    win = int(round(F.SRC))
    fps_now = np.array([cnew[j + 1] - cnew[max(0, j + 1 - win)] for j in range(n_ticks)], float)
    fps_now = fps_now * F.SRC / np.minimum(np.arange(1, n_ticks + 1), win)

    def base(c):
        if c[0] == 'dec':
            return dec[c[1] % nf]
        return models.interp(dec[c[1] % nf], dec[c[2] % nf])

    def display_img(cid):
        if cid < 0:
            return np.zeros((OUT_H, OUT_W, 3), np.uint8)
        c = contents[cid]
        if not ai:
            return cv2.resize(base(c), (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR)
        # 快取鍵：影片內幀號（中間幀的內容只由前後兩張解碼幀決定）
        if c[0] == 'dec':
            kname = f'dec_{c[1] % nf}'
        else:
            kname = f'mid_{c[1] % nf}_{c[2] % nf}'
        p = os.path.join(cache_dir, kname + '.png')
        im = cv2.imread(p)
        if im is None or im.shape != (OUT_H, OUT_W, 3):
            sys.exit(f'[錯誤] 缺少或損壞的 GPU 推論結果：{p}')
        return im

    def ref_index(cid, j):
        """畫質 SSIM 的參考：內容本身對應的原始幀（中間幀取兩幀的中點）。"""
        if cid < 0:
            return j
        c = contents[cid]
        return c[1] if c[0] == 'dec' else (c[1] + c[2]) // 2

    n_chunks = (n_ticks + CHUNK - 1) // CHUNK
    for ci in range(n_chunks):
        done = os.path.join(d, f'chunk{ci:02d}.done')
        if os.path.exists(done):
            continue
        t0 = time.time()
        a, b = ci * CHUNK, min(n_ticks, (ci + 1) * CHUNK)
        seg = os.path.join(d, f'seg{ci:02d}.mp4')
        enc = subprocess.Popen(['ffmpeg', '-v', 'error', '-y', '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s',
                                f'{OUT_W}x{OUT_H}', '-r', '30000/1001', '-i', '-', '-c:v', 'libx264', '-preset',
                                'medium', '-crf', '18', '-pix_fmt', 'yuv420p', seg], stdin=subprocess.PIPE)
        tmpd = tempfile.mkdtemp(prefix='render_')         # 暫存檔放系統暫存區，不放進專案資料夾
        raw_d = os.path.join(tmpd, f'disp{ci:02d}.raw')
        raw_rt = os.path.join(tmpd, f'reft{ci:02d}.raw')
        raw_rq = os.path.join(tmpd, f'refq{ci:02d}.raw')
        with open(raw_d, 'wb') as fd, open(raw_rt, 'wb') as frt, open(raw_rq, 'wb') as frq:
            last_cid, last_img = None, None
            for j in range(a, b):
                cid = int(ticks[j])
                if cid != last_cid:
                    last_img = display_img(cid)
                    last_cid = cid
                small = cv2.resize(last_img, (SSIM_W, SSIM_H), interpolation=cv2.INTER_AREA)
                fd.write(small.tobytes())
                frt.write(src[j % nf].tobytes())
                frq.write(src[ref_index(cid, j) % nf].tobytes())
                extra = '　（RIFE 補幀）' if (cid >= 0 and is_mid[cid]) else ''
                enc.stdin.write(overlay(last_img, label, fps_now[j], j / F.SRC, extra).tobytes())
        enc.stdin.close()
        enc.wait()
        for name, rf in (('time', raw_rt), ('quality', raw_rq)):
            stats = os.path.join(d, f'ssim_{name}{ci:02d}.log')
            subprocess.run(['ffmpeg', '-v', 'error', '-y',
                            '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{SSIM_W}x{SSIM_H}', '-i', raw_d,
                            '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{SSIM_W}x{SSIM_H}', '-i', rf,
                            '-lavfi', f'[0:v]format=yuv420p[a];[1:v]format=yuv420p[b];[a][b]ssim=stats_file={stats}',
                            '-f', 'null', '-'], check=True)
        for f in (raw_d, raw_rt, raw_rq):
            os.remove(f)
        os.rmdir(tmpd)
        open(done, 'w').write(f'{time.time() - t0:.1f}')
        print(f'[{video}/{g}] 第 {ci + 1}/{n_chunks} 段完成（{time.time() - t0:.0f} 秒）', flush=True)


def load_source(video):
    cap = cv2.VideoCapture(os.path.join(MFB.VIDEO_DIR, f'{video}_640x360.mp4'))
    fr = []
    while True:
        ok, f = cap.read()
        if not ok:
            break
        fr.append(f)
    return np.stack(fr)


def read_ssim(path):
    vals = []
    for line in open(path):
        for tok in line.split():
            if tok.startswith('All:'):
                vals.append(float(tok[4:]))
    return vals


# ---------------------------------------------------------------------------
# 4. 彙整
# ---------------------------------------------------------------------------
def playback_stats(P):
    """由顯示序列算出：凍結時間、FPS<10 的秒數、真正的新畫面（I 幀）與 RIFE 補幀實際顯示的張數。"""
    new = np.array(P['new'])
    ticks = np.array(P['ticks'])
    C = P['contents']
    runs, n = [], 0
    for x in new:
        if x:
            if n:
                runs.append(n)
            n = 0
        else:
            n += 1
    if n:
        runs.append(n)
    runs = np.array(runs, float) / F.SRC
    T = P['n_ticks'] / F.SRC
    nsec = int(T)
    sec = np.add.reduceat(new[:int(nsec * F.SRC)].astype(int),
                          np.round(np.arange(nsec) * F.SRC).astype(int)) if nsec else np.array([])
    shown = [C[t] for t, nw in zip(ticks, new) if nw]
    n_mid = sum(1 for c in shown if c[0] == 'mid')
    n_I = sum(1 for c in shown if c[0] == 'dec' and c[1] % 2 == 0)
    return dict(freeze_ge1s_total_s=float(runs[runs >= 1].sum()), freeze_ge05s_total_s=float(runs[runs >= 0.5].sum()),
                freeze_longest_s=float(runs.max()) if len(runs) else 0.0, seconds_fps_lt10=int((sec < 10).sum()),
                seconds_total=nsec, shown_rife=n_mid, shown_decoded=len(shown) - n_mid,
                new_I_frames_per_s=n_I / T)


def finalize(video):
    os.makedirs(OUTV, exist_ok=True)
    summary = {}
    for g in GROUPS:
        d = os.path.join(WORK, video, g)
        P = json.load(open(os.path.join(WORK, video, f'plan_{g}.json')))
        n_chunks = (P['n_ticks'] + CHUNK - 1) // CHUNK
        if not all(os.path.exists(os.path.join(d, f'chunk{ci:02d}.done')) for ci in range(n_chunks)):
            print(f'[{video}/{g}] 還沒渲染完，略過')
            continue
        lst = os.path.join(d, 'concat.txt')
        open(lst, 'w').write(''.join(f"file '{os.path.join(d, f'seg{ci:02d}.mp4')}'\n" for ci in range(n_chunks)))
        out = os.path.join(OUTV, f'{video}_{g}.mp4')
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', out],
                       check=True)
        st = sum((read_ssim(os.path.join(d, f'ssim_time{ci:02d}.log')) for ci in range(n_chunks)), [])
        sq = sum((read_ssim(os.path.join(d, f'ssim_quality{ci:02d}.log')) for ci in range(n_chunks)), [])
        assert len(st) == len(sq) == P['n_ticks']
        summary[g] = dict(**playback_stats(P), label=GROUPS[g]['label'].format(r=P['r']), r=P['r'], ai=P['ai'],
                          avg_fps=P['avg_fps'], new_frames=P['new_frames'], rife_frames=P['mid_inserted'],
                          decoded_frames=P['decoded_frames'], blocks_sent=P['blocks_sent'], blocks_ok=P['blocks_ok'],
                          display_drops=P['display_drops'], rife_queue_drops=P['rife_queue_drops'],
                          ssim_viewer=float(np.mean(st)), ssim_quality=float(np.mean(sq)), video=out)
    # 理想通道（不掉包）基準：只算 FPS（說明觀看端 SSIM 的上限用）
    dec = np.load(os.path.join(WORK, video, 'decoded.npy'))
    zero = np.zeros(len(F.load_trace(TRACE)), np.uint8)
    for g in GROUPS:
        if g in summary:
            summary[g]['avg_fps_no_loss'] = plan(video, g, dec, mask=zero, save=False)['avg_fps']
    json.dump(dict(video=video, trace=TRACE, encode=json.load(open(os.path.join(WORK, video, 'encode_check.json'))),
                   groups=summary), open(os.path.join(OUTV, f'{video}_metrics.json'), 'w', encoding='utf-8'),
              ensure_ascii=False, indent=2)
    # 並排影片
    for a, b, name in (('control', 'fec', 'stage1'), ('control', 'fec_ai', 'stage2')):
        if a in summary and b in summary:
            subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', summary[a]['video'], '-i', summary[b]['video'],
                            '-filter_complex', '[0:v]scale=960:540[l];[1:v]scale=960:540[r];[l][r]hstack',
                            '-c:v', 'libx264', '-preset', 'medium', '-crf', '20', '-pix_fmt', 'yuv420p',
                            os.path.join(OUTV, f'{video}_{name}_side_by_side.mp4')], check=True)
    for g, v in summary.items():
        print(f"[{video}/{g}] 平均 FPS {v['avg_fps']:.2f}（顯示的 RIFE 補幀 {v['shown_rife']} 張），"
              f"凍結≥1秒合計 {v['freeze_ge1s_total_s']:.0f} 秒、最長 {v['freeze_longest_s']:.1f} 秒，"
              f"觀看端 SSIM {v['ssim_viewer']:.4f}，畫質 SSIM {v['ssim_quality']:.4f}")


def baseline(video):
    """理想通道（不掉包）下 control / fec 的觀看端與畫質 SSIM，當作上限參考（不輸出影片）。"""
    dec = np.load(os.path.join(WORK, video, 'decoded.npy'))
    nf = len(dec)
    src = load_source(video)
    zero = np.zeros(len(F.load_trace(TRACE)), np.uint8)
    res = {}
    for g in ('control', 'fec'):
        P = plan(video, g, dec, mask=zero, save=False)
        contents = [tuple(c) for c in P['contents']]
        with tempfile.TemporaryDirectory() as td:
            fd, frt, frq = (open(os.path.join(td, n), 'wb') for n in ('d', 't', 'q'))
            for j, cid in enumerate(P['ticks']):
                if cid < 0:
                    img, qi = np.zeros((OUT_H, OUT_W, 3), np.uint8), j
                else:
                    c = contents[cid]
                    img, qi = cv2.resize(dec[c[1] % nf], (OUT_W, OUT_H), interpolation=cv2.INTER_LINEAR), c[1]
                fd.write(cv2.resize(img, (SSIM_W, SSIM_H), interpolation=cv2.INTER_AREA).tobytes())
                frt.write(src[j % nf].tobytes())
                frq.write(src[qi % nf].tobytes())
            for f in (fd, frt, frq):
                f.close()
            out = {}
            for name, rf in (('viewer', 't'), ('quality', 'q')):
                stats = os.path.join(td, name + '.log')
                subprocess.run(['ffmpeg', '-v', 'error', '-y',
                                '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{SSIM_W}x{SSIM_H}', '-i', os.path.join(td, 'd'),
                                '-f', 'rawvideo', '-pix_fmt', 'bgr24', '-s', f'{SSIM_W}x{SSIM_H}', '-i', os.path.join(td, rf),
                                '-lavfi', f'[0:v]format=yuv420p[a];[1:v]format=yuv420p[b];[a][b]ssim=stats_file={stats}',
                                '-f', 'null', '-'], check=True)
                out[name] = float(np.mean(read_ssim(stats)))
        res[g] = dict(avg_fps=P['avg_fps'], ssim_viewer=out['viewer'], ssim_quality=out['quality'])
        print(f'[{video}/{g} 不掉包] 平均 FPS {P["avg_fps"]:.2f}，觀看端 SSIM {out["viewer"]:.4f}，畫質 SSIM {out["quality"]:.4f}',
              flush=True)
    json.dump(res, open(os.path.join(WORK, video, 'baseline_no_loss.json'), 'w'), indent=2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['prepare', 'render', 'finalize', 'baseline'])
    ap.add_argument('--video', required=True, choices=list(BEST_R))
    ap.add_argument('--group', choices=list(GROUPS))
    a = ap.parse_args()
    if a.cmd == 'prepare':
        prepare(a.video)
    elif a.cmd == 'render':
        render(a.video, a.group)
    elif a.cmd == 'baseline':
        baseline(a.video)
    else:
        finalize(a.video)


if __name__ == '__main__':
    main()
