#!/usr/bin/env python3
"""
fec_field_sim.py — 用 11/29 瑞芳實測的掉包序列跑封包層 FEC（H.265 GOP1 / GOP2，SSIM 固定 0.895）

模型（每一項都和舊的 codec_fec/fec_trace.py 一致，除非特別註明）：
  通道      每秒 113 包（實測速率；舊模擬是 150），每包 payload 222 bytes
  每幀開銷  40 bytes（TX：標頭 12 + AES-GCM nonce 12 + tag 16）
  FEC       每個 FEC 區塊 = k 個資料包 + r 個冗餘包；掉包數 <= r 就能完整還原（MDS 抹除碼，例如 RS）
  區塊      GOP1：1 幀一個區塊；GOP2：I + P 兩幀一個區塊（P 依賴 I，一起成功或一起失敗）
            k = ceil((各幀 bytes + 40 的總和) / 222)
  來源      29.97 fps，影片播完從頭再播
  [新] 時間對齊：通道以每秒 113 個「時槽」運作，實測序列第 i 個字元就是第 i 個時槽有沒有掉包。
            TX 一次送一個區塊；送完後拿「目前最新、已拍完」的區塊送（和 TX 程式只送最新一幀相同，
            來不及送的區塊直接跳過）；沒有新區塊時通道閒置，等下一個區塊。
  [新] 起點：同一條實測序列，用 0、5、10…秒當起點環狀平移，各跑一次（影片與掉包的相對位置不同），取平均與分布。
  比較通道：實測序列 / 同 p、L 的 Gilbert（Bad 段幾何分布）/ 同 p 的隨機掉包（iid），每種跑同樣次數、同樣長度。

輸出（out/ 資料夾）：
  summary.csv        每組 (序列, 影片, GOP, r, 通道) 的有效 FPS、最長凍結、FPS>=10 的時間比例…
  best_r.csv         每組 (序列, 影片, GOP, 通道) 有效 FPS 最高的 r
  per_second.csv     實測序列、最佳 r 與 r=0 的每秒有效 FPS（依實測序列的時間軸）
  windows.csv        實測序列每 10 秒視窗的成功率 vs 該視窗的有效 FPS
  model_curve.csv    Gilbert（L 固定為該序列的 L）與 iid 在各成功率下的有效 FPS
  *.png              圖
用法：python fec_field_sim.py   （需要 numpy、pandas、matplotlib）
"""
import json
import math
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RESULTS = os.path.join(HERE, '..', 'results')
FRAME_CSV = os.path.join(HERE, 'frame_bytes_ssim895.csv')
OUT = os.path.join(HERE, 'out')

PPS = 113
PAY = 222
OVH = 40
SRC = 30000 / 1001
RS = list(range(0, 21)) + [22, 24, 27, 30, 35, 40]
OFFSET_STEP_S = 5          # 實測序列起點間隔
N_MODEL = 30               # Gilbert / iid 各跑幾條
FPS_OK = 10                # 「可用」門檻：該秒有效 FPS >= 10
SEED = 20261129

TRACES = {
    '1km':      dict(dir='test_20261129_085313', cut=None,
                     note='約 1 km，完整 150 秒'),
    '1km_excl': dict(dir='test_20261129_085313', cut=(5, 14),
                     note='約 1 km，扣掉 5~14 秒斷訊（原因未確認）'),
    '4km':      dict(dir='test_20261129_090802', cut=None,
                     note='約 4 km，完整 150 秒'),
}


# ---------------------------------------------------------------------------
# 通道
# ---------------------------------------------------------------------------
def load_trace(name):
    t = TRACES[name]
    path = os.path.join(RESULTS, t['dir'], 'trace_r1_s0_113pps.txt')
    s = open(path).read().strip()
    m = np.frombuffer(s.encode(), dtype=np.uint8) - ord('0')
    assert set(np.unique(m)) <= {0, 1}
    if t['cut']:
        a, b = t['cut']
        m = np.concatenate([m[:a * PPS], m[b * PPS:]])
    return m.astype(np.uint8)


def run_lengths(m, v):
    x = (np.asarray(m) == v).astype(np.int8)
    d = np.diff(np.concatenate(([0], x, [0])))
    return np.where(d == -1)[0] - np.where(d == 1)[0]


def gen_gilbert(n, p, L, rng):
    """Bad 段長度 ~ 幾何(平均 L)，Good 段長度 ~ 幾何(平均 L(1-p)/p)；起點隨機。L<=1 視為 iid。"""
    if L <= 1:
        return (rng.random(n) < p).astype(np.uint8)
    mg = L * (1 - p) / p
    if mg < 1:
        raise ValueError(f'Gilbert 無解：p={p}, L={L}')
    parts, tot = [], 0
    while tot < n + int(10 * (mg + L)):
        m = int(n / (mg + L) * 1.3) + 100
        lens = np.empty(2 * m, dtype=np.int64)
        lens[0::2] = rng.geometric(1 / mg, m)
        lens[1::2] = rng.geometric(1 / L, m)
        parts.append(np.repeat(np.tile(np.array([0, 1], np.uint8), m), lens))
        tot += int(lens.sum())
    seq = np.concatenate(parts)
    st = int(rng.integers(0, len(seq) - n))
    return seq[st:st + n]


# ---------------------------------------------------------------------------
# 影片 → 區塊
# ---------------------------------------------------------------------------
def load_units(video, gop):
    d = pd.read_csv(FRAME_CSV)
    d = d[(d.video == video) & (d.gop == gop)].sort_values('frame')
    b = d.bytes.to_numpy()
    n = len(b)
    if gop == 1:
        k = np.ceil((b + OVH) / PAY).astype(int)
        frames = np.ones(n, int)
        avail = np.arange(n) / SRC                      # 第 i 幀拍完的時間
    else:
        n2 = n // 2 * 2
        assert (d.type.to_numpy()[0:n2:2] == 'I').all() and (d.type.to_numpy()[1:n2:2] == 'P').all()
        k = np.ceil((b[0:n2:2] + OVH + b[1:n2:2] + OVH) / PAY).astype(int)
        frames = np.full(n2 // 2, 2)
        avail = (np.arange(n2 // 2) * 2 + 1) / SRC      # P 幀拍完才能送整組
    return k, frames, avail, n / SRC                    # 最後一個是影片長度（秒）


def schedule(k, frames, avail, vid_dur, r, total_slots):
    """
    只送最新區塊的排程。回傳每個送出區塊的 (起始時槽, 時槽數, 幀數)。
    排程不受掉包影響（沒有回傳通道），所以同一組設定只要排一次。
    """
    U = len(k)
    starts, lens, frs = [], [], []
    t, cur, last = 0.0, 0, -1
    while True:
        # 目前最新、已拍完的區塊（全域編號，影片循環）
        loop = int(t // vid_dur)
        local = np.searchsorted(avail, t - loop * vid_dur, side='right') - 1
        newest = loop * U + local if local >= 0 else loop * U - 1
        if newest <= last:
            u = last + 1
            t = (u // U) * vid_dur + avail[u % U]
        else:
            u = newest
        s = max(cur, math.ceil(t * PPS - 1e-9))
        n = int(k[u % U]) + r
        if s + n > total_slots:
            break
        starts.append(s)
        lens.append(n)
        frs.append(int(frames[u % U]))
        cur = s + n
        t = cur / PPS
        last = u
    return np.array(starts), np.array(lens), np.array(frs)


def evaluate(masks, sched, r, total_slots):
    """
    masks: (runs, total_slots)。回傳每次的有效 FPS、最長凍結（秒）、FPS>=門檻的秒數比例、
    以及每個區塊的成功與否（runs, blocks）與完成時間。
    """
    st, ln, fr = sched
    cs = np.concatenate([np.zeros((masks.shape[0], 1), np.int32), np.cumsum(masks, axis=1, dtype=np.int32)], axis=1)
    lost = cs[:, st + ln] - cs[:, st]
    ok = lost <= r
    done_t = (st + ln) / PPS
    T = total_slots / PPS
    eff = (ok * fr).sum(axis=1) / T
    freeze = np.empty(masks.shape[0])
    ge = np.empty(masks.shape[0])
    nsec = int(T)
    for i in range(masks.shape[0]):
        tt = done_t[ok[i]]
        edges = np.concatenate(([0.0], tt, [T]))
        freeze[i] = np.diff(edges).max()
        per_sec = np.bincount(np.minimum(tt.astype(int), nsec - 1), weights=fr[ok[i]], minlength=nsec)[:nsec]
        ge[i] = (per_sec >= FPS_OK).mean()
    return eff, freeze, ge, ok, done_t


# ---------------------------------------------------------------------------
# 主程式
# ---------------------------------------------------------------------------
def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(SEED)
    settings = json.load(open(os.path.join(HERE, 'encode_settings.json'), encoding='utf-8'))
    combos = [(v, g) for v in ['fly_1', 'fly_2'] for g in (1, 2)]

    rows, ps_rows, win_rows, info_rows = [], [], [], []
    for tname in TRACES:
        tr = load_trace(tname)
        Ts = len(tr)
        p = float(tr.mean())
        L = float(run_lengths(tr, 1).mean())
        offs = list(range(0, Ts // PPS, OFFSET_STEP_S))
        M_tr = np.stack([np.roll(tr, -o * PPS) for o in offs])
        M_g = np.stack([gen_gilbert(Ts, p, L, rng) for _ in range(N_MODEL)])
        M_i = np.stack([gen_gilbert(Ts, p, 1, rng) for _ in range(N_MODEL)])
        chk_g = (float(M_g.mean()), float(np.mean([run_lengths(m, 1).mean() for m in M_g])))
        info_rows.append(dict(trace=tname, note=TRACES[tname]['note'], slots=Ts, seconds=Ts / PPS, psr=1 - p,
                              mean_burst_L=L, offsets=len(offs), gilbert_check_p=chk_g[0], gilbert_check_L=chk_g[1]))
        print(f"[{tname}] {Ts / PPS:.0f} 秒，成功率 {100 * (1 - p):.2f}%，L = {L:.2f}；"
              f"Gilbert 生成檢查 p={chk_g[0]:.4f}, L={chk_g[1]:.2f}", flush=True)

        for v, g in combos:
            k, frames, avail, vdur = load_units(v, g)
            for r in RS:
                sched = schedule(k, frames, avail, vdur, r, Ts)
                tx_fps = sched[2].sum() / (Ts / PPS)
                for ch, M in (('trace', M_tr), ('gilbert', M_g), ('iid', M_i)):
                    eff, fz, ge, ok, done_t = evaluate(M, sched, r, Ts)
                    rows.append(dict(trace=tname, video=v, gop=g, r=r, channel=ch, mean_k=float(k.mean()),
                                     tx_fps=tx_fps, block_success=float(ok.mean()),
                                     eff_fps=float(eff.mean()), eff_fps_p10=float(np.percentile(eff, 10)),
                                     eff_fps_p90=float(np.percentile(eff, 90)),
                                     freeze_mean_s=float(fz.mean()), freeze_max_s=float(fz.max()),
                                     frac_sec_fps_ge10=float(ge.mean())))
        print(f"  完成 {len(combos) * len(RS)} 組設定", flush=True)

    S = pd.DataFrame(rows)
    S.to_csv(os.path.join(OUT, 'summary.csv'), index=False)
    pd.DataFrame(info_rows).to_csv(os.path.join(OUT, 'traces_info.csv'), index=False)
    best = S.loc[S.groupby(['trace', 'video', 'gop', 'channel']).eff_fps.idxmax()]
    best.to_csv(os.path.join(OUT, 'best_r.csv'), index=False)

    # 每秒有效 FPS（實測序列時間軸）與 10 秒視窗：r=0 與實測序列下的最佳 r
    for tname in TRACES:
        tr = load_trace(tname)
        Ts = len(tr)
        offs = list(range(0, Ts // PPS, OFFSET_STEP_S))
        M_tr = np.stack([np.roll(tr, -o * PPS) for o in offs])
        nsec = Ts // PPS
        psr_sec = 1 - tr[:nsec * PPS].reshape(nsec, PPS).mean(axis=1)
        for v, g in combos:
            k, frames, avail, vdur = load_units(v, g)
            rb = int(best[(best.trace == tname) & (best.video == v) & (best.gop == g) & (best.channel == 'trace')].r.iloc[0])
            for r in sorted({0, rb}):
                sched = schedule(k, frames, avail, vdur, r, Ts)
                _, _, _, ok, done_t = evaluate(M_tr, sched, r, Ts)
                acc = np.zeros(nsec)
                for i, o in enumerate(offs):
                    tt = (done_t[ok[i]] + o) % (Ts / PPS)          # 換回實測序列的時間軸
                    acc += np.bincount(np.minimum(tt.astype(int), nsec - 1), weights=sched[2][ok[i]],
                                       minlength=nsec)[:nsec]
                fps_sec = acc / len(offs)
                for sidx in range(nsec):
                    ps_rows.append(dict(trace=tname, video=v, gop=g, r=r, is_best=(r == rb), second=sidx,
                                        psr=psr_sec[sidx], eff_fps=fps_sec[sidx]))
                for w0 in range(0, nsec - 9, 10):
                    win_rows.append(dict(trace=tname, video=v, gop=g, r=r, is_best=(r == rb), window_start_s=w0,
                                         psr=float(psr_sec[w0:w0 + 10].mean()),
                                         eff_fps=float(fps_sec[w0:w0 + 10].mean())))
    pd.DataFrame(ps_rows).to_csv(os.path.join(OUT, 'per_second.csv'), index=False)
    pd.DataFrame(win_rows).to_csv(os.path.join(OUT, 'windows.csv'), index=False)

    # 模型曲線：各成功率下的有效 FPS（Gilbert 用該序列的 L；iid）
    curve = []
    Tm = 300 * PPS
    for tname in ['1km', '4km']:
        tr = load_trace(tname)
        L = float(run_lengths(tr, 1).mean())
        for v, g in combos:
            k, frames, avail, vdur = load_units(v, g)
            rb = int(best[(best.trace == tname) & (best.video == v) & (best.gop == g) & (best.channel == 'trace')].r.iloc[0])
            for r in sorted({0, rb}):
                sched = schedule(k, frames, avail, vdur, r, Tm)
                for psr in np.round(np.arange(0.05, 1.0001, 0.05), 2):
                    pl = 1 - psr
                    for model, LL in (('gilbert', L), ('iid', 1)):
                        if pl == 0:
                            M = np.zeros((1, Tm), np.uint8)
                        elif LL > 1 and LL * (1 - pl) / pl < 1:
                            continue
                        else:
                            M = np.stack([gen_gilbert(Tm, pl, LL, rng) for _ in range(5)])
                        eff, _, _, _, _ = evaluate(M, sched, r, Tm)
                        curve.append(dict(trace_L_from=tname, L=LL, model=model, video=v, gop=g, r=r,
                                          psr=psr, eff_fps=float(eff.mean())))
    pd.DataFrame(curve).to_csv(os.path.join(OUT, 'model_curve.csv'), index=False)
    json.dump(dict(PPS=PPS, PAY=PAY, OVH=OVH, SRC=SRC, RS=RS, OFFSET_STEP_S=OFFSET_STEP_S, N_MODEL=N_MODEL,
                   FPS_OK=FPS_OK, SEED=SEED, traces=TRACES, encode=settings),
              open(os.path.join(OUT, 'run_config.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    print("完成，輸出在", OUT)


if __name__ == '__main__':
    main()
