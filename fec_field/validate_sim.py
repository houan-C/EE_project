#!/usr/bin/env python3
"""
validate_sim.py — 檢查 fec_field_sim.py 的排程與 FEC 判定是否正確（不需要實測資料以外的東西）。
  1. Gilbert 產生器：生成序列的 p、L 是否等於設定值
  2. 零掉包：有效 FPS = 傳送 FPS，且符合解析值 min(來源 FPS, 通道上限)
  3. 隨機掉包：模擬的區塊成功率 vs 二項分布解析值
  4. 實測序列：起點 0、r=0 時，逐區塊掉包數直接數序列核對
  5. 和舊方法（codec_fec/fec_trace.py：區塊緊接著送、不考慮閒置）在「通道不夠用」的情況下交叉比對
"""
import math
import sys

import numpy as np
from math import comb

import fec_field_sim as F

rng = np.random.default_rng(1)
fails = 0


def check(name, cond, detail):
    global fails
    print(f"[{'OK' if cond else '失敗'}] {name}：{detail}")
    fails += (not cond)


# 1
for p, L in [(0.065, 7.86), (0.42, 4.21), (0.03, 3.34)]:
    m = np.concatenate([F.gen_gilbert(200_000, p, L, rng) for _ in range(10)])
    gp, gL = m.mean(), F.run_lengths(m, 1).mean()
    check('Gilbert 產生器', abs(gp - p) / p < 0.03 and abs(gL - L) / L < 0.03,
          f'設定 p={p}, L={L} → 生成 p={gp:.4f}, L={gL:.2f}')

T = 300 * F.PPS
for v in ['fly_1', 'fly_2']:
    for g in (1, 2):
        k, frames, avail, vdur = F.load_units(v, g)
        for r in (0, 4, 20):
            st, ln, fr = F.schedule(k, frames, avail, vdur, r, T)
            # 排程本身：區塊不重疊、不超出
            check(f'排程合法 {v} GOP{g} r={r}', (np.all(st[1:] >= st[:-1] + ln[:-1]) and st[-1] + ln[-1] <= T),
                  f'{len(st)} 個區塊')
            # 2 零掉包
            eff, fz, ge, ok, _ = F.evaluate(np.zeros((1, T), np.uint8), (st, ln, fr), r, T)
            tx = fr.sum() / (T / F.PPS)
            busy = ln.sum() / T                                  # 通道忙碌比例
            cap = F.PPS * fr.sum() / ln.sum()                    # 以實際送出區塊算的通道上限（每秒幾幀）
            # 通道沒滿（busy<1）時應該跟上來源 29.97 fps；通道滿了時 = 上限。只送最新區塊與時槽取整允許 3% 誤差
            ok_rate = (abs(tx - F.SRC) / F.SRC < 0.03) if busy < 0.97 else (abs(tx - cap * busy) / tx < 0.03)
            check(f'零掉包 {v} GOP{g} r={r}', abs(eff[0] - tx) < 1e-9 and ok_rate and tx <= F.SRC * 1.001,
                  f'有效 {eff[0]:.2f} = 傳送 {tx:.2f}，通道忙碌 {busy:.1%}，'
                  f'{"來源 29.97" if busy < 0.97 else f"上限 {cap * busy:.2f}"}')
            # 3 iid
            p = 0.2
            M = np.stack([(rng.random(T) < p).astype(np.uint8) for _ in range(20)])
            _, _, _, ok, _ = F.evaluate(M, (st, ln, fr), r, T)
            ana_s = np.mean([sum(comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(r + 1)) for n in ln])
            se = math.sqrt(ana_s * (1 - ana_s) / ok.size) if 0 < ana_s < 1 else 0
            check(f'iid 區塊成功率 {v} GOP{g} r={r}', abs(ok.mean() - ana_s) <= 4 * se + 1e-9,
                  f'模擬 {ok.mean():.4f}，解析 {ana_s:.4f}（4σ = {4 * se:.4f}）')

# 4
tr = F.load_trace('4km')
k, frames, avail, vdur = F.load_units('fly_2', 1)
st, ln, fr = F.schedule(k, frames, avail, vdur, 0, len(tr))
_, _, _, ok, _ = F.evaluate(tr[None, :], (st, ln, fr), 0, len(tr))
direct = np.array([tr[s:s + n].sum() == 0 for s, n in zip(st, ln)])
check('實測序列逐區塊核對', np.array_equal(direct, ok[0]), f'{len(st)} 個區塊全部一致')
tr2 = F.load_trace('1km_excl')
check('1km 扣斷訊長度', len(tr2) == len(F.load_trace('1km')) - 9 * F.PPS, f'{len(tr2)} 時槽')

# 5 舊方法交叉比對（fly_2 GOP1 每幀約 6 包 → 113 包/秒不夠送 29.97 fps，屬於通道不夠用）
p, L = 0.10, 4.0
M = np.stack([F.gen_gilbert(T, p, L, rng) for _ in range(20)])
for r in (0, 2, 6):
    st, ln, fr = F.schedule(k, frames, avail, vdur, r, T)
    eff, _, _, _, _ = F.evaluate(M, (st, ln, fr), r, T)
    # 舊方法：所有幀依序緊接著送（不跳幀），存活率 × min(來源, 通道上限)
    K = np.tile(k, 50)[:4000] + r
    b = np.concatenate(([0], np.cumsum(K)))
    seq = F.gen_gilbert(int(b[-1]), p, L, rng)
    cs = np.concatenate(([0], np.cumsum(seq)))
    surv = float(((cs[b[1:]] - cs[b[:-1]]) <= r).mean())
    old = min(F.SRC, F.PPS / (k.mean() + r)) * surv
    check(f'與舊方法比對 fly_2 GOP1 r={r}', abs(eff.mean() - old) / old < 0.08,
          f'新 {eff.mean():.2f} fps，舊 {old:.2f} fps（差 {100 * (eff.mean() - old) / old:+.1f}%）')

print("\n全部通過" if fails == 0 else f"\n有 {fails} 項失敗")
sys.exit(1 if fails else 0)
