#!/usr/bin/env python3
"""
qfd_check.py — 用 11/29 瑞芳實測驗證 Q-F-D 主方程式
    Φ(Q,F,D) = F·k(Q)·(1+ρ) − C_pkts·P_dec(k(Q), p(D), ρ) = 0   →   F = C_pkts·P_dec / (k(1+ρ))

各項的取法：
  k(Q)   SSIM 0.895（壓縮端，320x180）的每幀大小（frame_bytes_ssim895.csv），每個 FEC 區塊 k = ceil((Σ幀大小+40)/222)
         GOP1 一幀一個區塊；GOP2 I+P 一個區塊（2 幀）
  ρ      r / k（r = 冗餘包數）
  C_pkts 113 包/秒（實測速率；投影片用 113.48，差 0.4%）
  P_dec  區塊內掉包數 <= r 的機率；掉包用 Gilbert（Bad 必掉、Good 不掉，Bad 段平均長度 L_b），精確計算（不是模擬）
  p(D)   三種：原投影片（9/26 數據）、本次新擬合（860 m + 4 km）、實測 PSR（只檢驗 P_dec 那一段）
主方程式沒有考慮「來源只有 29.97 fps」，k+r 很小時 C/(k+r) 會超過 29.97；這裡額外列出加上這個上限的值。
每個區塊的 k 不同，F 用通量加權：F = C·Σ(幀數·P_dec)/Σ(k+r)（所有區塊 k 相同時就是主方程式本身）。

比較對象：fec_field_sim.py 用實測掉包序列跑的有效 FPS（out/summary.csv，channel = trace，30 個起點平均）。
輸出：out_qfd/qfd_vs_trace.csv、out_qfd/params.json
"""
import json
import math
import os

import numpy as np
import pandas as pd

import fec_field_sim as F

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out_qfd')
SRC = F.SRC
C = F.PPS

# p(D)：PSR(D) = A − B·log10(D/4)，D <= D_knee 時為 100%
PD = {
    'original': dict(A=35.0, B=99.66, src='投影片（9/26 五股 4 km、四季長廊 8 km）'),
    'new_fit': dict(A=58.006, B=None, src='11/29 瑞芳 860 m + 4 km'),
}
pts = dict(D1=0.86, R1=-55.5, P1=99.917, D2=4.0, R2=-74.8, P2=58.006)
L10 = math.log10(pts['D2'] / pts['D1'])
g10 = (pts['R1'] - pts['R2']) / L10
K = (pts['P1'] - pts['P2']) / (pts['R1'] - pts['R2'])
PD['new_fit']['B'] = K * g10
PD['new_fit'].update(gamma=g10 / 10, K_rf=K, C0=pts['P2'] - K * pts['R2'])


def p_of_D(model, D):
    m = PD[model]
    return min(100.0, max(1.0, m['A'] - m['B'] * math.log10(D / 4.0))) / 100.0


MEAS = {'1.5km': dict(trace='1km', D=1.5, psr=0.93504, L=7.864),
        '1.5km_excl': dict(trace='1km_excl', D=1.5, psr=None, L=None),
        '4km': dict(trace='4km', D=4.0, psr=0.58006, L=4.207)}


def gilbert_pdec(n, r, p, L):
    """Gilbert 鏈（穩態起點）n 個封包中掉包數 <= r 的機率。精確 DP。"""
    if p <= 0:
        return 1.0
    if p >= 1:
        return 1.0 if r >= n else 0.0
    if L <= 1:                                   # iid
        return sum(math.comb(n, j) * p ** j * (1 - p) ** (n - j) for j in range(min(r, n) + 1))
    b2g = 1.0 / L
    g2b = b2g * p / (1 - p)
    if g2b > 1:
        raise ValueError('Gilbert 無解')
    # dist[s][j]：目前狀態 s（0=Good,1=Bad）、已掉 j 包
    dist = np.zeros((2, n + 1))
    dist[0, 0] = 1 - p                           # 第 1 包在 Good（收到）
    dist[1, 1] = p                               # 第 1 包在 Bad（掉）
    for _ in range(n - 1):
        new = np.zeros_like(dist)
        new[0, :] += dist[0, :] * (1 - g2b) + dist[1, :] * b2g        # 下一包 Good：掉包數不變
        new[1, 1:] += dist[0, :-1] * g2b + dist[1, :-1] * (1 - b2g)   # 下一包 Bad：掉包數 +1
        dist = new
    return float(dist[:, :r + 1].sum())


def predict(video, gop, r, p, L):
    k, frames, _, _ = F.load_units(video, gop)
    n = k + r
    pdec = np.array([gilbert_pdec(int(x), r, p, L) for x in n])
    tx = C * frames.sum() / n.sum()              # 通道送得出的幀率（未加來源上限）＝ 主方程式的 C/(k(1+ρ))
    surv = float((frames * pdec).sum() / frames.sum())
    return dict(F_eq=tx * surv, F_capped=min(tx, SRC) * surv, P_dec=surv, rho=r / float(k.mean()),
                k_per_frame=float(k.sum() / frames.sum()))


def main():
    os.makedirs(OUT, exist_ok=True)
    S = pd.read_csv(os.path.join(HERE, 'out', 'summary.csv'))
    B = pd.read_csv(os.path.join(HERE, 'out', 'best_r.csv'))
    rows = []
    for dname, m in MEAS.items():
        for video in ['fly_1', 'fly_2']:
            for gop in (1, 2):
                tr = S[(S.trace == m['trace']) & (S.video == video) & (S.gop == gop) & (S.channel == 'trace')]
                rb = int(B[(B.trace == m['trace']) & (B.video == video) & (B.gop == gop) &
                           (B.channel == 'trace')].r.iloc[0])
                for r in sorted({0, rb}):
                    truth = float(tr[tr.r == r].eff_fps.iloc[0])
                    base = dict(distance=dname, video=video, gop=gop, r=r, is_best_r=(r == rb), F_trace=truth)
                    cases = [('original', p_of_D('original', m['D']), 4.0),
                             ('new_fit', p_of_D('new_fit', m['D']), 4.0)]
                    if m['psr'] is not None:
                        cases += [('measured_p_Lb4', m['psr'], 4.0), ('measured_p_measured_L', m['psr'], m['L'])]
                    for name, p_ok, L in cases:
                        res = predict(video, gop, r, 1 - p_ok, L)
                        rows.append(dict(base, case=name, psr_used=p_ok, L_b=L, **res,
                                         err_capped_pct=100 * (res['F_capped'] - truth) / truth))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, 'qfd_vs_trace.csv'), index=False)
    json.dump(dict(C_pkts=C, SRC=SRC, PAY=F.PAY, OVH=F.OVH, p_D_models=PD, fit_points=pts, measured=MEAS),
              open(os.path.join(OUT, 'params.json'), 'w', encoding='utf-8'), ensure_ascii=False, indent=2)
    pd.set_option('display.width', 220)
    show = df[df.distance != '1.5km_excl'].copy()
    print(show[['distance', 'video', 'gop', 'r', 'case', 'psr_used', 'L_b', 'F_eq', 'F_capped', 'F_trace',
                'err_capped_pct']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
