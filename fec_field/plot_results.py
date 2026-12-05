#!/usr/bin/env python3
"""plot_results.py — 讀 out/ 的 csv 畫圖（先跑 fec_field_sim.py）。"""
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
plt.rcParams['font.family'] = ['Microsoft JhengHei', 'Noto Sans CJK TC', 'Noto Sans CJK JP', 'sans-serif']
plt.rcParams['axes.unicode_minus'] = False

S = pd.read_csv(os.path.join(OUT, 'summary.csv'))
B = pd.read_csv(os.path.join(OUT, 'best_r.csv'))
P = pd.read_csv(os.path.join(OUT, 'per_second.csv'))
W = pd.read_csv(os.path.join(OUT, 'windows.csv'))
M = pd.read_csv(os.path.join(OUT, 'model_curve.csv'))
TN = {'1km': '約 1 km（完整）', '1km_excl': '約 1 km（扣掉 5~14 秒）', '4km': '約 4 km'}
CH = {'trace': ('實測序列', '#1C7293', '-'), 'gilbert': ('Gilbert（同 p、L）', '#E4572E', '--'),
      'iid': ('隨機掉包（同 p）', '#6C8EA4', ':')}
COMBOS = [('fly_1', 1), ('fly_1', 2), ('fly_2', 1), ('fly_2', 2)]

# 1. 有效 FPS vs r
fig, axes = plt.subplots(3, 4, figsize=(18, 11), sharex=True)
for i, t in enumerate(TN):
    for j, (v, g) in enumerate(COMBOS):
        ax = axes[i, j]
        for ch, (lab, col, ls) in CH.items():
            d = S[(S.trace == t) & (S.video == v) & (S.gop == g) & (S.channel == ch)].sort_values('r')
            ax.plot(d.r, d.eff_fps, ls, color=col, label=lab, lw=1.8)
            b = B[(B.trace == t) & (B.video == v) & (B.gop == g) & (B.channel == ch)]
            ax.plot(b.r, b.eff_fps, 'o', color=col, ms=6)
        d0 = S[(S.trace == t) & (S.video == v) & (S.gop == g) & (S.channel == 'trace')].sort_values('r')
        ax.plot(d0.r, d0.tx_fps, color='#AAAAAA', lw=1, label='不掉包時的傳送 FPS')
        ax.set_title(f'{TN[t]}｜{v} GOP{g}', fontsize=11)
        ax.set_ylim(0, 31)
        ax.grid(alpha=0.3)
        if j == 0:
            ax.set_ylabel('有效 FPS')
        if i == 2:
            ax.set_xlabel('冗餘包數 r')
axes[0, 0].legend(fontsize=9, loc='lower left')
fig.suptitle('有效 FPS vs FEC 冗餘包數 r（SSIM 0.895、113 包/秒；圓點 = 各通道的最佳 r）', fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'eff_fps_vs_r.png'), dpi=120)
plt.close(fig)

# 2. 每秒有效 FPS 隨時間（實測序列時間軸）
for v in ['fly_1', 'fly_2']:
    fig, axes = plt.subplots(2, 2, figsize=(16, 8), sharex=True)
    for i, t in enumerate(['1km', '4km']):
        for j, g in enumerate([1, 2]):
            ax = axes[i, j]
            d = P[(P.trace == t) & (P.video == v) & (P.gop == g)]
            ax2 = ax.twinx()
            dd = d[d.r == d.r.min()]
            ax2.fill_between(dd.second, 100 * dd.psr, color='#DCE4EA', step='mid', label='每秒封包成功率')
            ax2.set_ylim(0, 105)
            ax2.set_ylabel('封包成功率 (%)', color='#6C8EA4')
            ax.set_zorder(ax2.get_zorder() + 1)
            ax.patch.set_visible(False)
            for r, grp in d.groupby('r'):
                best = bool(grp.is_best.iloc[0])
                ax.plot(grp.second, grp.eff_fps, color='#E4572E' if best else '#1B2A38', lw=1.3,
                        label=f'r = {r}' + ('（最佳）' if best else ''))
            ax.set_ylim(0, 31)
            ax.set_title(f'{TN[t]}｜{v} GOP{g}')
            ax.set_ylabel('有效 FPS')
            ax.grid(alpha=0.3)
            ax.legend(fontsize=9, loc='lower right')
            if i == 1:
                ax.set_xlabel('實測序列時間（秒）')
    fig.suptitle(f'{v}：每秒有效 FPS（30 個起點平均）與每秒封包成功率', fontsize=14)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, f'per_second_{v}.png'), dpi=120)
    plt.close(fig)

# 3. 4 km 每 10 秒視窗 vs 模型曲線
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
for ax, (v, g) in zip(axes.flat, COMBOS):
    w = W[(W.trace == '4km') & (W.video == v) & (W.gop == g)]
    for r, grp in w.groupby('r'):
        best = bool(grp.is_best.iloc[0])
        col = '#E4572E' if best else '#1B2A38'
        ax.scatter(100 * grp.psr, grp.eff_fps, color=col, s=36, zorder=3,
                   label=f'實測 10 秒視窗，r = {r}' + ('（最佳）' if best else ''))
        for model, ls in (('gilbert', '--'), ('iid', ':')):
            c = M[(M.trace_L_from == '4km') & (M.video == v) & (M.gop == g) & (M.r == r) & (M.model == model)]
            ax.plot(100 * c.psr, c.eff_fps, ls, color=col, lw=1.3,
                    label=f"{'Gilbert（L=4.21）' if model == 'gilbert' else '隨機掉包'}，r = {r}")
    ax.set_xlim(0, 101)
    ax.set_ylim(0, 31)
    ax.grid(alpha=0.3)
    ax.set_title(f'約 4 km｜{v} GOP{g}')
    ax.set_xlabel('視窗內封包成功率 (%)')
    ax.set_ylabel('視窗內有效 FPS')
    ax.legend(fontsize=8, loc='upper left')
fig.suptitle('約 4 km：每 10 秒視窗的有效 FPS vs 模型預測', fontsize=14)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'windows_4km.png'), dpi=120)
plt.close(fig)
print('圖已輸出到', OUT)
