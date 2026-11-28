#!/usr/bin/env python3
"""
analyze_field.py — 11/29 實測回來後的分析（不用帶去現場，回來再跑）。需要 numpy；matplotlib 有裝就會畫圖。

做三件事：
  1. 把所有測點整理成一張表：地點、距離、速率、成功率、RSSI、p、平均連續掉包長度 L、最長 burst、
     每秒成功率的變動（判斷通道是不是「固定 p」）。
  2. 檢查 Gilbert 模型合不合：實測 burst 長度分布 vs 幾何分布（Gilbert 的 Bad 段長度是幾何分布）。
  3. 直接拿「實測掉包序列」跑封包層 FEC（k+r），和用同樣 p、L 生成的 Gilbert 序列、以及同 p 的 iid 序列比較。
     如果實測和 Gilbert 的區塊失敗率差很多，代表之前 fec_sim.py 用 L 掃描的結果不能直接套，要改用實測 trace。

用法：
    python analyze_field.py                         分析 results/ 底下所有資料夾
    python analyze_field.py results/quiet_1km_*     只分析指定的資料夾
    python analyze_field.py --codes 10+0,10+2,10+4,20+4 --min-packets 3000
輸出：analysis_<日期時間>/runs_summary.csv、fec_trace_vs_model.csv、burst_fit.csv、（有 matplotlib 時）各測點圖
"""

import argparse
import csv
import glob
import json
import math
import os
import re
import sys
from datetime import datetime

import numpy as np


def gen_gilbert(n, p, L, rng):
    """兩狀態 Gilbert：Bad 必掉、Good 不掉；Bad 段平均長度 L，長期掉包率 p。L<=1 視為 iid。"""
    if p <= 0:
        return np.zeros(n, dtype=np.uint8)
    if p >= 1:
        return np.ones(n, dtype=np.uint8)
    if L <= 1:
        return (rng.random(n) < p).astype(np.uint8)
    mean_good = L * (1 - p) / p
    if mean_good < 1:
        return None                           # 此 (p, L) 組合 Gilbert 無解
    parts = []
    total = 0
    while total < n:
        m = int(n / (mean_good + L) * 1.2) + 100
        goods = rng.geometric(1.0 / mean_good, m)
        bads = rng.geometric(1.0 / L, m)
        lens = np.empty(2 * m, dtype=np.int64)
        lens[0::2], lens[1::2] = goods, bads
        vals = np.tile(np.array([0, 1], dtype=np.uint8), m)
        parts.append(np.repeat(vals, lens))
        total += int(lens.sum())
    seq = np.concatenate(parts)
    start = int(rng.integers(0, max(1, len(seq) - n)))   # 隨機起點，避免永遠從 Good 開始
    return seq[start:start + n]


def block_fail(mask, k, r):
    """把序列切成長度 n=k+r 的區塊，掉包數 > r 就失敗。對所有起始偏移平均，數據短時比較穩。"""
    n = k + r
    if len(mask) < n:
        return None, 0
    cs = np.concatenate(([0], np.cumsum(mask, dtype=np.int64)))
    fails, blocks = 0, 0
    for off in range(n):
        m = (len(mask) - off) // n
        if m == 0:
            continue
        idx = off + np.arange(m + 1) * n
        lost = np.diff(cs[idx])
        fails += int((lost > r).sum())
        blocks += m
    return fails / blocks, blocks // n


def run_lengths(mask, val):
    if len(mask) == 0:
        return np.array([], dtype=int)
    m = (np.asarray(mask) == val).astype(np.int8)
    d = np.diff(np.concatenate(([0], m, [0])))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    return ends - starts


def load_traces(dirs):
    items = []
    for d in dirs:
        sj = os.path.join(d, 'summary.json')
        if not os.path.exists(sj):
            continue
        with open(sj, encoding='utf-8') as f:
            summ = json.load(f)
        meta = summ.get('meta', {})
        for tp in sorted(glob.glob(os.path.join(d, 'trace_r*_s*_*pps.txt'))):
            m = re.search(r'trace_r(\d+)_s(\d+)_(\d+)pps\.txt$', tp)
            run, seg, rate = int(m.group(1)), int(m.group(2)), int(m.group(3))
            with open(tp) as f:
                s = f.read().strip()
            mask = np.frombuffer(s.encode(), dtype=np.uint8) - ord('0')
            seg_info = next((x for x in summ.get('segments', [])
                             if x.get('run') == run and x.get('seg_id') == seg), {})
            items.append(dict(folder=os.path.basename(d), site=meta.get('site', ''), dist_m=meta.get('dist_m'),
                              note=meta.get('note', ''), run=run, seg=seg, rate=rate, mask=mask, info=seg_info,
                              path=d))
    return items


def parse_codes(s):
    out = []
    for c in s.split(','):
        k, r = c.split('+')
        out.append((int(k), int(r)))
    return out


def main():
    try:
        sys.stdout.reconfigure(errors='replace')
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="11/29 實測分析")
    ap.add_argument('dirs', nargs='*', help='field_rx.py 的結果資料夾（預設 results/*）')
    ap.add_argument('--codes', default='10+0,10+1,10+2,10+4,20+4', help='FEC 參數 k+r（和 fec_sim.py 預設相同）')
    ap.add_argument('--model-len', type=int, default=2_000_000, help='模型序列長度')
    ap.add_argument('--min-packets', type=int, default=1000, help='少於這麼多包的段落不做 FEC 比較')
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--no-plot', action='store_true')
    args = ap.parse_args()

    dirs = []
    for d in (args.dirs or ['results/*']):
        dirs += [x for x in glob.glob(d) if os.path.isdir(x)]
    items = load_traces(sorted(set(dirs)))
    if not items:
        sys.exit("[錯誤] 找不到任何 trace 檔（field_rx.py 正常結束後才會寫 trace_*.txt）")
    codes = parse_codes(args.codes)
    rng = np.random.default_rng(args.seed)
    out = f"analysis_{datetime.now():%Y%m%d_%H%M%S}"
    os.makedirs(out, exist_ok=True)

    sum_rows, fec_rows, fit_rows = [], [], []
    items.sort(key=lambda x: (x['site'] or '', x['dist_m'] if x['dist_m'] is not None else 1e18, x['folder'],
                              x['run'], x['seg']))
    print(f"{'地點':<8}{'距離m':>7}{'速率':>5}{'包數':>7}{'成功率%':>9}{'RSSI':>7}{'L':>7}{'最長':>6}"
          f"{'每秒PSR std':>12}  資料夾")
    for it in items:
        mask = it['mask']
        n = len(mask)
        p = float(mask.mean()) if n else 0.0
        bursts = run_lengths(mask, 1)
        goods = run_lengths(mask, 0)
        L = float(bursts.mean()) if len(bursts) else 0.0
        info = it['info']
        row = dict(folder=it['folder'], site=it['site'], dist_m=it['dist_m'], run=it['run'], seg=it['seg'],
                   rate_pps=it['rate'], packets=n, psr=round(1 - p, 5), p_loss=round(p, 5),
                   loss_events=len(bursts), mean_burst_L=round(L, 3),
                   burst_max=int(bursts.max()) if len(bursts) else 0,
                   mean_good_run=round(float(goods.mean()), 1) if len(goods) else None,
                   rssi_mean=info.get('rssi_mean'), rssi_std=info.get('rssi_std'),
                   psr_per_sec_std=info.get('psr_per_sec_std'), note=it['note'])
        sum_rows.append(row)
        print(f"{it['site'] or '-':<8}{(it['dist_m'] if it['dist_m'] is not None else '-')!s:>7}{it['rate']:>5}"
              f"{n:>7}{100 * (1 - p):>9.2f}{(info.get('rssi_mean') if info.get('rssi_mean') is not None else '-')!s:>7}"
              f"{L:>7.2f}{row['burst_max']:>6}{(info.get('psr_per_sec_std') if info.get('psr_per_sec_std') is not None else '-')!s:>12}"
              f"  {it['folder']} r{it['run']}s{it['seg']}")

        # Gilbert 合適度：burst 長度分布 vs 幾何分布 P(len=j) = (1-1/L)^(j-1) / L
        if len(bursts) >= 20 and L > 0:
            maxj = min(int(bursts.max()), 30)
            for j in range(1, maxj + 1):
                obs = float((bursts == j).mean())
                geo = (1 - 1 / L) ** (j - 1) / L if L > 1 else (1.0 if j == 1 else 0.0)
                fit_rows.append(dict(folder=it['folder'], run=it['run'], seg=it['seg'], burst_len=j,
                                     observed_frac=round(obs, 5), gilbert_geometric=round(geo, 5)))

        # FEC：實測 trace vs Gilbert(p, L) vs iid(p)
        if n < args.min_packets or p == 0:
            continue
        g = gen_gilbert(args.model_len, p, L, rng)
        iid = gen_gilbert(args.model_len, p, 1, rng)
        for k, r in codes:
            f_tr, nb = block_fail(mask, k, r)
            f_g, _ = block_fail(g, k, r) if g is not None else (None, 0)
            f_i, _ = block_fail(iid, k, r)
            fec_rows.append(dict(folder=it['folder'], site=it['site'], dist_m=it['dist_m'], run=it['run'],
                                 seg=it['seg'], rate_pps=it['rate'], psr=round(1 - p, 5), mean_burst_L=round(L, 3),
                                 k=k, r=r, overhead=round(r / k, 3), trace_blocks=nb,
                                 block_fail_trace=f_tr, block_fail_gilbert=f_g, block_fail_iid=f_i))

    def wcsv(name, rows):
        if not rows:
            return
        with open(os.path.join(out, name), 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)

    wcsv('runs_summary.csv', sum_rows)
    wcsv('fec_trace_vs_model.csv', fec_rows)
    wcsv('burst_fit.csv', fit_rows)

    if fec_rows:
        print("\n=== FEC 區塊失敗率：實測 trace vs Gilbert(同 p, L) vs iid(同 p) ===")
        print(f"{'測點':<34}{'k+r':>7}{'實測':>10}{'Gilbert':>10}{'iid':>10}{'區塊數':>8}")
        for r_ in fec_rows:
            fmt = lambda v: '-' if v is None else f"{v:.4f}"
            print(f"{(r_['folder'] + ' s' + str(r_['seg']))[:33]:<34}{str(r_['k']) + '+' + str(r_['r']):>7}"
                  f"{fmt(r_['block_fail_trace']):>10}{fmt(r_['block_fail_gilbert']):>10}{fmt(r_['block_fail_iid']):>10}"
                  f"{r_['trace_blocks']:>8}")
        print("區塊數少（< 數百）時實測值誤差很大，只能看量級。")

    if not args.no_plot:
        try:
            import matplotlib
            matplotlib.use('Agg')
            import matplotlib.pyplot as plt
        except Exception:
            print("\n（沒有 matplotlib，略過畫圖）")
            plt = None
        if plt is not None:
            for it in items:
                mask = it['mask']
                if len(mask) == 0:
                    continue
                rate = it['rate']
                nsec = len(mask) // rate
                fig, axes = plt.subplots(1, 2, figsize=(12, 4))
                if nsec:
                    sec = 1 - mask[:nsec * rate].reshape(nsec, rate).mean(axis=1)
                    axes[0].plot(np.arange(nsec), 100 * sec)
                axes[0].set_xlabel('time (s, by TX order)')
                axes[0].set_ylabel('PSR per second (%)')
                axes[0].set_ylim(0, 102)
                axes[0].grid(alpha=0.3)
                b = run_lengths(mask, 1)
                if len(b):
                    L = b.mean()
                    mx = min(int(b.max()), 30)
                    js = np.arange(1, mx + 1)
                    axes[1].bar(js, [(b == j).mean() for j in js], label='measured')
                    if L > 1:
                        axes[1].plot(js, (1 - 1 / L) ** (js - 1) / L, 'r.-', label=f'Gilbert geometric (L={L:.2f})')
                    axes[1].set_yscale('log')
                    axes[1].legend()
                axes[1].set_xlabel('burst length (packets)')
                axes[1].set_ylabel('fraction of bursts')
                axes[1].grid(alpha=0.3)
                fig.suptitle(f"{it['folder']}  run{it['run']} seg{it['seg']}  {rate} pps  "
                             f"site={it['site'] or '-'} dist={it['dist_m'] or '-'} m  PSR={100 * (1 - mask.mean()):.2f}%")
                fig.tight_layout()
                fig.savefig(os.path.join(out, f"{it['folder']}_r{it['run']}_s{it['seg']}.png"), dpi=110)
                plt.close(fig)
    print(f"\n輸出在：{out}")


if __name__ == '__main__':
    main()
