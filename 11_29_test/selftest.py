#!/usr/bin/env python3
"""
selftest.py — 不接板子，檢查 field_rx.py 的解析與統計是否正確（今晚出門前跑一次）。

模擬：TX 位元組流（和 field_tx.py 完全相同的封包）→ TX 韌體每 230 bytes 切一包
      （開頭有卡住的舊位元組造成錯位、中途一次 100 ms flush 切出短包）→ Gilbert 通道掉包
      → RX 韌體輸出 [L][內容][RSSI][狀態] → 隨機切成 UART 讀取區塊、混入雜訊與別人的封包
      → 寫成 raw.bin → 用 field_rx.py --replay 分析 → 比對「真正掉的包」和分析結果是否一致。

用法：python selftest.py      （只需要 Python 3，不需要 pyserial、numpy）
"""

import os
import random
import struct
import subprocess
import sys
import json
import glob
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from field_common import PKT_LEN, SEG_TAIL, SEG_WARMUP, build_packet, RAW_CHUNK_HDR  # noqa: E402


def gilbert(n, p, L, rnd):
    if L <= 1:
        return [1 if rnd.random() < p else 0 for _ in range(n)]
    r = 1.0 / L
    q = r * p / (1 - p)
    s = 1 if rnd.random() < p else 0
    out = []
    for _ in range(n):
        out.append(s)
        s = (0 if rnd.random() < r else 1) if s else (1 if rnd.random() < q else 0)
    return out


def scenario(name, plan, stale, flush_at, p, L, seed, foreign=20):
    rnd = random.Random(seed)
    run_id = rnd.randint(1, 255)
    n_segs = len(plan)
    # --- TX 位元組流（和 field_tx.py 相同順序）---
    pkts, seq = [], 0      # (bytes, seg_id, seg_index, rate)
    r0 = plan[0][0]
    for i in range(2 * r0):
        pkts.append((build_packet(seq, SEG_WARMUP, r0, i, 2 * r0, 0.0, run_id, n_segs), SEG_WARMUP, i, r0)); seq += 1
    for sid, (rate, dur) in enumerate(plan):
        tot = int(rate * dur)
        for i in range(tot):
            pkts.append((build_packet(seq, sid, rate, i, tot, 0.0, run_id, n_segs), sid, i, rate)); seq += 1
    rl = plan[-1][0]
    for i in range(max(5, rl // 2)):
        pkts.append((build_packet(seq, SEG_TAIL, rl, i, 5, 0.0, run_id, n_segs), SEG_TAIL, i, rl)); seq += 1
    stream = bytes(rnd.getrandbits(8) for _ in range(stale)) + b''.join(p_[0] for p_ in pkts)

    # --- TX 韌體切包：每 230 bytes 一包；flush_at（位元組位置）切出短包後邊界改從那裡算 ---
    rf = []                # (start, end)
    pos = 0
    while pos + PKT_LEN <= len(stream):
        if flush_at is not None and pos < flush_at < pos + PKT_LEN:
            rf.append((pos, flush_at)); pos = flush_at; continue
        rf.append((pos, pos + PKT_LEN)); pos += PKT_LEN

    # 每個 RF 封包屬於哪個 TX 封包（取它涵蓋最多 bytes 的那個）→ 用來算正確答案
    def owner(a, b):
        mid = (a + b) // 2 - stale
        return mid // PKT_LEN if mid >= 0 else None

    loss = gilbert(len(rf), p, L, rnd)
    truth = {}             # (seg_id) -> 該段每包是否掉包（依 RF 封包順序）
    for (a, b), lost in zip(rf, loss):
        if b - a < PKT_LEN:
            continue
        o = owner(a, b)
        if o is None or o >= len(pkts):
            continue
        sid = pkts[o][1]
        if sid in (SEG_WARMUP, SEG_TAIL):
            continue
        truth.setdefault(sid, []).append(lost)

    # --- RX 韌體輸出 + UART 切塊 + 雜訊 ---
    out = bytearray(bytes(rnd.getrandbits(8) for _ in range(57)))   # 開頭雜訊
    foreign_at = set(rnd.sample(range(len(rf)), min(foreign, len(rf))))
    for j, ((a, b), lost) in enumerate(zip(rf, loss)):
        if j in foreign_at:
            junk = bytes(rnd.getrandbits(8) for _ in range(PKT_LEN))
            out += bytes([PKT_LEN]) + junk + bytes([rnd.randint(150, 200), 0])
        if lost:
            continue
        payload = stream[a:b]
        out += bytes([len(payload)]) + payload + bytes([(-60 - rnd.randint(0, 30)) & 0xFF, 0])
    d = os.path.join(HERE, '_selftest', name)
    os.makedirs(d, exist_ok=True)
    t = 1.8e9
    with open(os.path.join(d, 'raw.bin'), 'wb') as f:
        i = 0
        while i < len(out):
            n = rnd.randint(1, 4096)
            chunk = bytes(out[i:i + n]); i += n
            t += n / 30000
            f.write(struct.pack(RAW_CHUNK_HDR, t, len(chunk)) + chunk)
    with open(os.path.join(d, 'meta.json'), 'w') as f:
        json.dump(dict(label=name, site='sim', dist_m=0, note=f'p={p} L={L} stale={stale} flush={flush_at}'), f)
    return d, truth


def check(name, d, truth):
    outdir = os.path.join(HERE, '_selftest', 'out')
    r = subprocess.run([sys.executable, os.path.join(HERE, 'field_rx.py'), '--replay', os.path.join(d, 'raw.bin'),
                        '--outdir', outdir], capture_output=True, text=True, encoding='utf-8', errors='replace')
    if r.returncode != 0:
        print(r.stdout, r.stderr)
        return False
    res = sorted(glob.glob(os.path.join(outdir, name + '_replay_*')))[-1]
    ok = True
    for sid, tl in sorted(truth.items()):
        tr = glob.glob(os.path.join(res, f'trace_r1_s{sid}_*pps.txt'))
        if not tr:
            print(f"  [失敗] 段落 {sid} 沒有 trace 檔"); ok = False; continue
        got = [int(c) for c in open(tr[0]).read().strip()]
        diff = sum(1 for x, y in zip(got, tl) if x != y) + abs(len(got) - len(tl))
        lost_t, lost_g = sum(tl), sum(got)
        flag = "OK" if diff == 0 else "不一致"
        if diff:
            ok = False
        print(f"  段落 {sid}: 應有 {len(tl)} 包、真正掉 {lost_t}；分析結果 {len(got)} 包、掉 {lost_g}；逐包差異 {diff} → {flag}")
    txt = open(os.path.join(res, 'summary.txt'), encoding='utf-8-sig').read()
    if '重複收到' in txt:
        print("  [失敗] 出現重複收到（代表紀錄邊界切錯）"); ok = False
    return ok


def main():
    try:
        sys.stdout.reconfigure(errors='replace')
    except Exception:
        pass
    cases = [
        ('aligned_iid', [(113, 30)], 0, None, 0.02, 1, 1),
        ('stale13_gilbert', [(113, 50)], 13, None, 0.05, 4, 2),
        ('stale31_flush', [(113, 40)], 31, 230 * 1500 + 77, 0.10, 8, 3),
        ('heavy_loss', [(113, 30)], 7, None, 0.60, 6, 4),
        ('stale150_lowloss', [(113, 30)], 150, None, 0.005, 2, 5),
    ]
    all_ok = True
    for c in cases:
        print(f"[{c[0]}] 錯位 {c[2]} bytes、flush {'有' if c[3] else '無'}、通道 p={c[4]} L={c[5]}")
        d, truth = scenario(*c)
        all_ok &= check(c[0], d, truth)
    print("\n自我檢查：" + ("全部通過" if all_ok else "有失敗，請把輸出貼給我"))
    shutil.rmtree(os.path.join(HERE, '_selftest'), ignore_errors=True)
    sys.exit(0 if all_ok else 1)


if __name__ == '__main__':
    main()
