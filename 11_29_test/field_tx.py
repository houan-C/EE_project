#!/usr/bin/env python3
"""
field_tx.py — 11/29 戶外實測：發送端（接 TX 板的電腦執行）

搭配現有 CC1352 v8 TX 韌體，不需要改韌體。只需要 Python 3 + pyserial。
封包格式見 field_common.py：每包 230 bytes、內含兩份標頭，所以 TX 錯位也能正確統計，
不需要像 link_test 那樣拔插 TX 板或做 32-byte 對齊校正。

固定每秒 113 包、每包 230 bytes。
流程：暖機 2 秒（RX 不統計）→ 連續送 --duration 秒 → 收尾 0.5 秒
      → 有 --loop 時從頭再來（每輪新的 run_id）

用法：
    python field_tx.py --list
    python field_tx.py --label quiet_1km                  送 2 分 30 秒（預設）
    python field_tx.py --duration 60 --label desk         桌面檢查：送 1 分鐘
    python field_tx.py --loop --label drone               一直重複送，直到 Ctrl+C
"""

import argparse
import csv
import os
import random
import sys
import time
from datetime import datetime

from field_common import (PKT_LEN, SEG_TAIL, SEG_WARMUP, build_packet, find_port)

RATE = 113          # 每秒包數（固定）
WARMUP_S = 2.0
TAIL_S = 0.5


def run_once(ser, segments, run_id, label, outdir):
    """送一輪。回傳 (是否被中斷, 每段紀錄)。"""
    n_segs = len(segments)
    seq = 0
    rows = []
    # 整輪用同一個時間軸排程，段落之間不停頓（停頓 > 100 ms 會讓韌體切出短包）
    t0 = time.perf_counter()
    t_next = t0

    def send(seg_id, rate, idx, total):
        nonlocal seq, t_next
        now = time.perf_counter()
        if t_next > now:
            time.sleep(t_next - now)
        lag = max(0.0, time.perf_counter() - t_next)
        ser.write(build_packet(seq, seg_id, rate, idx, total, time.time(), run_id, n_segs))
        seq += 1
        t_next += 1.0 / rate
        return lag

    first_rate = segments[0][0]
    n_warm = int(WARMUP_S * first_rate)
    print(f"  暖機 {WARMUP_S:g} 秒（{n_warm} 包，RX 不統計）")
    for i in range(n_warm):
        send(SEG_WARMUP, first_rate, i, n_warm)

    for seg_id, (rate, dur) in enumerate(segments):
        total = int(round(rate * dur))
        print(f"\n  [段落 {seg_id}] {rate} 包/秒 × {dur:g} 秒 = {total} 包")
        t_start = time.time()
        p0 = time.perf_counter()
        max_lag = 0.0
        late = 0
        last_print = p0
        sent = 0
        try:
            for idx in range(total):
                lag = send(seg_id, rate, idx, total)
                sent += 1
                max_lag = max(max_lag, lag)
                if lag > 0.05:
                    late += 1
                now = time.perf_counter()
                if now - last_print >= 1.0:
                    last_print = now
                    remain = (total - idx - 1) / rate
                    warn = "  [!] 電腦送不及" if lag > 0.5 else ""
                    print(f"\r    已送 {sent}/{total}，剩約 {remain:4.0f} 秒{warn}    ", end='', flush=True)
        except KeyboardInterrupt:
            rows.append([run_id, seg_id, rate, dur, total, sent, f"{t_start:.3f}", f"{time.time():.3f}",
                         '', f"{max_lag * 1000:.1f}", late, 'aborted'])
            return True, rows, seq
        except Exception as e:
            el = time.perf_counter() - p0
            print(f"\n[錯誤] 寫入序列埠失敗：{e}")
            print(f"    段落開始後 {el:.1f} 秒、已送 {sent} 包時，TX 板不再接收資料。"
                  "通常是板子當機／重開、USB 斷線或供電不穩：請拔插 TX 板 USB 後重跑。")
            rows.append([run_id, seg_id, rate, dur, total, sent, f"{t_start:.3f}", f"{time.time():.3f}",
                         f"{sent / el:.2f}" if el > 0 else '', f"{max_lag * 1000:.1f}", late,
                         f"write_error: {e}"])
            return True, rows, seq
        el = time.perf_counter() - p0
        act = sent / el if el > 0 else 0
        print(f"\r    已送 {sent}/{total}，實際 {act:.1f} 包/秒，最大延遲 {max_lag * 1000:.0f} ms，"
              f"晚超過 50 ms 的有 {late} 包")
        rows.append([run_id, seg_id, rate, dur, total, sent, f"{t_start:.3f}", f"{time.time():.3f}",
                     f"{act:.2f}", f"{max_lag * 1000:.1f}", late, 'ok'])

    last_rate = segments[-1][0]
    n_tail = max(5, int(TAIL_S * last_rate))
    for i in range(n_tail):
        send(SEG_TAIL, last_rate, i, n_tail)
    return False, rows, seq


def main():
    try:
        sys.stdout.reconfigure(errors='replace')
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="11/29 戶外實測發送端")
    ap.add_argument('--port', help='TX 板的 COM port（預設自動偵測）')
    ap.add_argument('--baud', type=int, default=921600)
    ap.add_argument('--duration', type=float, default=150, help='送幾秒（預設 150 = 2 分 30 秒）')
    ap.add_argument('--loop', action='store_true', help='送完一輪後自動再送，直到 Ctrl+C（無人機飛行時用）')
    ap.add_argument('--label', default='test', help='標籤，用在紀錄檔名')
    ap.add_argument('--start-delay', type=float, default=3.0, help='開始前倒數秒數（預設 3）')
    ap.add_argument('--outdir', default='results', help='紀錄檔資料夾（預設 results）')
    ap.add_argument('--list', action='store_true', help='列出 COM port 後結束')
    args = ap.parse_args()

    if args.list:
        import serial.tools.list_ports
        for p in serial.tools.list_ports.comports():
            print(f"  {p.device:8s}  {p.description}")
        return

    if args.duration <= 0:
        sys.exit("[錯誤] --duration 要大於 0")
    segments = [(RATE, args.duration)]
    total = sum(int(round(r * d)) for r, d in segments)
    dur = sum(d for _, d in segments)

    import serial
    port = find_port(args.port, 'TX')
    try:
        ser = serial.Serial(port, args.baud, timeout=1, write_timeout=5)
    except Exception as e:
        sys.exit(f"[錯誤] 無法開啟 {port}：{e}")

    print(f"TX 板：{port} @ {args.baud}")
    print(f"計畫：每秒 {RATE} 包 × {dur:g} 秒 = {total} 包（每包 {PKT_LEN} bytes）"
          f"{'，重複直到 Ctrl+C' if args.loop else ''}")
    print("請確認 RX 端 field_rx.py 已經在執行（晚開也能用，但段落開頭會少算）。")
    for s in range(int(args.start_delay), 0, -1):
        print(f"  {s} 秒後開始…")
        time.sleep(1)

    os.makedirs(args.outdir, exist_ok=True)
    stamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    log_path = os.path.join(args.outdir, f"tx_{args.label}_{stamp}.csv")
    all_rows = []
    rounds = 0
    aborted = False
    try:
        while True:
            run_id = random.randint(1, 255)
            rounds += 1
            print(f"\n=== 第 {rounds} 輪，run_id = {run_id} ===")
            aborted, rows, n = run_once(ser, segments, run_id, args.label, args.outdir)
            all_rows += rows
            if aborted or not args.loop:
                break
    except KeyboardInterrupt:
        aborted = True
    except Exception as e:
        aborted = True
        print(f"\n[錯誤] 寫入序列埠失敗：{e}")
    finally:
        ser.close()

    with open(log_path, 'w', newline='', encoding='utf-8-sig') as f:
        w = csv.writer(f)
        w.writerow(['run_id', 'seg_id', 'rate_pps', 'duration_s', 'planned', 'sent', 'start_time', 'end_time',
                    'actual_rate_pps', 'max_lag_ms', 'late_over_50ms', 'status'])
        w.writerows(all_rows)
    print(f"\n{'已中斷' if aborted else '完成'}，共 {rounds} 輪。TX 紀錄：{log_path}")


if __name__ == '__main__':
    main()
