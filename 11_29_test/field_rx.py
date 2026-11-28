#!/usr/bin/env python3
"""
field_rx.py — 11/29 戶外實測：接收端紀錄（接 RX 板的電腦執行）

搭配現有 CC1352 v8 RX 韌體，不需要改韌體。只需要 Python 3 + pyserial。
每個 RF 封包都用 field_common.identify() 算出它是 TX 送出的第幾包（slot），
所以 TX 有沒有錯位都能得到正確的「逐包掉包序列」，這就是 FEC 模擬要的實測通道。

用法：
    python field_rx.py --list
    python field_rx.py --label quiet_1km --site quiet --dist 1000 --note "PA+LNA, RX 高 1.5m"
    python field_rx.py --label drone --continuous          TX 用 --loop 時，RX 不自動結束
    python field_rx.py --replay results/quiet_1km_.../raw.bin   重新分析存下的原始資料

結束條件：收到最後一段、且該段預計結束後再過 --end-wait 秒（預設 10）自動結束；
         或 Ctrl+C；或 --max-time。遠距離完全收不到時「不會」自動結束（舊版 15 秒沒封包就停，戶外會誤停）。

輸出資料夾 results/<label>_<日期時間>/：
    meta.json        測試條件（地點、距離、備註、COM port…）
    raw.bin          序列埠原始資料（可 --replay）
    packets.csv      每筆韌體紀錄一列
    per_second.csv   每段每秒（依 TX 送出順序切）的成功率與 RSSI
    bursts.csv       連續掉包長度分布
    trace_r<run>_s<段>_<速率>pps.txt   掉包序列：一行 0/1 字串，第 i 個字元 = 該段第 i 包，1 = 掉包
    summary.txt / summary.json
"""

import argparse
import csv
import json
import os
import statistics
import struct
import sys
import time
from datetime import datetime

from field_common import (PKT_LEN, RAW_CHUNK_HDR, RAW_CHUNK_HDR_LEN, SEG_TAIL, SEG_WARMUP,
                          FirmwareStreamParser, find_port)

CHECKPOINT_S = 30.0


# ---------------------------------------------------------------------------
# 統計
# ---------------------------------------------------------------------------
class Run:
    def __init__(self, run_id, n_segs, order):
        self.run_id = run_id
        self.n_segs = n_segs
        self.order = order              # 第幾個出現的 run（run_id 可能重複，用這個區分）
        self.segs = {}                  # seg_id -> dict(rate, total, start)
        self.rx = {}                    # slot -> (rssi, rx_time)
        self.duplicates = 0
        self.offsets = {}               # 錯位量 -> 次數
        self.latency = []
        self.last_slot = None
        self.first_rx = None
        self.last_rx = None

    def seg_of(self, slot):
        for sid, s in self.segs.items():
            if s['start'] <= slot < s['start'] + s['total']:
                return sid
        return None

    def end_estimate(self):
        """最後一段的預計結束時間（RX 時鐘）；還沒看到最後一段時回傳 None。"""
        last = self.n_segs - 1
        s = self.segs.get(last)
        if s is None or s.get('t_anchor') is None:
            return None
        return s['t_anchor'] + s['total'] / s['rate']


class Stats:
    def __init__(self):
        self.runs = []
        self.cur = None
        self.unidentified = 0
        self.short = 0
        self.records = 0

    def add(self, payload, rssi, status, ident, rx_time):
        self.records += 1
        L = len(payload)
        if ident is None:
            self.unidentified += 1
            return [f"{rx_time:.6f}", '', '', '', '', '', rssi, f"{status:02X}", L, '', 'unidentified', '']
        slot, h, offset = ident
        if L < PKT_LEN:
            # TX 停頓 > 100 ms 時韌體切出的碎片：內容不完整，不算收到這一包（下一個完整封包才算）
            self.short += 1
            return [f"{rx_time:.6f}", '', h['run_id'], slot, '', h['rate'], rssi, f"{status:02X}", L, offset,
                    'short', '']
        run = self.cur
        if (run is None or h['run_id'] != run.run_id or
                (run.last_slot is not None and slot < run.last_slot - 2000)):
            run = Run(h['run_id'], h['n_segs'], len(self.runs) + 1)
            self.runs.append(run)
            self.cur = run
        sid = h['seg_id']
        if sid not in (SEG_WARMUP, SEG_TAIL) and sid not in run.segs:
            run.segs[sid] = dict(rate=h['rate'], total=h['seg_total'], start=h['seq'] - h['seg_index'],
                                 t_anchor=rx_time - h['seg_index'] / h['rate'])
        run.offsets[offset] = run.offsets.get(offset, 0) + 1
        if run.first_rx is None:
            run.first_rx = rx_time
        run.last_rx = rx_time
        run.last_slot = slot if run.last_slot is None else max(run.last_slot, slot)
        if slot in run.rx:
            run.duplicates += 1
            kind = 'duplicate'
        else:
            run.rx[slot] = (rssi, rx_time)
            kind = 'ok'
        lat = (rx_time - h['tx_time']) * 1000.0
        run.latency.append(lat)
        seg_label = {SEG_WARMUP: 'warmup', SEG_TAIL: 'tail'}.get(sid, sid)
        return [f"{rx_time:.6f}", run.order, run.run_id, slot, seg_label, h['rate'], rssi, f"{status:02X}", L,
                offset, kind, f"{lat:.1f}"]


PACKET_HEADER = ['rx_time', 'run', 'run_id', 'slot', 'seg_id', 'rate_pps', 'rssi_dbm', 'status_hex',
                 'fw_len', 'offset', 'kind', 'latency_ms']


def runs_of(mask, val):
    out, n = [], 0
    for m in mask:
        if m == val:
            n += 1
        elif n:
            out.append(n)
            n = 0
    if n:
        out.append(n)
    return out


def seg_mask(run, sid):
    s = run.segs[sid]
    return [0 if (s['start'] + i) in run.rx else 1 for i in range(s['total'])]


def summarize(stats, parser, meta, out_dir, bytes_total, t_begin, t_end, final=True):
    lines = [f"=== 11/29 戶外實測總結：{meta.get('label')} ===",
             f"地點 {meta.get('site') or '-'}，距離 {meta.get('dist_m') or '-'} m，備註：{meta.get('note') or '-'}",
             f"紀錄 {datetime.fromtimestamp(t_begin):%Y-%m-%d %H:%M:%S} 起，共 {t_end - t_begin:.0f} 秒；"
             f"收到 {bytes_total} bytes，韌體紀錄 {stats.records} 筆", ""]
    seg_rows, per_sec_rows, burst_rows = [], [], []

    for run in stats.runs:
        lines.append(f"--- run {run.order}（run_id {run.run_id}，TX 計畫 {run.n_segs} 段）---")
        offs = sorted(run.offsets.items(), key=lambda x: -x[1])
        if offs and (len(offs) > 1 or offs[0][0] != 0):
            lines.append(f"    TX 錯位量（byte : 封包數）：{dict(offs[:5])}（已自動處理，不影響統計）")
        for sid in range(run.n_segs):
            if sid not in run.segs:
                lines.append(f"  [段落 {sid}] 一包都沒收到（對照 TX 紀錄檔確認這段有送）")
                seg_rows.append(dict(run=run.order, run_id=run.run_id, seg_id=sid, received=0))
                continue
            s = run.segs[sid]
            mask = seg_mask(run, sid)
            total = len(mask)
            lost = sum(mask)
            got = total - lost
            psr = 100.0 * got / total
            bursts = runs_of(mask, 1)
            goods = runs_of(mask, 0)
            rss = [run.rx[s['start'] + i][0] for i in range(total) if mask[i] == 0]
            hist = {}
            for b in bursts:
                hist[b] = hist.get(b, 0) + 1
            for b in sorted(hist):
                burst_rows.append([run.order, run.run_id, sid, s['rate'], b, hist[b]])
            # 每秒（依 TX 送出順序切）
            sec_psr = []
            rate = s['rate']
            for blk in range((total + rate - 1) // rate):
                lo, hi = blk * rate, min((blk + 1) * rate, total)
                r = [run.rx[s['start'] + i][0] for i in range(lo, hi) if mask[i] == 0]
                e = hi - lo
                sec_psr.append(100.0 * len(r) / e)
                per_sec_rows.append([run.order, run.run_id, sid, rate, blk, e, len(r), f"{100.0 * len(r) / e:.1f}",
                                     f"{statistics.mean(r):.1f}" if r else '', min(r) if r else '',
                                     max(r) if r else ''])
            L = (lost / len(bursts)) if bursts else 0.0
            row = dict(run=run.order, run_id=run.run_id, seg_id=sid, rate_pps=rate, planned=total, received=got,
                       psr_percent=round(psr, 3), lost=lost, loss_events=len(bursts),
                       mean_burst_L=round(L, 3), burst_max=max(bursts) if bursts else 0,
                       mean_good_run=round(statistics.mean(goods), 1) if goods else None,
                       rssi_mean=round(statistics.mean(rss), 1) if rss else None,
                       rssi_median=statistics.median(rss) if rss else None,
                       rssi_min=min(rss) if rss else None, rssi_max=max(rss) if rss else None,
                       rssi_std=round(statistics.pstdev(rss), 2) if len(rss) > 1 else None,
                       psr_per_sec_min=round(min(sec_psr), 1), psr_per_sec_max=round(max(sec_psr), 1),
                       psr_per_sec_std=round(statistics.pstdev(sec_psr), 2) if len(sec_psr) > 1 else 0.0)
            seg_rows.append(row)
            lines.append(f"  [段落 {sid}] {rate} 包/秒：應收 {total}，實收 {got}，成功率 {psr:.2f}%")
            if rss:
                lines.append(f"      RSSI 平均 {row['rssi_mean']} dBm（中位數 {row['rssi_median']}，"
                             f"最小 {row['rssi_min']}，最大 {row['rssi_max']}，標準差 {row['rssi_std']}）")
            lines.append(f"      掉 {lost} 包，分 {len(bursts)} 次；平均連續掉包長度 L = {L:.2f}，最長 {row['burst_max']}")
            if bursts:
                p1 = hist.get(1, 0) / len(bursts)
                lines.append(f"      長度 1 的 burst 佔 {p1:.1%}（若符合 Gilbert 模型應約為 1/L = {1 / L:.1%}）")
            lines.append(f"      每秒成功率 最低 {row['psr_per_sec_min']}%、最高 {row['psr_per_sec_max']}%、"
                         f"標準差 {row['psr_per_sec_std']}（越大代表通道越不穩定、越不像固定的 p）")
            if final:
                with open(os.path.join(out_dir, f"trace_r{run.order}_s{sid}_{rate}pps.txt"), 'w') as f:
                    f.write(''.join('1' if m else '0' for m in mask) + "\n")
        if run.duplicates:
            lines.append(f"    重複收到 {run.duplicates} 包")
        if run.latency:
            lines.append(f"    延遲中位數約 {statistics.median(run.latency):.0f} ms（兩台電腦有對時才有意義）")
        lines.append("")

    if not stats.runs:
        lines.append("沒有收到任何可辨識的測試封包。")
    lines.append(f"無法辨識的紀錄 {stats.unidentified} 筆、短包碎片 {stats.short} 筆、"
                 f"重新對齊 {parser.resyncs} 次、略過 {parser.skipped_bytes} bytes")
    if stats.unidentified:
        lines.append("    無法辨識 = 內容裡找不到我們的標頭：同頻段其他設備剛好通過 sync word 的封包，或太短的碎片。"
                     "低干擾地點這個數字應該比城市少，可以當作干擾的粗略指標。")
    if stats.short:
        lines.append("    短包碎片 = TX 電腦停頓超過 100 ms，韌體把半包先送出（不列入收到）。很多的話代表 TX 電腦太忙。")
    text = "\n".join(lines)

    def wcsv(name, header, rows):
        with open(os.path.join(out_dir, name), 'w', newline='', encoding='utf-8-sig') as f:
            w = csv.writer(f)
            w.writerow(header)
            w.writerows(rows)

    wcsv('per_second.csv', ['run', 'run_id', 'seg_id', 'rate_pps', 'second', 'expected', 'received',
                            'psr_percent', 'rssi_mean', 'rssi_min', 'rssi_max'], per_sec_rows)
    wcsv('bursts.csv', ['run', 'run_id', 'seg_id', 'rate_pps', 'burst_length', 'count'], burst_rows)
    with open(os.path.join(out_dir, 'summary.txt'), 'w', encoding='utf-8-sig') as f:
        f.write(text + "\n")
    with open(os.path.join(out_dir, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(dict(meta=meta, start_time=t_begin, end_time=t_end, bytes=bytes_total, segments=seg_rows,
                       unidentified=stats.unidentified, short=stats.short, resyncs=parser.resyncs,
                       skipped_bytes=parser.skipped_bytes, final=final), f, ensure_ascii=False, indent=2)
    return text


# ---------------------------------------------------------------------------
# 執行
# ---------------------------------------------------------------------------
def make_out_dir(base, label):
    path = os.path.join(base, f"{label}_{datetime.now():%Y%m%d_%H%M%S}")
    os.makedirs(path, exist_ok=True)
    return path


def live_line(stats, recent, t_since):
    run = stats.cur
    if run is None or not run.rx:
        return f"等待封包中…（已 {t_since:.0f} 秒）"
    sid = run.seg_of(run.last_slot)
    if sid is None:
        tag = "暖機/收尾"
        rate = None
    else:
        s = run.segs[sid]
        tag = f"段落 {sid}/{run.n_segs - 1} | {s['rate']} 包/秒"
        rate = s['rate']
    # 目前段落的累計成功率
    acc = ""
    if sid is not None:
        s = run.segs[sid]
        upto = run.last_slot - s['start'] + 1
        got = sum(1 for i in range(s['start'], run.last_slot + 1) if i in run.rx)
        acc = f"累計 {got}/{upto}（{100.0 * got / upto:.1f}%）"
    n = len(recent)
    sec = f"本秒 {n} 包" + (f"（{100.0 * n / rate:.0f}%）" if rate else "")
    rs = f"RSSI {statistics.mean(recent):.0f} dBm（最低 {min(recent)}）" if recent else "RSSI --"
    idle = time.time() - run.last_rx
    gap = f"  [!] {idle:.0f} 秒沒收到" if idle > 2 else ""
    return f"[{tag}] {acc}  {sec}  {rs}{gap}"


def run_live(args):
    import serial
    port = find_port(args.port, 'RX')
    try:
        ser = serial.Serial(port, args.baud, timeout=0.05)
    except Exception as e:
        sys.exit(f"[錯誤] 無法開啟 {port}：{e}")
    out_dir = make_out_dir(args.outdir, args.label)
    meta = dict(label=args.label, site=args.site, dist_m=args.dist, note=args.note, port=port, baud=args.baud,
                start_local=datetime.now().isoformat(timespec='seconds'), continuous=args.continuous)
    with open(os.path.join(out_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    print(f"RX 板：{port} @ {args.baud}")
    print(f"輸出資料夾：{out_dir}")
    print("Ctrl+C 結束。" + ("（--continuous：不會自動結束）" if args.continuous else
                            f"收完最後一段後約 {args.end_wait:g} 秒自動結束。") + "\n")

    parser, stats = FirmwareStreamParser(), Stats()
    raw_f = open(os.path.join(out_dir, 'raw.bin'), 'wb')
    pkt_f = open(os.path.join(out_dir, 'packets.csv'), 'w', newline='', encoding='utf-8-sig')
    pkt_w = csv.writer(pkt_f)
    pkt_w.writerow(PACKET_HEADER)
    t_begin = time.time()
    last_print = last_flush = last_ckpt = t_begin
    recent, bytes_total = [], 0
    try:
        while True:
            data = ser.read(4096)
            now = time.time()
            if data:
                bytes_total += len(data)
                raw_f.write(struct.pack(RAW_CHUNK_HDR, now, len(data)) + data)
                for payload, rssi, status, ident in parser.feed(data):
                    row = stats.add(payload, rssi, status, ident, now)
                    pkt_w.writerow(row)
                    if row[10] == 'ok':
                        recent.append(rssi)
            if now - last_print >= 1.0:
                print("\r" + live_line(stats, recent, now - t_begin) + "          ", end='', flush=True)
                recent, last_print = [], now
            if now - last_flush >= 2.0:
                raw_f.flush()
                pkt_f.flush()
                last_flush = now
            if now - last_ckpt >= CHECKPOINT_S:
                summarize(stats, parser, meta, out_dir, bytes_total, t_begin, now, final=False)
                last_ckpt = now
            if not args.continuous and stats.cur is not None:
                end = stats.cur.end_estimate()
                if end is not None and now > end + args.end_wait:
                    print(f"\n最後一段已結束 {args.end_wait:g} 秒，自動結束。")
                    break
            if args.max_time and now - t_begin > args.max_time:
                print("\n到達 --max-time，結束。")
                break
    except KeyboardInterrupt:
        print("\n使用者按下 Ctrl+C，結束。")
    finally:
        ser.close()
        raw_f.close()
        pkt_f.close()
    text = summarize(stats, parser, meta, out_dir, bytes_total, t_begin, time.time())
    print("\n" + text)
    print(f"\n所有檔案在：{out_dir}")


def run_replay(args):
    src = args.replay
    src_dir = os.path.dirname(os.path.abspath(src))
    meta = {}
    mp = os.path.join(src_dir, 'meta.json')
    if os.path.exists(mp):
        with open(mp, encoding='utf-8') as f:
            meta = json.load(f)
    meta['label'] = (meta.get('label') or os.path.basename(src_dir)) + '_replay'
    out_dir = make_out_dir(args.outdir, meta['label'])
    with open(os.path.join(out_dir, 'meta.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)
    parser, stats = FirmwareStreamParser(), Stats()
    bytes_total, t_begin, t_end = 0, None, None
    with open(src, 'rb') as f, open(os.path.join(out_dir, 'packets.csv'), 'w', newline='',
                                    encoding='utf-8-sig') as pf:
        pw = csv.writer(pf)
        pw.writerow(PACKET_HEADER)
        while True:
            hdr = f.read(RAW_CHUNK_HDR_LEN)
            if len(hdr) < RAW_CHUNK_HDR_LEN:
                break
            t, n = struct.unpack(RAW_CHUNK_HDR, hdr)
            data = f.read(n)
            t_begin = t if t_begin is None else t_begin
            t_end = t
            bytes_total += len(data)
            for payload, rssi, status, ident in parser.feed(data):
                pw.writerow(stats.add(payload, rssi, status, ident, t))
    if t_begin is None:
        sys.exit("[錯誤] raw.bin 是空的")
    print(summarize(stats, parser, meta, out_dir, bytes_total, t_begin, t_end))
    print(f"\n所有檔案在：{out_dir}")


def main():
    try:
        sys.stdout.reconfigure(errors='replace')
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="11/29 戶外實測接收端")
    ap.add_argument('--port', help='RX 板的 COM port（預設自動偵測，優先 CP210x）')
    ap.add_argument('--baud', type=int, default=921600)
    ap.add_argument('--label', default='test', help='標籤，用在資料夾名稱，例如 quiet_1km')
    ap.add_argument('--site', default='', help='地點類型，例如 quiet / city（分析時用來分組）')
    ap.add_argument('--dist', type=float, default=None, help='TX-RX 距離（公尺）')
    ap.add_argument('--note', default='', help='備註：PA/LNA、天線、高度、天氣、有無遮蔽…')
    ap.add_argument('--outdir', default='results')
    ap.add_argument('--end-wait', type=float, default=10.0, help='最後一段結束後再等幾秒才自動結束（預設 10）')
    ap.add_argument('--continuous', action='store_true', help='不自動結束（TX 用 --loop 時）')
    ap.add_argument('--max-time', type=float, default=0, help='最長紀錄秒數，0 = 不限')
    ap.add_argument('--replay', help='重新分析 raw.bin，不開序列埠')
    ap.add_argument('--list', action='store_true')
    args = ap.parse_args()
    if args.list:
        import serial.tools.list_ports
        for p in serial.tools.list_ports.comports():
            print(f"  {p.device:8s}  {p.description}  [{p.hwid}]")
        return
    if args.replay:
        run_replay(args)
    else:
        run_live(args)


if __name__ == '__main__':
    main()
