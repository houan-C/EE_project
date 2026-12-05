#!/usr/bin/env python3
"""
TX_H265_FEC.py — v4.1 發送端（只用 CPU）

  影片 / 攝影機 → 縮成 320×180（INTER_AREA）→ H.265 GOP2（libx265 ultrafast + zerolatency, info=0）
  → 每一組 I+P 為一個區塊，每幀各自 AES-GCM 加密 → RS 抹除碼 FEC（k 個資料包 + r 個冗餘包）
  → 每包 230 B，固定每秒 113 包寫入 CC1352（沒有資料時送填充封包，維持連續的位元組流）
  → 只送最新的區塊：前一個區塊還沒送完時產生的新區塊，會蓋掉還在等待的舊區塊

兩種壓縮模式（按鍵切換，下一組 I+P 開始生效）：
  '+'：高畫質模式（CRF 34，r = 1）
  '-'：高流暢模式（CRF 38，r = 2）
  'q'：結束

用法：
  python TX_H265_FEC.py --video input.mp4            # 播放影片檔（循環播放）
  python TX_H265_FEC.py --camera 0                   # 使用攝影機
  python TX_H265_FEC.py --video input.mp4 --port 6   # 指定 COM6
  python TX_H265_FEC.py --video input.mp4 --mode quality
需要：opencv-python、numpy、av（PyAV，含 libx265）、cryptography、pyserial
"""
import argparse
import collections
import sys
import threading
import time
from fractions import Fraction

import cv2
import numpy as np

import h265fec_common as C

try:
    import av
except ImportError:
    sys.exit('[錯誤] 找不到 PyAV：pip install av')


# ---------------------------------------------------------------------------
def find_port(explicit):
    import serial.tools.list_ports
    if explicit:
        explicit = explicit.strip()
        return 'COM' + explicit if explicit.isdigit() else explicit
    ports = list(serial.tools.list_ports.comports())
    desc = lambda p: (p.description or '') + ' ' + (p.hwid or '')
    for key in ('Application/User UART', 'XDS110', 'USB', 'UART'):
        cand = [p for p in ports if key in desc(p)]
        if cand:
            return cand[0].device
    if ports:
        return ports[0].device
    sys.exit('[錯誤] 找不到 COM port，請用 --port 指定')


def make_encoder(w, h, fps, mode):
    try:
        enc = av.CodecContext.create('libx265', 'w')
    except Exception:
        enc = av.CodecContext.create('hevc', 'w')      # v4.0.x 的寫法（預設即 libx265）
    enc.width, enc.height = w, h
    enc.pix_fmt = 'yuv420p'
    tb = Fraction(1001, 30000) if abs(fps - 29.97) < 0.05 else Fraction(1, int(round(fps)))
    enc.time_base = tb
    try:
        enc.framerate = 1 / tb
        enc.max_b_frames = 0
    except Exception:
        pass
    enc.gop_size = 2
    enc.options = {'preset': 'ultrafast', 'tune': 'zerolatency', 'crf': str(C.MODES[mode]['crf']),
                   'x265-params': C.X265_PARAMS}
    return enc


# ---------------------------------------------------------------------------
class Sender:
    """固定每秒 113 包。current = 正在送的區塊；pending = 等待中的最新區塊（只保留一個）。"""

    def __init__(self, ser):
        self.ser = ser
        self.lock = threading.Lock()
        self.pending = None
        self.current = collections.deque()
        self.running = True
        self.st = dict(blocks_sent=0, blocks_overwritten=0, data_pkts=0, filler_pkts=0, max_lag_ms=0.0,
                       write_errors=0)
        self.filler_counter = 0

    def submit(self, pkts):
        with self.lock:
            if self.pending is not None:
                self.st['blocks_overwritten'] += 1
            self.pending = pkts

    def run(self):
        period = 1.0 / C.PPS
        t_next = time.perf_counter()
        while self.running:
            now = time.perf_counter()
            if now < t_next:
                time.sleep(max(0.0, t_next - now - 0.0005))
                continue
            lag = (now - t_next) * 1000
            self.st['max_lag_ms'] = max(self.st['max_lag_ms'], lag)
            if lag > 200:                 # 電腦卡頓太久就重新對時，不要一次爆量送出
                t_next = now
            if not self.current:
                with self.lock:
                    if self.pending is not None:
                        self.current.extend(self.pending)
                        self.pending = None
                        self.st['blocks_sent'] += 1
            if self.current:
                pkt = self.current.popleft()
                self.st['data_pkts'] += 1
            else:
                pkt = C.build_filler(self.filler_counter)
                self.filler_counter += 1
                self.st['filler_pkts'] += 1
            try:
                self.ser.write(pkt)
            except Exception:
                self.st['write_errors'] += 1
            t_next += period


class NullSerial:
    """--dry-run：不開 COM port，只測試編碼與 FEC。"""
    def write(self, b):
        return len(b)

    def close(self):
        pass


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group()
    src.add_argument('--video', default=None, help='影片檔（循環播放）')
    src.add_argument('--camera', type=int, default=None, help='攝影機編號')
    ap.add_argument('--port', default=None)
    ap.add_argument('--baud', type=int, default=921600)
    ap.add_argument('--mode', choices=['smooth', 'quality'], default='smooth')
    ap.add_argument('--dry-run', action='store_true', help='不開 COM port')
    ap.add_argument('--no-preview', action='store_true')
    a = ap.parse_args()

    if a.camera is not None:
        cap = cv2.VideoCapture(a.camera)
        is_file = False
    else:
        path = a.video or 'input.mp4'
        cap = cv2.VideoCapture(path)
        is_file = True
    if not cap.isOpened():
        sys.exit('[錯誤] 無法開啟影像來源')
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or np.isnan(fps) or fps < 1:
        fps = 30.0
    sw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    sh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 360
    W = C.ENC_W
    H = int(round(W * sh / sw / 2)) * 2
    print(f'來源 {sw}x{sh} @ {fps:.2f} fps → 編碼 {W}x{H}')

    if a.dry_run:
        ser = NullSerial()
        print('[dry-run] 不開 COM port')
    else:
        import serial
        port = find_port(a.port)
        ser = serial.Serial(port, a.baud, timeout=1, write_timeout=2)
        print(f'TX COM port：{port}')

    crypto = C.Crypto()
    mode = 1 if a.mode == 'quality' else 0
    want_mode = mode
    enc = make_encoder(W, H, fps, mode)
    preview_dec = av.CodecContext.create('hevc', 'r')

    sender = Sender(ser)
    th = threading.Thread(target=sender.run, daemon=True)
    th.start()

    blk = 0
    seq = 0
    pts = 0
    pend_I = None                # (seq, 影像 bytes)
    last_info = dict(k=0, r=0, bytes=0)
    preview = None
    t_frame = time.perf_counter()
    stat_t, stat_frames = time.time(), 0
    enc_fps = 0.0
    win = 'TX H.265 GOP2 + FEC (v4.1)'
    if not a.no_preview:
        cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    print("按 '+' 高畫質模式（CRF 34, r=1）、'-' 高流暢模式（CRF 38, r=2）、'q' 結束")

    def emit_block(frames):
        nonlocal blk
        recs = []
        for typ, s, data in frames:
            recs.append(crypto.seal(typ, mode, s, data))
        pkts, k = C.block_to_packets(blk, recs, C.MODES[mode]['r'])
        sender.submit(pkts)
        last_info.update(k=k, r=C.MODES[mode]['r'], bytes=sum(len(x) for _, _, x in frames))
        blk = (blk + 1) & 0xFFFF

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                if is_file:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                break
            if is_file:                       # 依影片的 fps 播放
                t_frame += 1.0 / fps
                d = t_frame - time.perf_counter()
                if d > 0:
                    time.sleep(d)
                elif d < -0.5:
                    t_frame = time.perf_counter()
            small = cv2.resize(frame, (W, H), interpolation=cv2.INTER_AREA)

            # 模式切換只在一組 I+P 完成後進行（新的編碼器第一幀一定是 I）
            if want_mode != mode and pend_I is None:
                mode = want_mode
                enc = make_encoder(W, H, fps, mode)
                pts = 0
                print(f"切換為{C.MODES[mode]['name']}模式（CRF {C.MODES[mode]['crf']}, r={C.MODES[mode]['r']}）")

            vf = av.VideoFrame.from_ndarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), format='rgb24')
            vf = vf.reformat(format='yuv420p')
            vf.pts = pts
            pts += 1
            for pkt in enc.encode(vf):
                img = bytes(pkt)            # 一個 access unit；I 幀已含 VPS/SPS/PPS
                if pkt.is_keyframe:
                    if pend_I is not None:            # 上一個 I 沒等到 P：單獨送出
                        emit_block([(C.T_I,) + pend_I])
                    pend_I = (seq, img)
                else:
                    if pend_I is not None:
                        emit_block([(C.T_I,) + pend_I, (C.T_P, seq, img)])
                        pend_I = None
                if not a.no_preview:
                    try:
                        for f in preview_dec.decode(av.Packet(img)):
                            preview = f.to_ndarray(format='bgr24')
                    except Exception:
                        pass
                seq += 1
            stat_frames += 1
            if time.time() - stat_t >= 1.0:
                enc_fps = stat_frames / (time.time() - stat_t)
                stat_t, stat_frames = time.time(), 0
                s = sender.st
                print(f"[{C.MODES[mode]['name_en']}] 編碼 {enc_fps:4.1f} fps | 區塊 k={last_info['k']} r={last_info['r']} "
                      f"| 已送 {s['blocks_sent']} 被覆蓋 {s['blocks_overwritten']} | 資料包 {s['data_pkts']} "
                      f"填充包 {s['filler_pkts']} | 最大延遲 {s['max_lag_ms']:.0f} ms", flush=True)

            if not a.no_preview:
                left = cv2.resize(frame, (640, int(640 * sh / sw)))
                right = cv2.resize(preview if preview is not None else small, left.shape[1::-1],
                                   interpolation=cv2.INTER_LINEAR)
                disp = np.hstack([left, right])
                m = C.MODES[mode]
                busy = sender.pending is not None
                for i, txt in enumerate([f"Mode: {m['name_en']}  CRF {m['crf']}  r={m['r']}",
                                         f"Block k={last_info['k']}  I+P {last_info['bytes']} B",
                                         f"Sent {sender.st['blocks_sent']}  Overwritten {sender.st['blocks_overwritten']}",
                                         'Channel: ' + ('BUSY' if busy else 'free')]):
                    cv2.putText(disp, txt, (650, 30 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2)
                cv2.putText(disp, 'Input', (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.imshow(win, disp)
                key = cv2.waitKey(1) & 0xFF
            else:
                key = 255
            if key in (ord('q'), 27):
                break
            if key in (ord('+'), ord('=')):
                want_mode = 1
            elif key in (ord('-'), ord('_')):
                want_mode = 0
    except KeyboardInterrupt:
        pass
    finally:
        sender.running = False
        th.join(timeout=1)
        cap.release()
        ser.close()
        cv2.destroyAllWindows()
        print('結束：', sender.st)


if __name__ == '__main__':
    main()
