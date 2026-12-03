#!/usr/bin/env python3
"""
RX_H265_FEC.py — v4.1 接收端（H.265 GOP2 + FEC，RIFE 補幀 + Real-ESRGAN 超解析用 GPU）

  CC1352 韌體紀錄 → 找出 230 B FEC 封包（CRC16）→ 同一區塊收到任意 k 包即 RS 還原
  → AES-GCM 解密並驗證 → H.265 解碼（每個 I 幀都附有 VPS/SPS/PPS，每組 I+P 可獨立解碼）
  → RIFE 佇列（上限 30 張，滿了丟棄）
  → RIFE：前一張與這一張的平均絕對差 < 60 時，先插入中間幀，再放這一張
  → 顯示佇列：每 1/29.97 秒取一張，佇列超過 17 張時丟到剩 17 張
  → Real-ESRGAN 4 倍（320×180 → 1280×720）；關閉時用 INTER_LINEAR 放大
以上 RX 行為與報告 6.5 節的模擬（fec_field/render_video.py，照 Qt_RX_H265/rx_bridge_h265.py）相同。

用法：
  python RX_H265_FEC.py --port 5
      預設在程式資料夾找 engine：Real-ESRGAN 找 realesr-general*.engine → realesr_*.engine，
                                RIFE 找 rife*.engine → flownet*.engine
  python RX_H265_FEC.py --port 5 --sr-model D:\\xxx\\realesr-general-x4v3.engine --rife-model D:\\xxx\\flownet.engine
  python RX_H265_FEC.py --port 5 --backend ort-cuda --sr-model ...onnx --rife-model ...onnx
  python RX_H265_FEC.py --port 5 --no-ai          只用 CPU（不載入模型）
找不到模型或載入失敗時，該功能自動關閉，其他照常運作。

按鍵：r 開關 RIFE、s 開關 Real-ESRGAN、q 結束
需要：opencv-python、numpy、av（PyAV）、cryptography、pyserial；
      GPU：tensorrt + torch（CUDA），或 onnxruntime-gpu
"""
import argparse
import collections
import os
import sys
import threading
import time

import cv2
import numpy as np

import h265fec_common as C

try:
    import av
except ImportError:
    sys.exit('[錯誤] 找不到 PyAV：pip install av')

HERE = os.path.dirname(os.path.abspath(__file__))
DISPLAY_HZ = 30000 / 1001
RIFE_Q_MAX = 30           # rx_bridge：rife_input_q maxsize
DISP_Q_MAX = 60           # rx_bridge：display_q maxsize
DRAIN = 17                # 顯示佇列超過 17 張就丟到剩 17 張
RIFE_DIFF_TH = 60         # 平均絕對差 < 60 才補幀（畫面變化太大時補出來的中間幀會很怪）
OUT_W, OUT_H = 1280, 720


def find_port(explicit):
    import serial.tools.list_ports
    if explicit:
        explicit = explicit.strip()
        return 'COM' + explicit if explicit.isdigit() else explicit
    ports = list(serial.tools.list_ports.comports())
    desc = lambda p: (p.description or '') + ' ' + (p.hwid or '')
    for key in ('CP210', 'Application/User UART', 'XDS110', 'USB', 'UART'):
        cand = [p for p in ports if key in desc(p)]
        if cand:
            return cand[0].device
    if ports:
        return ports[0].device
    sys.exit('[錯誤] 找不到 COM port，請用 --port 指定')


def make_decoder():
    d = av.CodecContext.create('hevc', 'r')
    try:
        d.thread_type = 'SLICE'        # 避免多執行緒解碼造成一幀以上的延遲
    except Exception:
        pass
    return d


def load_models(a):
    """回傳 (rife, sr)；載入失敗的為 None。"""
    if a.no_ai:
        return None, None
    try:
        import ai_models as M
    except Exception as e:
        print(f'[AI] 無法匯入 ai_models：{e}')
        return None, None
    ext = '.engine' if a.backend == 'trt' else '.onnx'
    out = []
    for label, explicit, pats, cls in (
            ('RIFE', a.rife_model, [('rife', ext), ('flownet', ext)], M.RIFE),
            ('Real-ESRGAN', a.sr_model, [('realesr-general', ext), ('realesr_', ext)], M.SR)):
        path = M.find_model(explicit, HERE, pats)
        if path is None:
            print(f'[AI] 找不到 {label} 模型（{explicit or "程式資料夾內的 *" + ext}），{label} 關閉')
            out.append(None)
            continue
        try:
            m = cls(path, a.backend)
            print(f'[AI] {label}：{path}（{a.backend}）')
            out.append(m)
        except Exception as e:
            print(f'[AI] {label} 載入失敗（{path}）：{e}')
            out.append(None)
    return out[0], out[1]


class Receiver:
    """序列埠 → FEC → 解密 → 解碼，解碼後的畫面放進 RIFE 佇列。"""

    def __init__(self, ser):
        self.ser = ser
        self.fw = C.FirmwareParser()
        self.re = C.PacketReassembler()
        self.blocks = C.BlockAssembler(C.Crypto())
        self.dec = make_decoder()
        self.rife_q = collections.deque()
        self.cv = threading.Condition()
        self.running = True
        self.rssi = None
        self.mode = None
        self.pkt_times = collections.deque()
        self.decode_errors = 0
        self.rife_q_drops = 0

    def run(self):
        while self.running:
            try:
                data = self.ser.read(1024)
            except Exception:
                time.sleep(0.05)
                continue
            if not data:
                continue
            now = time.time()
            for payload, rssi in self.fw.feed(data):
                self.rssi = rssi
                for blk, idx, k, r, pay in self.re.feed(payload):
                    self.pkt_times.append(now)
                    recs = self.blocks.feed(blk, idx, k, r, pay)
                    if recs:
                        self.handle(recs)
            while self.pkt_times and now - self.pkt_times[0] > 1.0:
                self.pkt_times.popleft()

    def handle(self, recs):
        for typ, mode, seq, data in recs:
            self.mode = mode
            try:
                for f in self.dec.decode(av.Packet(data)):
                    img = f.to_ndarray(format='bgr24')
                    with self.cv:
                        if len(self.rife_q) < RIFE_Q_MAX:
                            self.rife_q.append(img)
                            self.cv.notify()
                        else:
                            self.rife_q_drops += 1
            except Exception:
                self.decode_errors += 1
                self.dec = make_decoder()


class Interpolator:
    """RIFE 執行緒：依序取出解碼畫面，需要時先插入中間幀，再放進顯示佇列。"""

    def __init__(self, rx, rife):
        self.rx, self.rife = rx, rife
        self.enabled = rife is not None
        self.disp_q = collections.deque()
        self.lock = threading.Lock()
        self.prev = None
        self.n_mid = 0
        self.ms = 0.0
        self.errors = 0

    def put(self, item):
        with self.lock:
            if len(self.disp_q) < DISP_Q_MAX:
                self.disp_q.append(item)

    def run(self):
        rx = self.rx
        while rx.running:
            with rx.cv:
                if not rx.rife_q:
                    rx.cv.wait(timeout=0.2)
                    continue
                frm = rx.rife_q.popleft()
            prev = self.prev
            if self.enabled and prev is not None and prev.shape == frm.shape:
                if float(np.mean(cv2.absdiff(prev, frm))) < RIFE_DIFF_TH:
                    try:
                        t0 = time.perf_counter()
                        mid = self.rife.interp(prev, frm)
                        self.ms = 0.9 * self.ms + 0.1 * (time.perf_counter() - t0) * 1000 if self.ms else \
                            (time.perf_counter() - t0) * 1000
                        self.put((mid, True))
                        self.n_mid += 1
                    except Exception as e:
                        self.errors += 1
                        if self.errors <= 3:
                            print(f'[RIFE 錯誤] {e}')
            self.put((frm, False))
            self.prev = frm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--port', default=None)
    ap.add_argument('--baud', type=int, default=921600)
    ap.add_argument('--backend', default='trt', choices=['trt', 'ort-cuda', 'ort-cpu'])
    ap.add_argument('--rife-model', default=None, help='RIFE（flownet）engine 或 ONNX 路徑')
    ap.add_argument('--sr-model', default=None, help='Real-ESRGAN（realesr-general-x4v3）engine 或 ONNX 路徑')
    ap.add_argument('--no-ai', action='store_true', help='不載入 RIFE、Real-ESRGAN（只用 CPU）')
    a = ap.parse_args()

    rife, sr = load_models(a)
    import serial
    port = find_port(a.port)
    ser = serial.Serial(port, a.baud, timeout=0.05)
    print(f'RX COM port：{port}')

    rx = Receiver(ser)
    ip = Interpolator(rx, rife)
    sr_on = sr is not None
    threads = [threading.Thread(target=rx.run, daemon=True), threading.Thread(target=ip.run, daemon=True)]
    for t in threads:
        t.start()

    win = 'RX H.265 GOP2 + FEC + RIFE + Real-ESRGAN (v4.1)'
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, OUT_W, OUT_H)
    shown_img = np.zeros((OUT_H, OUT_W, 3), np.uint8)
    shown, shown_mid = collections.deque(), collections.deque()
    sr_ms, sr_err = 0.0, 0
    is_mid = False
    t_next = time.perf_counter()
    last_print = time.time()
    try:
        while True:
            now = time.perf_counter()
            if now < t_next:
                time.sleep(t_next - now)
            t_next += 1.0 / DISPLAY_HZ
            if time.perf_counter() - t_next > 0.5:          # 落後太多（例如視窗被拖動）就重設時脈
                t_next = time.perf_counter()

            item = None
            with ip.lock:
                if ip.disp_q:
                    item = ip.disp_q.popleft()
                    while len(ip.disp_q) > DRAIN:
                        item = ip.disp_q.popleft()
                qn = len(ip.disp_q)
            if item is not None:
                frm, is_mid = item
                out = None
                if sr_on:
                    try:
                        t0 = time.perf_counter()
                        out = sr.upscale(frm)
                        dt = (time.perf_counter() - t0) * 1000
                        sr_ms = 0.9 * sr_ms + 0.1 * dt if sr_ms else dt
                    except Exception as e:
                        sr_err += 1
                        if sr_err <= 3:
                            print(f'[SR 錯誤] {e}')
                if out is None or out.shape[1] != OUT_W:
                    hh = OUT_W * frm.shape[0] // frm.shape[1]
                    out = cv2.resize(frm if out is None else out, (OUT_W, hh), interpolation=cv2.INTER_LINEAR)
                shown_img = out
                tnow = time.time()
                shown.append(tnow)
                if is_mid:
                    shown_mid.append(tnow)
            tnow = time.time()
            for dq in (shown, shown_mid):
                while dq and tnow - dq[0] > 1.0:
                    dq.popleft()

            frame = shown_img.copy()
            st = rx.blocks.st
            psr = min(len(rx.pkt_times) / C.PPS * 100, 100)
            mode = C.MODES[rx.mode]['name_en'] if rx.mode in (0, 1) else '-'
            rife_txt = 'ON' if (ip.enabled and rife is not None) else ('OFF' if rife is not None else 'N/A')
            sr_txt = 'ON' if (sr_on and sr is not None) else ('OFF' if sr is not None else 'N/A')
            lines = [f'FPS {len(shown):2d} (RIFE {len(shown_mid):2d})   Mode {mode}   '
                     f'RSSI {rx.rssi if rx.rssi is not None else "-"} dBm',
                     f'Packet success {psr:5.1f}%   Queue {qn}',
                     f"Blocks OK {st['blocks_ok']} (FEC {st['blocks_fec']})  Lost {st['blocks_lost']}  "
                     f"AuthFail {st['auth_fail']}",
                     f'RIFE [r] {rife_txt}   SR [s] {sr_txt}' + ('   (RIFE frame)' if is_mid else '')]
            for i, txt in enumerate(lines):
                cv2.putText(frame, txt, (16, 36 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(frame, txt, (16, 36 + 34 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(win, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord('q'), 27):
                break
            if key == ord('r') and rife is not None:
                ip.enabled = not ip.enabled
            if key == ord('s') and sr is not None:
                sr_on = not sr_on
            if not all(t.is_alive() for t in threads):
                break
            if time.time() - last_print >= 1.0:
                last_print = time.time()
                print(f'[RX] FPS {len(shown):2d}（RIFE {len(shown_mid):2d}）| PSR {psr:5.1f}% | RSSI {rx.rssi} | '
                      f"OK {st['blocks_ok']} FEC {st['blocks_fec']} Lost {st['blocks_lost']} Auth {st['auth_fail']} | "
                      f'RIFE {ip.ms:.0f} ms、SR {sr_ms:.0f} ms | 解碼錯誤 {rx.decode_errors} | '
                      f'RIFE 佇列滿丟棄 {rx.rife_q_drops} | 重新同步 {rx.fw.resyncs}', flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        rx.running = False
        for t in threads:
            t.join(timeout=1)
        ser.close()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
