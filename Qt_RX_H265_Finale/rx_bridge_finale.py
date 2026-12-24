#!/usr/bin/env python3
"""
rx_bridge_finale.py  —  Qt 介面 (RX_FINALE) 與 FINALE 接收核心之間的橋接程式

封包格式、FEC、解密、H.265 解碼、AI 重建全部直接呼叫 FINALE/core，
所以只要 FINALE/tx.py 和 FINALE/core 是同一版，這裡就收得到，不會有兩份協定不同步的問題。

用法（平常由 Qt 自動啟動，也可以手動跑來看錯誤訊息）：
    python rx_bridge_finale.py COM3          實際硬體 (FINALE/tx.py)
    python rx_bridge_finale.py udp:5500      模擬器   (FINALE/sim_tx.py)

stdin（Qt → bridge，一行一個指令）：
    SR_ON / SR_OFF / RIFE_ON / RIFE_OFF / DUAL_ON / DUAL_OFF / VIEW <寬> <高> / QUIT

stdout（bridge → Qt，二進位）：
    b'FNLX' + type(1B) + length(4B little-endian) + payload
    type 1 = JPEG 畫面，type 2 = JSON 狀態
"""

import argparse
import collections
import json
import os
import struct
import sys
import threading
import time
import traceback

# ==============================================================================
#  stdout 只留給二進位資料；其他人（含 FINALE 模組、CUDA）的 print 一律改走 stderr，
#  否則文字會插進 JPEG 中間把畫面弄壞。
# ==============================================================================
_out_fd = os.dup(1)
os.dup2(2, 1)
if sys.platform == "win32":
    import msvcrt
    msvcrt.setmode(_out_fd, os.O_BINARY)
_out = os.fdopen(_out_fd, "wb")
_out_lock = threading.Lock()

MSG_FRAME, MSG_STATUS = 1, 2


def send(msg_type, payload):
    try:
        with _out_lock:
            _out.write(struct.pack("<4sBI", b"FNLX", msg_type, len(payload)))
            _out.write(payload)
            _out.flush()
    except (OSError, ValueError):
        os._exit(0)          # Qt 已關閉，直接結束並釋放 COM 埠


def send_status(d):
    send(MSG_STATUS, json.dumps(d, ensure_ascii=False).encode("utf-8"))


# ==============================================================================
#  找到 FINALE/core：環境變數 FINALE_ROOT → 本資料夾的上一層 → D:\EE_project
# ==============================================================================
HERE = os.path.dirname(os.path.abspath(__file__))


def find_finale_root():
    for root in (os.environ.get("FINALE_ROOT"), os.path.dirname(HERE), r"D:\EE_project"):
        if root and os.path.isfile(os.path.join(root, "FINALE", "core", "rx_pipeline.py")):
            return root
    raise FileNotFoundError("找不到 FINALE/core（本資料夾要放在 EE_project 底下，或設定環境變數 FINALE_ROOT）")


try:
    sys.path.insert(0, find_finale_root())
    import cv2
    import numpy as np
    from FINALE.core.protocol import (
        BlockAssembler, Crypto, DEFAULT_MODE_ID, MODE_BY_ID,
        REC_FMT, REC_HDR_LEN, REC_MAGIC, T_I, _newer)
    from FINALE.core.rx_pipeline import RxEngine
    from FINALE.core.stvsr_engine import HybridStvsrEngine
    from FINALE.core.transport import DEFAULT_BAUD, SerialRxTransport, UdpSimRxTransport
except Exception as exc:
    traceback.print_exc()
    send_status({"fatal": f"{type(exc).__name__}: {exc}"})
    sys.exit(1)

JPEG_QUALITY = 90
SLACK_GOPS = 4.0          # 用最近幾個 GOP 判斷有沒有積壓；調小延遲略低，但掉包時較容易頓一下
SLACK_KEEP_SEC = 0.05     # 保留這麼多緩衝，低於這個值就不再加速


# ==============================================================================
#  連線：獨立讀取執行緒 + 斷線自動重連
#  （RS 解碼最久可達約 0.1 秒，若和讀取共用執行緒，Windows 預設 4 KB 的序列緩衝可能溢位掉包）
# ==============================================================================
class LinkTransport:
    def __init__(self, opener, label):
        self._opener, self.label = opener, label
        self.state, self.error = "opening", ""        # opening / open / busy / missing / error
        self._q = collections.deque(maxlen=2000)
        self._ev = threading.Event()
        self._closed = threading.Event()
        self._th = threading.Thread(target=self._loop, name="LinkReader", daemon=True)
        self._th.start()

    def _fail(self, exc):
        text = str(exc)
        self.error = text
        if "PermissionError" in text or "Access is denied" in text:
            self.state = "busy"
        elif "FileNotFoundError" in text or "No such file" in text:
            self.state = "missing"
        else:
            self.state = "error"
        print(f"[Link] {self.label}: {text}  (retry in 1.5 s)", file=sys.stderr, flush=True)

    def _loop(self):
        while not self._closed.is_set():
            inner = None
            try:
                inner = self._opener()
                self.state, self.error = "open", ""
                print(f"[Link] opened {self.label}", file=sys.stderr, flush=True)
                while not self._closed.is_set():
                    data = inner.read(4096)
                    if data:
                        self._q.append(data)
                        self._ev.set()
            except Exception as exc:
                self._fail(exc)
            finally:
                if inner is not None:
                    inner.close()
            self._closed.wait(1.5)

    def read(self, _nbytes=4096):
        if not self._q:
            self._ev.clear()
            if not self._q:
                self._ev.wait(0.05)
        return self._q.popleft() if self._q else b""

    def close(self):
        self._closed.set()
        self._th.join(timeout=0.5)


def make_transport(link, baud):
    if link.lower().startswith("udp:"):
        port = int(link.split(":", 1)[1])
        return LinkTransport(lambda: UdpSimRxTransport(port=port), f"UDP {port}")

    class LowLatencySerial(SerialRxTransport):
        # FINALE 的 read(4096) 會等到逾時 50 ms 才回傳；這裡一有資料就拿走
        def read(self, nbytes=4096):
            return self._ser.read(max(1, min(nbytes, self._ser.in_waiting)))

    def open_serial():
        tr = LowLatencySerial(port=link, baud=baud)
        try:
            tr._ser.set_buffer_size(rx_size=1 << 18)   # 只有 Windows 版 pyserial 有
        except Exception:
            pass
        return tr
    return LinkTransport(open_serial, link)


# ==============================================================================
#  區塊組裝：在 FINALE 的 BlockAssembler 上加兩件事
#
#  1. TX 重啟偵測
#     TX 每次重開，GOP 區塊編號都從 0 開始；FINALE 的 BlockAssembler 會把它們當成舊區塊
#     全部丟掉，直到編號追過重啟前的值為止（TX 先前跑多久，畫面就卡多久）。
#     同一次傳送中編號只會往上加，所以連續收到 3 個「更舊」區塊的封包就代表 TX 重開了。
#
#  2. 提早解碼
#     TX 先送資料封包、再送 FEC 封包，每張畫面又是各自加密，所以前面的封包只要連續到齊，
#     第一張畫面就能先解，不必等整個 GOP。有掉包時照原本的方式等 FEC 還原。
# ==============================================================================
class LiveAssembler(BlockAssembler):
    def __init__(self, crypto):
        super().__init__(crypto)
        self._stale = []
        self.tx_restarts = 0

    def reset(self):
        super().reset()
        self._stale = []
        self.tx_restarts = 0

    def feed(self, blk, idx, k, r, yolo_alert, payload):
        pkt = (blk, idx, k, r, yolo_alert, payload)
        if k > 0 and self.last_done is not None and blk != self.last_done and not _newer(blk, self.last_done):
            if self._stale and self._stale[0][0] != blk:
                self._stale = []
            self._stale.append(pkt)
            if len(self._stale) < 3:
                return None
            held, self._stale = self._stale, []
            self.pend.clear()
            self.last_done = None
            self.tx_restarts += 1
            print("[RX] TX restart detected, block counter re-synced", file=sys.stderr, flush=True)
            return [rec for p in held for rec in (self._feed_one(*p) or [])] or None
        if k > 0:
            self._stale = []
        return self._feed_one(*pkt)

    def _feed_one(self, blk, idx, k, r, yolo_alert, payload):
        before = self.pend.get(blk)
        sent = before.get("sent", 0) if before else 0         # 這個區塊已經先交出去幾張
        recs = super().feed(blk, idx, k, r, yolo_alert, payload)
        if recs:
            return recs[sent:] or None
        b = self.pend.get(blk)
        return self._early(b) if b is not None and k > 0 else None

    def _early(self, b):
        n = b.get("run", 0)
        head = b.setdefault("head", bytearray())              # 從頭開始、連續到齊的資料
        while n < b["k"] and n in b["pkts"]:
            head += b["pkts"][n]
            n += 1
        if n == b.get("run", 0):
            return None
        b["run"] = n
        out = []
        pos = b.get("pos", 0)
        while pos + REC_HDR_LEN <= len(head):
            magic, _, _, _, clen = struct.unpack(REC_FMT, head[pos:pos + REC_HDR_LEN])
            end = pos + REC_HDR_LEN + clen
            if magic != REC_MAGIC or end > len(head):
                break
            rec = self.c.open_block(bytes(head[pos:end]))
            if not rec:
                break
            out += rec
            pos = end
        b["pos"] = pos
        b["sent"] = b.get("sent", 0) + len(out)
        return out or None


# ==============================================================================
#  AI 引擎外殼
#  先用 CPU 放大讓畫面立刻出來，TensorRT 在背景載入完再換上去；
#  推論出錯時退回 CPU 放大，不會整個黑畫面。
# ==============================================================================
class StvsrHost:
    def __init__(self):
        self._cpu = HybridStvsrEngine(enable_ai=False)
        self._ai = None
        self._fails = 0
        self.state = "loading"            # loading / ready / unavailable / error
        self.status_msg = ""

    sr_available = property(lambda s: s._ai is not None and s._ai.sr_available)
    rife_available = property(lambda s: s._ai is not None and s._ai.rife_available)
    last_sr_ms = property(lambda s: s._ai.last_sr_ms if s._ai else 0.0)
    last_rife_ms = property(lambda s: s._ai.last_rife_ms if s._ai else 0.0)

    def attach(self, eng):
        self.status_msg = eng.status_msg
        if eng.sr_available or eng.rife_available:
            self._ai, self.state = eng, "ready"
        else:
            self.state = "unavailable"

    def process_keyframe(self, prev, bgr, sr_on, rife_on):
        """每張輸出都附上同一時刻的原始畫面：[((輸出, 原始), 是否中間幀), ...]"""
        before = prev["bgr_lr"] if prev else bgr              # 中間幀的時刻，畫面上最新的原始幀還是前一張
        out, state = self._enhance(prev, bgr, sr_on, rife_on)
        return [((img, before if mid else bgr), mid) for img, mid in out], state

    def _enhance(self, prev, bgr, sr_on, rife_on):
        ai = self._ai
        if ai is not None and (sr_on or rife_on):
            try:
                out = ai.process_keyframe(prev, bgr, sr_on=sr_on, rife_on=rife_on)
                self._fails = 0
                return out
            except Exception as exc:
                traceback.print_exc()
                self._fails += 1
                if self._fails >= 3:
                    self._ai, self.state = None, "error"
                    self.status_msg = f"{type(exc).__name__}: {exc}"
                prev = None
        return self._cpu.process_keyframe(prev, bgr, sr_on=False, rife_on=False)


# ==============================================================================
#  接收引擎：FINALE RxEngine + 上面的修正 + 配合「一次來一整個 GOP」的播放節拍
# ==============================================================================
class QtRxEngine(RxEngine):
    def __init__(self, host):
        super().__init__(stvsr=host)
        self._blocks = LiveAssembler(Crypto())
        self._next_t = 0.0
        self._depth = collections.deque()                     # (時間, 取走一張後佇列還剩幾張)
        self._rate_key = None
        self.undecoded = 0                                    # 已解密、但 H.265 解不出畫面的張數
        self._gops = collections.deque(maxlen=4)              # (I 幀到達時間, 在它之前的累計張數)，算實收幀率用

    def _decode_block(self, recs, now):
        if recs[0][0] == T_I:
            self._gops.append((time.perf_counter(), self._frames_ok))
        want = self._frames_ok + len(recs)
        super()._decode_block(recs, now)
        if self._frames_ok < want:
            self.undecoded += want - self._frames_ok
            if self.undecoded <= 30:
                print(f"[RX] {want - self._frames_ok}/{len(recs)} frame(s) not decoded, "
                      f"seq {[r[2] for r in recs]} type {[r[0] for r in recs]}", file=sys.stderr, flush=True)

    def rx_fps(self):
        """實際收到的影像幀率。畫面是一個 GOP 一批到的，所以用最近幾個 GOP 的間隔算才不會亂跳。"""
        g = list(self._gops)
        if len(g) < 2:
            return 0.0
        mode = MODE_BY_ID.get(self._active_mode_id, MODE_BY_ID[DEFAULT_MODE_ID])
        idle = time.perf_counter() - g[-1][0]
        span = g[-1][0] - g[0][0]
        if idle > 2.0 * mode.gop / mode.tx_fps:               # 太久沒有新的 GOP：讓數字往下掉
            span += idle
        return (g[-1][1] - g[0][1]) / max(span, 1e-3)

    def next_frame(self):
        """到了該顯示下一張的時間就回傳 (輸出, 原始)，否則回傳 None。"""
        now = time.perf_counter()
        if now < self._next_t:
            return None
        mode = MODE_BY_ID.get(self._active_mode_id, MODE_BY_ID[DEFAULT_MODE_ID])
        rife = self.rife_enabled and self.stvsr.rife_available
        hz = mode.rife_fps if rife else mode.tx_fps
        burst = mode.gop * (mode.rife_mult if rife else 1)    # 一個 GOP 解出來的張數

        with self._disp_lock:
            q = self._disp_q
            if len(q) > 2.5 * burst:                          # 落後太多：直接追上
                while len(q) > burst:
                    q.popleft()
            if not q:
                return None
            frame, is_interp, _ = q.popleft()
            left = len(q)

        # 佇列在最近幾個 GOP 內「最少的時候」還剩多少，就是白白多等的延遲；稍微加速把它消掉。
        # （只看當下長度不準：每批剛到時本來就會變長。）
        if self._rate_key != (mode.key, rife):
            self._rate_key = (mode.key, rife)
            self._depth.clear()
        self._depth.append((now, left))
        window = SLACK_GOPS * mode.gop / mode.tx_fps
        while now - self._depth[0][0] > window:
            self._depth.popleft()
        slack = min(n for _, n in self._depth) / hz if now - self._depth[0][0] > 0.8 * window else 0.0
        speed = 1.15 if slack > 0.20 else (1.07 if slack > SLACK_KEEP_SEC else 1.0)
        step = 1.0 / (hz * speed)
        self._next_t = self._next_t + step if now - self._next_t < step else now + step

        t = time.time()
        with self._lock:
            self._disp_times.append(t)
            if is_interp:
                self._interp_times.append(t)
        return frame


# ==============================================================================
#  畫面輸出：單畫面，或「左＝原始、右＝AI 優化」雙畫面
# ==============================================================================
class BarFinder:
    """找出影像左右的黑邊（手機鏡頭的正方形畫面塞在 16:9 裡）。

    黑邊永遠是黑的，所以取最近 HISTORY 張裡「最窄」的結果；只是剛好拍到暗處不會被誤裁。
    """
    HISTORY = 30
    DARK = 24            # 亮度低於這個值算黑（H.265 壓縮後黑邊不一定剛好是 0）
    MIN_FRAC = 0.05      # 單邊至少佔 5% 寬才算黑邊
    TRIM = 2             # 多裁 2 px，去掉黑邊交界的亮線

    def __init__(self):
        self._seen = collections.deque(maxlen=self.HISTORY)
        self._last = None
        self.span = None

    def update(self, lr):
        """回傳有內容的欄位範圍 (x0, x1)，座標是原始 480 寬。"""
        w = lr.shape[1]
        if lr is self._last:
            return self.span
        self._last = lr
        lit = np.flatnonzero(np.percentile(lr.max(axis=2), 98, axis=0) >= self.DARK)
        if len(lit):                                          # 整張全黑時沒有參考價值，跳過
            self._seen.append((int(lit[0]), int(w - 1 - lit[-1])))
        left = min((a for a, _ in self._seen), default=0)
        right = min((b for _, b in self._seen), default=0)
        if min(left, right) < self.MIN_FRAC * w or abs(left - right) > 0.05 * w:
            span = (0, w)                                     # 沒有黑邊，或左右不對稱（不是黑邊）
        else:
            span = (left + self.TRIM, w - right - self.TRIM)
        # 壓縮雜訊會讓邊界差 1～2 px，差這麼少就不動，免得畫面一直微微縮放
        if self.span is None or max(abs(a - b) for a, b in zip(span, self.span)) > 3:
            self.span = span
        return self.span


class Renderer:
    GAP = 12

    def __init__(self):
        self._bars = BarFinder()
        self._key = None
        self._left = None

    def single(self, pair, vw, vh):
        frame = pair[0]
        h, w = frame.shape[:2]
        scale = min(vw / w, vh / h)
        if 0.05 < scale < 1.0:            # 先縮到影像區大小再壓縮：比 Qt 縮圖清楚，也省傳輸量
            frame = cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
        return frame

    def dual(self, pair, vw, vh):
        out, raw = pair
        x0, x1 = self._bars.update(raw)
        half = (vw - self.GAP) // 2
        scale = min(half / (x1 - x0), vh / raw.shape[0])
        pw, ph = max(1, round((x1 - x0) * scale)), max(1, round(raw.shape[0] * scale))

        key = (id(raw), x0, x1, pw, ph)
        if key != self._key:                                  # 原始畫面沒換就不用重算
            # 和兩個模型都關掉時一樣，用一般的雙線性放大
            self._left = cv2.resize(raw[:, x0:x1], (pw, ph), interpolation=cv2.INTER_LINEAR)
            self._key, self._raw = key, raw
        k = out.shape[1] / raw.shape[1]
        crop = out[:, round(x0 * k):round(x1 * k)]
        right = cv2.resize(crop, (pw, ph), interpolation=cv2.INTER_AREA if pw < crop.shape[1] else cv2.INTER_LINEAR)

        canvas = np.zeros((ph, 2 * half + self.GAP, 3), np.uint8)
        a = (half - pw) // 2                                  # 各自置中在自己那一半，和上方標題對齊
        b = half + self.GAP + a
        canvas[:, a:a + pw] = self._left
        canvas[:, b:b + pw] = right
        return canvas


# ==============================================================================
#  主程式
# ==============================================================================
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("link", help="COM3 或 udp:5500")
    ap.add_argument("--baud", type=int, default=DEFAULT_BAUD)
    ap.add_argument("--view", default="1280x720", help="Qt 影像區大小")
    ap.add_argument("--sr", type=int, default=1)
    ap.add_argument("--rife", type=int, default=1)
    ap.add_argument("--dual", type=int, default=0, help="1 = 左原始、右 AI 的雙畫面")
    ap.add_argument("--no-ai", action="store_true")
    args = ap.parse_args()

    want = {"sr": bool(args.sr), "rife": bool(args.rife), "dual": bool(args.dual)}
    view = [int(v) for v in args.view.lower().split("x")]
    host = StvsrHost()
    rx = QtRxEngine(host)
    link = make_transport(args.link, args.baud)
    rx.start(link)

    def apply_ai():
        rx.set_sr_enabled(want["sr"] or want["dual"])         # 雙畫面時右邊固定兩個模型都開
        rx.set_rife_enabled(want["rife"] or want["dual"])

    def quit_now():
        link.close()
        os._exit(0)

    def stdin_loop():
        for line in sys.stdin:
            cmd = line.split()
            if not cmd:
                continue
            if cmd[0] in ("SR_ON", "SR_OFF"):
                want["sr"] = cmd[0] == "SR_ON"
                apply_ai()
            elif cmd[0] in ("RIFE_ON", "RIFE_OFF"):
                want["rife"] = cmd[0] == "RIFE_ON"
                apply_ai()
            elif cmd[0] in ("DUAL_ON", "DUAL_OFF"):
                want["dual"] = cmd[0] == "DUAL_ON"
                apply_ai()
            elif cmd[0] == "VIEW" and len(cmd) == 3:
                view[:] = [int(cmd[1]), int(cmd[2])]
            elif cmd[0] == "QUIT":
                break
        quit_now()                        # QUIT 或 Qt 已關閉

    def ai_then_stdin():
        # Windows 上若有執行緒正卡在讀 stdin，同時 import torch / tensorrt 可能會鎖死，
        # 所以一定要等 AI 載入完才開始讀指令（這段期間的指令會先排在管線裡）。
        try:
            host.attach(HybridStvsrEngine(enable_ai=not args.no_ai))
        except Exception as exc:
            traceback.print_exc()
            host.state, host.status_msg = "error", f"{type(exc).__name__}: {exc}"
        print(f"[AI] {host.state}: {host.status_msg}", file=sys.stderr, flush=True)
        apply_ai()
        stdin_loop()

    def status_loop():
        while True:
            s = rx.snapshot()
            m = s["mode"]
            if link.state != "open":
                state = link.state
            elif s["psr_pct"] > 0:
                state = "receiving"
            else:
                state = "lost" if s["packets"] else "waiting"
            send_status({
                "state": state, "error": link.error,
                "out_fps": s["display_fps"], "rx_fps": rx.rx_fps() if state == "receiving" else 0.0,
                "rssi": s["rssi_dbm"], "psr": s["psr_pct"], "frames": s["frames_ok"],
                "has_mode": s["frames_ok"] > 0, "mode": m.key, "crf": m.crf,
                "mode_tx_fps": m.tx_fps, "mode_out_fps": m.rife_fps,
                "fec_saved": s["blocks_fec"], "blocks_ok": s["blocks_ok"],
                "blocks_lost": s["blocks_lost"], "auth_fail": s["auth_fail"],
                "undecoded": rx.undecoded, "bad_crc": s["bad_crc"], "resyncs": s["resyncs"],
                "tx_restarts": rx._blocks.tx_restarts, "queue": s["disp_q"],
                "yolo": s["yolo_alert"],
                "ai": host.state, "ai_msg": host.status_msg,
                "sr_ok": s["sr_available"], "sr_on": s["sr_on"] and s["sr_available"], "sr_ms": s["sr_ms"],
                "rife_ok": s["rife_available"], "rife_on": s["rife_on"] and s["rife_available"], "rife_ms": s["rife_ms"],
            })
            time.sleep(0.2)

    for fn in (status_loop, ai_then_stdin):
        threading.Thread(target=fn, daemon=True).start()

    render = Renderer()
    pair, shown = None, None
    while True:
        new = rx.next_frame()
        layout = (want["dual"], *view)
        if new is not None:
            pair = new
        elif pair is None or layout == shown:
            time.sleep(0.002)
            continue
        # 有新畫面，或沒有新畫面但切換了雙畫面／視窗大小（訊號中斷時也要能切換）
        shown = layout
        frame = (render.dual if layout[0] else render.single)(pair, *layout[1:])
        ok, jpg = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if ok:
            send(MSG_FRAME, jpg.tobytes())


if __name__ == "__main__":
    main()
