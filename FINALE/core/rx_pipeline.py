"""Shared RX pipeline for both rx.py (CC1352R1 serial) and sim_rx.py (UDP channel simulator).

Pipeline (exact match to Report Ch. 2.4 & Ch. 3):
  Transport bytes (CC1352R1 v8 framing)
    -> FirmwareParser (extracts payload + RSSI)
    -> PacketReassembler (CRC16-checked 230B FEC packets; immediate 8-byte header YOLO Alert!)
    -> BlockAssembler (GF(2^8) RS erasure recovery + AES-256-GCM AEAD decrypt & verify)
    -> PyAV HEVC SLICE decoder (480x270 keyframes)
    -> Hybrid STVSR worker (480x270 -> 1920x1080, 6x fixed RIFE w/ scene-jump guard)
    -> Adaptive display pacer & low-latency drain queue for PyQt6 RX Dashboard
"""

from __future__ import annotations

import collections
import threading
import time

import av
import numpy as np

from FINALE.core.protocol import (
    BlockAssembler,
    Crypto,
    DEFAULT_MODE_ID,
    FirmwareParser,
    MODE_BY_ID,
    OUT_H,
    OUT_W,
    PPS,
    PacketReassembler,
)
from FINALE.core.stvsr_engine import HybridStvsrEngine

KEYFRAME_Q_MAX = 18
DISP_Q_MAX = 60
DISP_DRAIN_CEIL = 24     # Low-latency drain if display falls behind
YOLO_HOLD_SEC = 1.5      # Keep YOLO alert lamp lit for 1.5s after last alert packet


def _make_hevc_decoder():
    dec = av.CodecContext.create("hevc", "r")
    try:
        dec.thread_type = "SLICE"
    except Exception:
        pass
    return dec


class RxEngine:
    """Identical RX processing stack for hardware serial (rx.py) and UDP simulator (sim_rx.py)."""

    def __init__(self, stvsr: HybridStvsrEngine | None = None, enable_ai: bool = True):
        self.stvsr = stvsr if stvsr is not None else HybridStvsrEngine(enable_ai=enable_ai)
        self.sr_enabled = self.stvsr.sr_available
        self.rife_enabled = self.stvsr.rife_available

        self._lock = threading.Lock()
        self._transport = None
        self._running = False
        self._rx_thread: threading.Thread | None = None
        self._ai_thread: threading.Thread | None = None

        self._fw = FirmwareParser()
        self._re = PacketReassembler()
        self._blocks = BlockAssembler(Crypto())
        self._dec = _make_hevc_decoder()

        self._kf_q: collections.deque[tuple[np.ndarray, int]] = collections.deque()
        self._kf_cv = threading.Condition()

        self._disp_lock = threading.Lock()
        self._disp_q: collections.deque[tuple[np.ndarray, bool, int]] = collections.deque()

        # Display pacing state
        self._last_disp_t = 0.0
        self._current_frame: np.ndarray = np.zeros((OUT_H, OUT_W, 3), dtype=np.uint8)
        self._current_is_interp = False

        # Telemetry
        self._pkt_times: collections.deque[float] = collections.deque()
        self._dec_times: collections.deque[float] = collections.deque()
        self._disp_times: collections.deque[float] = collections.deque()
        self._interp_times: collections.deque[float] = collections.deque()
        self._last_rssi: int | None = None
        self._active_mode_id: int = DEFAULT_MODE_ID
        self._last_alert_t: float = 0.0
        self._frames_ok: int = 0
        self._decode_errors: int = 0
        self._kf_drops: int = 0
        self._transport_label: str = "DISCONNECTED"

    @property
    def is_running(self) -> bool:
        return self._running

    def set_sr_enabled(self, enabled: bool):
        self.sr_enabled = bool(enabled) and self.stvsr.sr_available

    def set_rife_enabled(self, enabled: bool):
        self.rife_enabled = bool(enabled) and self.stvsr.rife_available

    def start(self, transport):
        if self._running:
            self.stop()
        with self._lock:
            self._transport = transport
            self._transport_label = transport.label
            self._fw = FirmwareParser()
            self._re = PacketReassembler()
            self._blocks.reset()
            self._dec = _make_hevc_decoder()
            self._pkt_times.clear()
            self._dec_times.clear()
            self._disp_times.clear()
            self._interp_times.clear()
            self._last_rssi = None
            self._last_alert_t = 0.0
            self._frames_ok = 0
            self._decode_errors = 0
            self._kf_drops = 0
        with self._kf_cv:
            self._kf_q.clear()
        with self._disp_lock:
            self._disp_q.clear()

        self._running = True
        self._rx_thread = threading.Thread(target=self._rx_loop, name="RxLinkThread", daemon=True)
        self._ai_thread = threading.Thread(target=self._ai_loop, name="RxHybridStvsrThread", daemon=True)
        self._rx_thread.start()
        self._ai_thread.start()

    def stop(self):
        self._running = False
        with self._kf_cv:
            self._kf_cv.notify_all()
        if self._rx_thread is not None:
            self._rx_thread.join(timeout=1.5)
            self._rx_thread = None
        if self._ai_thread is not None:
            self._ai_thread.join(timeout=2.0)
            self._ai_thread = None
        if self._transport is not None:
            try:
                self._transport.close()
            except Exception:
                pass
            self._transport = None
        with self._lock:
            self._transport_label = "DISCONNECTED"

    def _rx_loop(self):
        while self._running:
            tr = self._transport
            if tr is None:
                time.sleep(0.05)
                continue
            try:
                data = tr.read(4096)
            except Exception:
                time.sleep(0.05)
                continue
            if not data:
                continue

            now = time.time()
            for payload, rssi in self._fw.feed(data):
                with self._lock:
                    self._last_rssi = rssi
                for blk, idx, k, r, alert_flag, pay in self._re.feed(payload):
                    with self._lock:
                        self._pkt_times.append(now)
                        if alert_flag:
                            self._last_alert_t = now
                    recs = self._blocks.feed(blk, idx, k, r, alert_flag, pay)
                    if recs:
                        self._decode_block(recs, now)

            with self._lock:
                while self._pkt_times and now - self._pkt_times[0] > 1.5:
                    self._pkt_times.popleft()

    def _decode_block(self, recs, now: float):
        for _typ, mode_id, _seq, rec_alert, raw_au in recs:
            with self._lock:
                if mode_id in MODE_BY_ID:
                    self._active_mode_id = mode_id
                if rec_alert:
                    self._last_alert_t = now
            try:
                for f in self._dec.decode(av.Packet(raw_au)):
                    img = f.to_ndarray(format="bgr24")
                    with self._lock:
                        self._frames_ok += 1
                        self._dec_times.append(time.time())
                    with self._kf_cv:
                        if len(self._kf_q) >= KEYFRAME_Q_MAX:
                            self._kf_q.popleft()
                            self._kf_drops += 1
                        self._kf_q.append((img, self._active_mode_id))
                        self._kf_cv.notify()
            except Exception:
                with self._lock:
                    self._decode_errors += 1
                self._dec = _make_hevc_decoder()

    def _ai_loop(self):
        prev_state = None
        while self._running:
            with self._kf_cv:
                if not self._kf_q:
                    self._kf_cv.wait(timeout=0.1)
                    continue
                kf_bgr, mode_id = self._kf_q.popleft()

            sr_on = self.sr_enabled
            rife_on = self.rife_enabled
            try:
                out_list, prev_state = self.stvsr.process_keyframe(
                    prev_state, kf_bgr, sr_on=sr_on, rife_on=rife_on
                )
            except Exception as exc:
                print(f"[RX STVSR] Frame error: {exc}", flush=True)
                prev_state = None
                continue

            with self._disp_lock:
                for bgr_1080, is_mid in out_list:
                    if len(self._disp_q) >= DISP_Q_MAX:
                        self._disp_q.popleft()
                    self._disp_q.append((bgr_1080, is_mid, mode_id))

    def poll_display_frame(self) -> tuple[np.ndarray, bool]:
        """Called by UI timer (e.g. 60 Hz) to smoothly pace output frames across keyframe intervals."""
        now_p = time.perf_counter()
        mode = MODE_BY_ID.get(self._active_mode_id, MODE_BY_ID[DEFAULT_MODE_ID])
        target_hz = mode.rife_fps if self.rife_enabled else mode.tx_fps
        # Slightly faster drain if queue grows above 8 frames so latency stays tight
        with self._disp_lock:
            qlen = len(self._disp_q)
            if qlen > DISP_DRAIN_CEIL:
                while len(self._disp_q) > 12:
                    self._disp_q.popleft()
                qlen = len(self._disp_q)

        speedup = 1.25 if qlen > 10 else (1.10 if qlen > 6 else 1.0)
        min_dt = 1.0 / max(1.0, min(60.0, target_hz * speedup))

        popped = None
        if qlen > 0 and (now_p - self._last_disp_t) >= min_dt:
            with self._disp_lock:
                if self._disp_q:
                    popped = self._disp_q.popleft()
            if popped is not None:
                self._current_frame, self._current_is_interp, _ = popped
                self._last_disp_t = now_p
                tnow = time.time()
                with self._lock:
                    self._disp_times.append(tnow)
                    if self._current_is_interp:
                        self._interp_times.append(tnow)

        return self._current_frame, self._current_is_interp

    def snapshot(self) -> dict:
        now = time.time()
        with self._lock:
            for dq, win in ((self._pkt_times, 1.5), (self._dec_times, 1.5), (self._disp_times, 1.0), (self._interp_times, 1.0)):
                while dq and now - dq[0] > win:
                    dq.popleft()
            psr_pct = min(100.0, (len(self._pkt_times) / 1.5) / PPS * 100.0)
            dec_fps = len(self._dec_times) / 1.5
            disp_fps = float(len(self._disp_times))
            rife_fps = float(len(self._interp_times))
            yolo_active = (now - self._last_alert_t) < YOLO_HOLD_SEC
            mode = MODE_BY_ID.get(self._active_mode_id, MODE_BY_ID[DEFAULT_MODE_ID])
            bst = dict(self._blocks.st)
            res = {
                "running": self._running,
                "transport_label": self._transport_label,
                "decoded_fps": dec_fps,
                "display_fps": disp_fps,
                "rife_fps": rife_fps,
                "rssi_dbm": self._last_rssi,
                "frames_ok": self._frames_ok,
                "psr_pct": psr_pct,
                "mode": mode,
                "yolo_alert": yolo_active,
                "sr_on": self.sr_enabled,
                "rife_on": self.rife_enabled,
                "sr_available": self.stvsr.sr_available,
                "rife_available": self.stvsr.rife_available,
                "stvsr_status": self.stvsr.status_msg,
                "sr_ms": self.stvsr.last_sr_ms,
                "rife_ms": self.stvsr.last_rife_ms,
                "decode_errors": self._decode_errors,
                "resyncs": self._fw.resyncs,
                "bad_crc": self._re.bad_crc,
                **bst,
            }
        with self._disp_lock:
            res["disp_q"] = len(self._disp_q)
        with self._kf_cv:
            res["kf_q"] = len(self._kf_q)
        return res
