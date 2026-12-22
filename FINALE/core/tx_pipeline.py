"""Shared TX pipeline for both tx.py (CC1352R1 serial) and sim_tx.py (UDP channel simulator).

Pipeline (exact match to Report Ch. 2.3):
  Video/Camera (full-res)
    -> Edge YOLOv10n person detection (sets 8-byte header Alert flag + optional TX preview bbox)
    -> 480x270 INTER_AREA resize
    -> H.265 GOP=3 PyAV encoder (libx265 ultrafast + zerolatency + info=0 + repeat-headers)
    -> Per-frame AES-256-GCM AEAD encryption (12B AAD header + 12B Nonce + CT + 16B Tag = 40B/frame)
    -> TX-saturating GF(2^8) Cauchy RS MDS FEC (3 iso-BW integer CRF modes: 34/36/38, or r=0 when FEC OFF)
    -> Latest-ready-GOP-only 113 pps paced sender (with filler packets during idle slots)
"""

from __future__ import annotations

import collections
import glob
import os
import threading
import time
from fractions import Fraction

import av
import cv2
import numpy as np

from FINALE.core.protocol import (
    Crypto,
    DEFAULT_MODE_ID,
    ENC_H,
    ENC_W,
    GOP_SIZE,
    MODE_BY_ID,
    PPS,
    T_I,
    T_P,
    X265_PARAMS,
    block_to_packets,
    build_filler,
)

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_YOLO_WEIGHTS = os.path.join(REPO_ROOT, "yolov10n.pt")


def discover_demo_videos() -> list[tuple[str, str]]:
    """Return [(display_name, abs_path), ...] from UAVdataset50/ and QFD/."""
    items: list[tuple[str, str]] = []
    qfd_vid = os.path.join(REPO_ROOT, "QFD", "test_footage.MP4")
    if os.path.exists(qfd_vid):
        items.append(("QFD/test_footage.MP4", qfd_vid))
    uav_dir = os.path.join(REPO_ROOT, "UAVdataset50")
    if os.path.isdir(uav_dir):
        for vp in sorted(glob.glob(os.path.join(uav_dir, "*.mp4"))):
            items.append((f"UAVdataset50/{os.path.basename(vp)}", vp))
    return items


def _make_hevc_encoder(w: int, h: int, fps: float, crf: int):
    try:
        enc = av.CodecContext.create("libx265", "w")
    except Exception:
        enc = av.CodecContext.create("hevc", "w")
    enc.width = w
    enc.height = h
    enc.pix_fmt = "yuv420p"
    tb = Fraction(100, int(round(fps * 100)))
    enc.time_base = tb
    try:
        enc.framerate = 1 / tb
        enc.max_b_frames = 0
    except Exception:
        pass
    enc.gop_size = GOP_SIZE
    enc.options = {
        "preset": "ultrafast",
        "tune": "zerolatency",
        "crf": str(int(crf)),
        "x265-params": X265_PARAMS,
    }
    return enc


class PacedSender:
    """Fixed 113 pkts/s sender; overwrites pending unsent GOP block to guarantee minimum latency."""

    def __init__(self, transport):
        self.transport = transport
        self._lock = threading.Lock()
        self._pending: list[bytes] | None = None
        self._current: collections.deque[bytes] = collections.deque()
        self._running = False
        self._thread: threading.Thread | None = None
        self._filler_counter = 0
        self.yolo_alert = False

        self.st = dict(
            blocks_sent=0,
            blocks_overwritten=0,
            data_pkts=0,
            filler_pkts=0,
            tx_passed=0,
            tx_dropped=0,
            write_errors=0,
            max_lag_ms=0.0,
        )

    def set_transport(self, transport):
        with self._lock:
            self.transport = transport

    def submit_block(self, pkts: list[bytes], yolo_alert: bool):
        with self._lock:
            if self._pending is not None:
                self.st["blocks_overwritten"] += 1
            self._pending = pkts
            self.yolo_alert = yolo_alert

    def start(self):
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, name="TxPacedSender", daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)
            self._thread = None

    def _run(self):
        period = 1.0 / PPS
        t_next = time.perf_counter()
        while self._running:
            now = time.perf_counter()
            if now < t_next:
                sleep_s = t_next - now - 0.0005
                if sleep_s > 0:
                    time.sleep(sleep_s)
                continue
            lag_ms = (now - t_next) * 1000.0
            if lag_ms > self.st["max_lag_ms"]:
                self.st["max_lag_ms"] = lag_ms
            if lag_ms > 200.0:
                t_next = now

            with self._lock:
                if not self._current and self._pending is not None:
                    self._current.extend(self._pending)
                    self._pending = None
                    self.st["blocks_sent"] += 1
                if self._current:
                    pkt = self._current.popleft()
                    is_data = True
                else:
                    pkt = build_filler(self._filler_counter, yolo_alert=self.yolo_alert)
                    self._filler_counter = (self._filler_counter + 1) & 0xFFFF
                    is_data = False
                tr = self.transport

            if is_data:
                self.st["data_pkts"] += 1
            else:
                self.st["filler_pkts"] += 1

            if tr is not None:
                try:
                    passed = tr.send_packet(pkt)
                    if passed:
                        self.st["tx_passed"] += 1
                    else:
                        self.st["tx_dropped"] += 1
                except Exception:
                    self.st["write_errors"] += 1

            t_next += period


class TxEngine:
    """Full TX video capture + YOLO + H.265 GOP=3 + AES-GCM + Saturating FEC engine."""

    def __init__(
        self,
        transport=None,
        source: str | int | None = None,
        mode_id: int = DEFAULT_MODE_ID,
        fec_enabled: bool = True,
        yolo_enabled: bool = True,
        yolo_weights: str = DEFAULT_YOLO_WEIGHTS,
        draw_yolo_boxes: bool = True,
    ):
        self._lock = threading.Lock()
        self.crypto = Crypto()
        self.sender = PacedSender(transport)

        self._source = source
        self._source_dirty = True
        self._mode_id = mode_id
        self._want_mode_id = mode_id
        self.fec_enabled = bool(fec_enabled)
        self.yolo_enabled = bool(yolo_enabled)
        self.draw_yolo_boxes = bool(draw_yolo_boxes)
        self._yolo_weights = yolo_weights
        self._yolo_model = None
        self.yolo_available = False
        self._yolo_loaded = False

        self._running = False
        self._thread: threading.Thread | None = None

        # Shared telemetry & latest preview BGR frame for Qt GUI
        self._preview_lock = threading.Lock()
        self._preview_frame: np.ndarray | None = None
        self.stats = dict(
            mode_id=mode_id,
            enc_fps=0.0,
            last_k=0,
            last_r=0,
            last_gop_bytes=0,
            last_fec_pct=0.0,
            yolo_alert=False,
            yolo_count=0,
            yolo_ms=0.0,
            oversize_drops=0,
            source_label="-",
            transport_label=transport.label if transport else "STOPPED",
        )

    def _ensure_yolo(self):
        if self._yolo_loaded:
            return
        self._yolo_loaded = True
        if not os.path.exists(self._yolo_weights):
            print(f"[TX YOLO] Weights not found: {self._yolo_weights}", flush=True)
            return
        try:
            from ultralytics import YOLO
            self._yolo_model = YOLO(self._yolo_weights)
            self.yolo_available = True
            print(f"[TX YOLO] Loaded {self._yolo_weights}", flush=True)
        except Exception as exc:
            print(f"[TX YOLO] Disabled ({exc})", flush=True)

    def set_mode(self, mode_id: int):
        if mode_id in MODE_BY_ID:
            with self._lock:
                self._want_mode_id = mode_id

    def set_fec_enabled(self, enabled: bool):
        with self._lock:
            self.fec_enabled = bool(enabled)

    def set_yolo_enabled(self, enabled: bool):
        with self._lock:
            self.yolo_enabled = bool(enabled)

    def set_source(self, source: str | int):
        with self._lock:
            self._source = source
            self._source_dirty = True

    def set_transport(self, transport):
        self.sender.set_transport(transport)
        with self._lock:
            self.stats["transport_label"] = transport.label if transport else "STOPPED"

    def get_preview_frame(self) -> np.ndarray | None:
        with self._preview_lock:
            return None if self._preview_frame is None else self._preview_frame.copy()

    def snapshot(self) -> dict:
        with self._lock:
            out = dict(self.stats)
            out["want_mode_id"] = self._want_mode_id
            out["fec_enabled"] = self.fec_enabled
            out["yolo_enabled"] = self.yolo_enabled
            out["yolo_available"] = self.yolo_available
            out.update(self.sender.st)
            out["channel_busy"] = self.sender._pending is not None
            return out

    def start(self):
        if self._running:
            return
        self._running = True
        self.sender.start()
        self._thread = threading.Thread(target=self._run, name="TxEncoderLoop", daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        self.sender.stop()

    def _open_capture(self, src):
        if isinstance(src, int):
            cap = cv2.VideoCapture(src)
            is_file = False
            label = f"Camera {src}"
        elif isinstance(src, str) and src.startswith("camera:"):
            cam_idx = int(src.split(":", 1)[1])
            cap = cv2.VideoCapture(cam_idx)
            is_file = False
            label = f"Camera {cam_idx}"
        else:
            path = str(src)
            cap = cv2.VideoCapture(path)
            is_file = True
            label = os.path.basename(path)
        src_fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 30.0
        if not src_fps or np.isnan(src_fps) or src_fps < 1.0:
            src_fps = 30.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if is_file and cap.isOpened() else 0
        return cap, is_file, src_fps, total_frames, label

    def _run(self):
        if self.yolo_enabled:
            self._ensure_yolo()

        cap = None
        is_file = True
        src_fps = 30.0
        total_frames = 0
        video_start_t = time.perf_counter()

        mode = MODE_BY_ID[self._mode_id]
        enc = _make_hevc_encoder(ENC_W, ENC_H, mode.tx_fps, mode.crf)
        pts = 0
        seq = 0
        blk_id = 0
        gop_buf: list[tuple[int, int, bytes, bool]] = []  # [(T_I/T_P, seq, pkt_bytes, alert)]

        t_next_cap = time.perf_counter()
        fps_t0 = time.time()
        fps_cnt = 0

        def emit_gop(frames_list):
            nonlocal blk_id
            if not frames_list:
                return
            any_alert = any(a for _, _, _, a in frames_list)
            with self._lock:
                fec_on = self.fec_enabled
                cur_mode = self._mode_id
            recs = [self.crypto.seal(typ, cur_mode, s, data, yolo_alert=al) for typ, s, data, al in frames_list]
            pkts, k, r = block_to_packets(blk_id, recs, cur_mode, fec_enabled=fec_on, yolo_alert=any_alert)
            if not pkts:
                with self._lock:
                    self.stats["oversize_drops"] += 1
                return
            self.sender.submit_block(pkts, yolo_alert=any_alert)
            raw_bytes = sum(len(d) for _, _, d, _ in frames_list)
            fec_pct = (100.0 * r / (k + r)) if (k + r) > 0 else 0.0
            with self._lock:
                self.stats["last_k"] = k
                self.stats["last_r"] = r
                self.stats["last_gop_bytes"] = raw_bytes
                self.stats["last_fec_pct"] = fec_pct
            blk_id = (blk_id + 1) & 0xFFFF

        try:
            while self._running:
                # 1. Handle live source switch
                with self._lock:
                    need_open = self._source_dirty
                    src_val = self._source
                    self._source_dirty = False
                if need_open:
                    if cap is not None:
                        cap.release()
                    if src_val is None:
                        vids = discover_demo_videos()
                        src_val = vids[0][1] if vids else 0
                    cap, is_file, src_fps, total_frames, label = self._open_capture(src_val)
                    video_start_t = time.perf_counter()
                    t_next_cap = video_start_t
                    gop_buf.clear()
                    with self._lock:
                        self.stats["source_label"] = label
                    if not cap.isOpened():
                        time.sleep(0.2)
                        continue

                if cap is None or not cap.isOpened():
                    time.sleep(0.1)
                    continue

                # 2. Pace capture to current mode's target tx_fps (2.45 / 5.00 / 9.80 fps)
                mode = MODE_BY_ID[self._mode_id]
                now = time.perf_counter()
                if now < t_next_cap:
                    time.sleep(min(0.02, t_next_cap - now))
                    continue
                if now - t_next_cap > 0.5:
                    t_next_cap = now
                t_next_cap += 1.0 / mode.tx_fps

                # 3. Grab frame aligned with real-world 1x playback speed for files
                if is_file and total_frames > 0:
                    elapsed = now - video_start_t
                    fidx = int(elapsed * src_fps) % total_frames
                    cap.set(cv2.CAP_PROP_POS_FRAMES, fidx)
                ok, frame = cap.read()
                if not ok:
                    if is_file:
                        video_start_t = time.perf_counter()
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        ok, frame = cap.read()
                    if not ok:
                        time.sleep(0.05)
                        continue

                # 4. Edge YOLOv10n person detection on full-res frame BEFORE downscale
                yolo_alert = False
                yolo_cnt = 0
                yolo_ms = 0.0
                preview_bgr = frame
                with self._lock:
                    run_yolo = self.yolo_enabled
                    draw_boxes = self.draw_yolo_boxes
                if run_yolo:
                    self._ensure_yolo()
                    if self._yolo_model is not None:
                        yt0 = time.perf_counter()
                        try:
                            results = self._yolo_model(frame, classes=[0], conf=0.35, verbose=False)
                            for res in results:
                                if res.boxes is not None and len(res.boxes) > 0:
                                    yolo_cnt += len(res.boxes)
                                    yolo_alert = True
                                    if draw_boxes:
                                        preview_bgr = res.plot()
                        except Exception:
                            pass
                        yolo_ms = (time.perf_counter() - yt0) * 1000.0

                # Update alert flag immediately on sender (even before GOP finishes, fillers carry it!)
                self.sender.yolo_alert = yolo_alert

                # Update TX preview image (resized to 640x360 for light GUI display)
                pv_small = cv2.resize(preview_bgr, (640, 360), interpolation=cv2.INTER_AREA)
                with self._preview_lock:
                    self._preview_frame = pv_small

                # 5. Switch CRF/FPS mode cleanly at GOP boundary
                with self._lock:
                    want = self._want_mode_id
                if want != self._mode_id and not gop_buf:
                    self._mode_id = want
                    mode = MODE_BY_ID[self._mode_id]
                    enc = _make_hevc_encoder(ENC_W, ENC_H, mode.tx_fps, mode.crf)
                    pts = 0
                    with self._lock:
                        self.stats["mode_id"] = self._mode_id

                # 6. Downscale to 480x270 (INTER_AREA) & encode H.265 GOP=3
                small = cv2.resize(frame, (ENC_W, ENC_H), interpolation=cv2.INTER_AREA)
                vf = av.VideoFrame.from_ndarray(cv2.cvtColor(small, cv2.COLOR_BGR2RGB), format="rgb24")
                vf = vf.reformat(format="yuv420p")
                vf.pts = pts
                pts += 1

                for pkt in enc.encode(vf):
                    raw_au = bytes(pkt)
                    is_key = bool(pkt.is_keyframe)
                    if is_key and gop_buf:
                        emit_gop(gop_buf)
                        gop_buf.clear()
                    gop_buf.append((T_I if is_key else T_P, seq, raw_au, yolo_alert))
                    seq += 1
                    if len(gop_buf) >= GOP_SIZE:
                        emit_gop(gop_buf)
                        gop_buf.clear()

                fps_cnt += 1
                now_wall = time.time()
                if now_wall - fps_t0 >= 1.0:
                    efps = fps_cnt / (now_wall - fps_t0)
                    fps_t0, fps_cnt = now_wall, 0
                    with self._lock:
                        self.stats["enc_fps"] = efps
                with self._lock:
                    self.stats["yolo_alert"] = yolo_alert
                    self.stats["yolo_count"] = yolo_cnt
                    self.stats["yolo_ms"] = yolo_ms
        finally:
            if cap is not None:
                cap.release()
