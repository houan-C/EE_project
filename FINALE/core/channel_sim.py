"""Real-time RF Channel Simulator: Gilbert-Elliott (PSR, L) + Exact Field Trace Replayer.

Loads all 19 official coastal field experiments (11/29 Ruifang Coast + 12/06 Fulong Coast)
from results/, and automatically discovers any new logged runs added under results/ later.
"""

from __future__ import annotations

import collections
import glob
import json
import os
import random
import threading
from dataclasses import dataclass

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
RESULTS_DIR = os.path.join(REPO_ROOT, "results")

# Official 19 field experiments matching Report Table 3-10 / analyze_19traces_and_fec_opt.py
OFFICIAL_FIELD_TRACES: list[tuple[str, str, str, str]] = [
    ("11/29 瑞芳海岸", "11/29 Ruifang", "0.86 km",     "test_20261129_083055"),
    ("11/29 瑞芳海岸", "11/29 Ruifang", "1.5 km",      "test_20261129_085313"),
    ("11/29 瑞芳海岸", "11/29 Ruifang", "3.9 km",      "test_20261129_090802"),
    ("12/06 福隆海岸", "12/06 Fulong",  "2.6 km (#1)", "test_20261206_001531"),
    ("12/06 福隆海岸", "12/06 Fulong",  "2.6 km (#2)", "test_20261206_002356"),
    ("12/06 福隆海岸", "12/06 Fulong",  "3.1 km (#1)", "test_20261206_003706"),
    ("12/06 福隆海岸", "12/06 Fulong",  "3.1 km (#2)", "test_20261206_004123"),
    ("12/06 福隆海岸", "12/06 Fulong",  "3.7 km (#1)", "test_20261206_005055"),
    ("12/06 福隆海岸", "12/06 Fulong",  "3.7 km (#2)", "test_20261206_005536"),
    ("12/06 福隆海岸", "12/06 Fulong",  "4.9 km (#1)", "test_20261206_010654"),
    ("12/06 福隆海岸", "12/06 Fulong",  "4.9 km (#2)", "test_20261206_011040"),
    ("12/06 福隆海岸", "12/06 Fulong",  "8.5 km (#1)", "test_20261206_013615"),
    ("12/06 福隆海岸", "12/06 Fulong",  "8.5 km (#2)", "test_20261206_013914"),
    ("12/06 福隆海岸", "12/06 Fulong",  "8.5 km (#3)", "test_20261206_014218"),
    ("12/06 福隆海岸", "12/06 Fulong",  "8.5 km (#4)", "test_20261206_014530"),
    ("12/06 福隆海岸", "12/06 Fulong",  "9.6 km (#1)", "test_20261206_021432"),
    ("12/06 福隆海岸", "12/06 Fulong",  "9.6 km (#2)", "test_20261206_021812"),
    ("12/06 福隆海岸", "12/06 Fulong",  "12.3 km (#1)", "test_20261206_025156"),
    ("12/06 福隆海岸", "12/06 Fulong",  "12.3 km (#2)", "test_20261206_025524"),
]


@dataclass
class FieldPreset:
    folder_name: str
    site_zh: str
    site_en: str
    distance: str
    psr_pct: float
    mean_L: float
    rssi_dbm: float
    trace_path: str | None
    is_official: bool = True

    def display_label(self, lang: str = "zh") -> str:
        site = self.site_zh if lang == "zh" else self.site_en
        return f"{site}  {self.distance}  |  PSR {self.psr_pct:5.1f}%  |  L={self.mean_L:4.2f}  ({self.rssi_dbm:.0f} dBm)"


def _read_folder_stats(folder_path: str) -> tuple[float, float, float, str | None, dict] | None:
    sj_path = os.path.join(folder_path, "summary.json")
    if not os.path.exists(sj_path):
        return None
    try:
        sj = json.load(open(sj_path, encoding="utf-8"))
        segs = [s for s in sj.get("segments", []) if s.get("planned", 0) > 0]
        if not segs:
            return None
        seg = segs[-1]
        psr = float(seg["psr_percent"])
        mean_L = max(1.0, float(seg.get("mean_burst_L", 1.0) or 1.0))
        rssi = float(seg.get("rssi_mean", -70.0) or -70.0)
        traces = sorted(glob.glob(os.path.join(folder_path, "trace_r*_s0_113pps.txt")))
        if not traces:
            traces = sorted(glob.glob(os.path.join(folder_path, "trace_*.txt")))
        trace_path = traces[-1] if traces else None
        mj_path = os.path.join(folder_path, "meta.json")
        meta = json.load(open(mj_path, encoding="utf-8")) if os.path.exists(mj_path) else {}
        return psr, mean_L, rssi, trace_path, meta
    except Exception:
        return None


def load_field_presets(results_dir: str = RESULTS_DIR) -> list[FieldPreset]:
    """Load the 19 official report presets first, then auto-discover any newly logged field runs."""
    presets: list[FieldPreset] = []
    seen = set()

    # 1. Official 19 coastal presets
    for site_zh, site_en, dist, fname in OFFICIAL_FIELD_TRACES:
        seen.add(fname)
        fpath = os.path.join(results_dir, fname)
        info = _read_folder_stats(fpath)
        if info is None:
            continue
        psr, mean_L, rssi, trace_path, _ = info
        presets.append(FieldPreset(fname, site_zh, site_en, dist, psr, mean_L, rssi, trace_path, True))

    # 2. Auto-discover any extra folders in results/ that have meta.json with site or dist_m
    if os.path.isdir(results_dir):
        for entry in sorted(os.listdir(results_dir)):
            if entry in seen:
                continue
            fpath = os.path.join(results_dir, entry)
            if not os.path.isdir(fpath):
                continue
            info = _read_folder_stats(fpath)
            if info is None:
                continue
            psr, mean_L, rssi, trace_path, meta = info
            site = str(meta.get("site") or "").strip()
            dist_m = meta.get("dist_m")
            if not site and dist_m is None:
                continue  # skip unlabeled scratch/aborted runs
            dist_str = f"{float(dist_m) / 1000.0:.2f} km" if dist_m else entry
            label = site or "自訂實測"
            presets.append(FieldPreset(entry, label, label, dist_str, psr, mean_L, rssi, trace_path, False))

    return presets


def estimate_rssi_from_psr(psr_pct: float) -> float:
    """Smooth empirical RSSI mapping when sliders are moved manually (not snapped to a preset)."""
    p = max(0.0, min(100.0, psr_pct))
    # 100% -> -55 dBm, 90% -> -72 dBm, 50% -> -83 dBm, 0% -> -105 dBm
    if p >= 95.0:
        return -55.0 - (100.0 - p) * 2.4
    if p >= 50.0:
        return -67.0 - (95.0 - p) * 0.36
    return -83.2 - (50.0 - p) * 0.44


class ChannelSimulator:
    """Thread-safe packet-level wireless channel simulator (Gilbert-Elliott or Exact Binary Trace)."""

    def __init__(self, psr_pct: float = 100.0, mean_L: float = 4.31, rssi_dbm: float = -55.0):
        self._lock = threading.Lock()
        self._rng = random.Random()
        self.psr_pct = float(psr_pct)
        self.mean_L = max(1.0, float(mean_L))
        self.base_rssi = float(rssi_dbm)
        self.use_exact_trace = False
        self.active_preset: FieldPreset | None = None

        # Gilbert-Elliott state: True = Good (received), False = Bad (dropped)
        self._in_good = True

        # Exact binary trace buffer ('0' = ok, '1' = drop)
        self._trace_bits: bytes = b""
        self._trace_idx: int = 0

        # Rolling live telemetry (last 226 packets ~ 2 seconds at 113 pps)
        self._recent = collections.deque(maxlen=226)
        self._cur_burst = 0
        self._recent_bursts = collections.deque(maxlen=40)
        self.total_tx = 0
        self.total_rx = 0
        self.total_dropped = 0

    def set_manual_params(self, psr_pct: float | None = None, mean_L: float | None = None):
        with self._lock:
            if psr_pct is not None:
                self.psr_pct = max(0.0, min(100.0, float(psr_pct)))
                self.base_rssi = estimate_rssi_from_psr(self.psr_pct)
            if mean_L is not None:
                self.mean_L = max(1.0, float(mean_L))
            # Dragging sliders manually always switches back to Gilbert-Elliott
            self.use_exact_trace = False
            self.active_preset = None

    def set_use_exact_trace(self, enabled: bool):
        with self._lock:
            self.use_exact_trace = bool(enabled) and bool(self._trace_bits)

    def apply_preset(self, preset: FieldPreset, prefer_exact_trace: bool = False):
        trace_bits = b""
        if preset.trace_path and os.path.exists(preset.trace_path):
            try:
                raw = open(preset.trace_path, "rb").read()
                trace_bits = bytes(b for b in raw if b in (48, 49))  # '0' or '1'
            except Exception:
                trace_bits = b""
        with self._lock:
            self.active_preset = preset
            self.psr_pct = max(0.0, min(100.0, float(preset.psr_pct)))
            self.mean_L = max(1.0, float(preset.mean_L))
            self.base_rssi = float(preset.rssi_dbm)
            self._trace_bits = trace_bits
            self._trace_idx = self._rng.randrange(len(trace_bits)) if trace_bits else 0
            self.use_exact_trace = bool(prefer_exact_trace) and bool(trace_bits)
            self._in_good = True

    def reset_stats(self):
        with self._lock:
            self._recent.clear()
            self._recent_bursts.clear()
            self._cur_burst = 0
            self.total_tx = 0
            self.total_rx = 0
            self.total_dropped = 0

    def step(self) -> tuple[bool, int]:
        """Simulate one RF packet slot. Returns (received_ok, simulated_rssi_dbm)."""
        with self._lock:
            if self.use_exact_trace and self._trace_bits:
                bit = self._trace_bits[self._trace_idx]
                self._trace_idx = (self._trace_idx + 1) % len(self._trace_bits)
                ok = (bit == 48)  # '0' = received, '1' = lost
            else:
                p = self.psr_pct / 100.0
                if p >= 0.9999:
                    ok = True
                elif p <= 0.0001:
                    ok = False
                elif self.mean_L <= 1.001:
                    ok = self._rng.random() < p
                else:
                    beta = 1.0 / self.mean_L                     # P(Bad -> Good)
                    alpha = min(1.0, ((1.0 - p) / p) * beta)     # P(Good -> Bad)
                    if self._in_good:
                        if self._rng.random() < alpha:
                            self._in_good = False
                    else:
                        if self._rng.random() < beta:
                            self._in_good = True
                    ok = self._in_good

            self.total_tx += 1
            self._recent.append(1 if ok else 0)
            if ok:
                self.total_rx += 1
                if self._cur_burst > 0:
                    self._recent_bursts.append(self._cur_burst)
                    self._cur_burst = 0
            else:
                self.total_dropped += 1
                self._cur_burst += 1

            rssi = int(round(self.base_rssi + self._rng.uniform(-1.5, 1.5)))
            return ok, rssi

    def snapshot(self) -> dict:
        with self._lock:
            live_psr = (100.0 * sum(self._recent) / len(self._recent)) if self._recent else self.psr_pct
            live_L = (
                sum(self._recent_bursts) / len(self._recent_bursts)
                if self._recent_bursts
                else (self.mean_L if self.psr_pct < 100.0 else 0.0)
            )
            return {
                "target_psr": self.psr_pct,
                "target_L": self.mean_L,
                "base_rssi": self.base_rssi,
                "live_psr": live_psr,
                "live_L": live_L,
                "mode": "TRACE" if (self.use_exact_trace and self._trace_bits) else "GILBERT",
                "has_trace": bool(self._trace_bits),
                "preset": self.active_preset,
                "total_tx": self.total_tx,
                "total_rx": self.total_rx,
                "total_dropped": self.total_dropped,
            }
