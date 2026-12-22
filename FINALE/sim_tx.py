#!/usr/bin/env python3
"""FINALE/sim_tx.py — Hardware-free TX Simulator + Separate RF Channel Simulator Window.

Spawns two PyQt6 windows:
  1. TX Dashboard (video/camera picker, live Quality/Balanced/Performance CRF 34/36/38 switch,
     YOLOv10n edge alert toggle, Saturated RS FEC vs OFF toggle, live TX telemetry)
  2. Separate RF Channel Simulator Window (PSR slider, avg continuous loss L slider,
     Gilbert-Elliott vs Exact Trace Replay toggle, clickable 19+ logged field experiments)

Sends 230-byte FEC packets @ 113 pps through the simulated channel over UDP to sim_rx.py
using exact CC1352R1 v8 RX firmware framing.
"""

from __future__ import annotations

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from PyQt6.QtWidgets import QApplication

from FINALE.core.channel_sim import ChannelSimulator
from FINALE.core.protocol import MODE_BY_KEY
from FINALE.core.transport import DEFAULT_SIM_HOST, DEFAULT_SIM_PORT
from FINALE.core.tx_pipeline import TxEngine
from FINALE.core.ui_theme import fix_qt_plugin_path
from FINALE.core.ui_tx import ChannelSimulatorWindow, TxDashboardWindow


def main():
    fix_qt_plugin_path()
    ap = argparse.ArgumentParser(description="FINALE TX Simulator + Channel Control Window")
    ap.add_argument("--video", default=None, help="Initial video path (default: UAVdataset50 clip)")
    ap.add_argument("--camera", type=int, default=None, help="Use webcam index instead of video file")
    ap.add_argument("--host", default=DEFAULT_SIM_HOST, help=f"sim_rx.py UDP host (default: {DEFAULT_SIM_HOST})")
    ap.add_argument("--port", type=int, default=DEFAULT_SIM_PORT, help=f"sim_rx.py UDP port (default: {DEFAULT_SIM_PORT})")
    ap.add_argument("--mode", choices=["quality", "balanced", "performance"], default="balanced")
    ap.add_argument("--psr", type=float, default=100.0, help="Initial simulated PSR %% (default: 100)")
    ap.add_argument("--burst-l", type=float, default=4.31, help="Initial avg continuous packet loss L (default: 4.31)")
    ap.add_argument("--no-fec", action="store_true", help="Start with RS FEC disabled (r=0)")
    ap.add_argument("--no-yolo", action="store_true", help="Start with YOLOv10n disabled")
    ap.add_argument("--lang", choices=["en", "zh"], default="zh")
    args = ap.parse_args()

    app = QApplication(sys.argv)
    ch_sim = ChannelSimulator(psr_pct=args.psr, mean_L=args.burst_l)
    src = args.camera if args.camera is not None else args.video
    tx_engine = TxEngine(
        source=src,
        mode_id=MODE_BY_KEY[args.mode].mode_id,
        fec_enabled=not args.no_fec,
        yolo_enabled=not args.no_yolo,
    )

    ch_win = ChannelSimulatorWindow(ch_sim, lang=args.lang)
    tx_win = TxDashboardWindow(
        tx_engine,
        sim_mode=True,
        channel_sim=ch_sim,
        channel_win=ch_win,
        sim_host=args.host,
        sim_port=args.port,
        default_source=src,
        auto_start=True,
        lang=args.lang,
    )
    tx_win.move(40, 60)
    ch_win.move(1180, 60)
    tx_win.show()
    ch_win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
