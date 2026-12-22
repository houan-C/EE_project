#!/usr/bin/env python3
"""FINALE/sim_rx.py — Hardware-free RX Simulator Dashboard (identical RX pipeline to rx.py).

Receives CC1352R1 v8 firmware-framed UDP packets from sim_tx.py and executes the full report stack:
  FirmwareParser -> PacketReassembler (immediate 8-byte header YOLO Alert) -> RS FEC decode
  -> AES-256-GCM decrypt -> H.265 GOP=3 decode -> TensorRT FP16 Hybrid STVSR (480x270 -> 1920x1080, 6x RIFE)
  -> Dark-Mode PyQt6 Dashboard (Fig. 2-15)
"""

from __future__ import annotations

import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from PyQt6.QtWidgets import QApplication

from FINALE.core.rx_pipeline import RxEngine
from FINALE.core.stvsr_engine import HybridStvsrEngine
from FINALE.core.transport import DEFAULT_SIM_PORT
from FINALE.core.ui_rx import RxDashboardWindow
from FINALE.core.ui_theme import fix_qt_plugin_path


def main():
    fix_qt_plugin_path()
    ap = argparse.ArgumentParser(description="FINALE RX Simulator Dashboard (Hybrid STVSR + FEC)")
    ap.add_argument("--port", type=int, default=DEFAULT_SIM_PORT, help=f"UDP listen port (default: {DEFAULT_SIM_PORT})")
    ap.add_argument("--sr-engine", default=None, help="Custom Real-ESRGAN TensorRT .engine path")
    ap.add_argument("--flow-engine", default=None, help="Custom RIFE FlowNet TensorRT .engine path")
    ap.add_argument("--no-ai", action="store_true", help="Disable TensorRT AI (CPU bilinear fallback)")
    ap.add_argument("--lang", choices=["en", "zh"], default="en")
    args = ap.parse_args()

    app = QApplication(sys.argv)
    stvsr = HybridStvsrEngine(
        sr_engine_path=args.sr_engine,
        flow_engine_path=args.flow_engine,
        enable_ai=not args.no_ai,
    )
    rx_engine = RxEngine(stvsr=stvsr)
    win = RxDashboardWindow(
        rx_engine,
        sim_mode=True,
        udp_port=args.port,
        auto_start=True,
        lang=args.lang,
    )
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
