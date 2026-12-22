#!/usr/bin/env python3
"""FINALE/rx.py — Hardware 923 MHz CC1352R1 Receiver + Hybrid TensorRT STVSR Dashboard.

Reads CC1352R1 v8 RX firmware stream ([len][payload][RSSI][status]) over UART @ 921600 baud
and runs the identical decoding, RS FEC, AES-256-GCM, Hybrid STVSR (480x270 -> 1920x1080, 6x RIFE),
and Dark-Mode PyQt6 Dashboard as sim_rx.py.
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
from FINALE.core.transport import DEFAULT_BAUD, list_serial_ports
from FINALE.core.ui_rx import RxDashboardWindow
from FINALE.core.ui_theme import fix_qt_plugin_path


def main():
    fix_qt_plugin_path()
    ap = argparse.ArgumentParser(description="FINALE Hardware 923 MHz CC1352R1 Receiver Dashboard")
    ap.add_argument("--port", default=None, help="Serial COM/tty port (e.g. COM5, 5, /dev/ttyACM1; auto-detect if omitted)")
    ap.add_argument("--baud", type=int, default=DEFAULT_BAUD, help=f"UART baud rate (default: {DEFAULT_BAUD})")
    ap.add_argument("--sr-engine", default=None, help="Custom Real-ESRGAN TensorRT .engine path")
    ap.add_argument("--flow-engine", default=None, help="Custom RIFE FlowNet TensorRT .engine path")
    ap.add_argument("--no-ai", action="store_true", help="Disable TensorRT AI (CPU bilinear fallback)")
    ap.add_argument("--no-autostart", action="store_true", help="Open GUI without immediately opening COM port")
    ap.add_argument("--list-ports", action="store_true", help="List detected serial ports and exit")
    ap.add_argument("--lang", choices=["en", "zh"], default="en")
    args = ap.parse_args()

    if args.list_ports:
        for dev, desc in list_serial_ports():
            print(f"  {dev:16s}  {desc}")
        return

    app = QApplication(sys.argv)
    stvsr = HybridStvsrEngine(
        sr_engine_path=args.sr_engine,
        flow_engine_path=args.flow_engine,
        enable_ai=not args.no_ai,
    )
    rx_engine = RxEngine(stvsr=stvsr)
    win = RxDashboardWindow(
        rx_engine,
        sim_mode=False,
        default_port=args.port,
        baud=args.baud,
        auto_start=not args.no_autostart,
        lang=args.lang,
    )
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
