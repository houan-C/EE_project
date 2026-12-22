#!/usr/bin/env python3
"""FINALE/tx.py — Hardware 923 MHz CC1352R1 Transmitter (113 pps, 921600 baud).

Identical encoding, YOLOv10n edge alert, AES-256-GCM encryption, and saturating RS FEC stack
to sim_tx.py, transmitting raw 230-byte packets continuously to the CC1352R1 v8 TX RF board.

Supports both PyQt6 GUI mode (default) and lightweight --headless mode for onboard drone SBCs.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from FINALE.core.protocol import MODE_BY_KEY
from FINALE.core.transport import DEFAULT_BAUD, SerialTxTransport, list_serial_ports
from FINALE.core.tx_pipeline import TxEngine


def _run_headless(args):
    src = args.camera if args.camera is not None else (args.video or 0)
    tr = SerialTxTransport(port=args.port, baud=args.baud)
    tx = TxEngine(
        transport=tr,
        source=src,
        mode_id=MODE_BY_KEY[args.mode].mode_id,
        fec_enabled=not args.no_fec,
        yolo_enabled=not args.no_yolo,
        draw_yolo_boxes=False,
    )
    print(f"[TX Headless] Serial: {tr.label} | Mode: {args.mode} | FEC: {not args.no_fec} | YOLO: {not args.no_yolo}", flush=True)
    tx.start()
    try:
        while True:
            time.sleep(1.0)
            s = tx.snapshot()
            print(
                f"[TX] Enc {s['enc_fps']:4.1f} fps | k={s['last_k']} r={s['last_r']} ({s['last_fec_pct']:.1f}%) "
                f"| Sent {s['blocks_sent']} Over {s['blocks_overwritten']} | Data {s['data_pkts']} Filler {s['filler_pkts']} "
                f"| YOLO {'ALERT!' if s['yolo_alert'] else 'ok'}",
                flush=True,
            )
    except KeyboardInterrupt:
        pass
    finally:
        tx.stop()
        tr.close()


def main():
    ap = argparse.ArgumentParser(description="FINALE Hardware 923 MHz CC1352R1 Transmitter")
    ap.add_argument("--port", default=None, help="Serial COM/tty port (e.g. COM6, 6, /dev/ttyACM0; auto-detect if omitted)")
    ap.add_argument("--baud", type=int, default=DEFAULT_BAUD, help=f"UART baud rate (default: {DEFAULT_BAUD})")
    ap.add_argument("--video", default=None, help="Video file source (loops continuously)")
    ap.add_argument("--camera", type=int, default=None, help="Camera index (default: 0 if no --video)")
    ap.add_argument("--mode", choices=["quality", "balanced", "performance"], default="balanced")
    ap.add_argument("--no-fec", action="store_true", help="Disable RS FEC (r=0)")
    ap.add_argument("--no-yolo", action="store_true", help="Disable edge YOLOv10n detection")
    ap.add_argument("--headless", action="store_true", help="Run without Qt GUI (for onboard drone computer)")
    ap.add_argument("--no-autostart", action="store_true", help="Open GUI without immediately opening COM port")
    ap.add_argument("--list-ports", action="store_true", help="List detected serial ports and exit")
    ap.add_argument("--lang", choices=["en", "zh"], default="zh")
    args = ap.parse_args()

    if args.list_ports:
        for dev, desc in list_serial_ports():
            print(f"  {dev:16s}  {desc}")
        return

    if args.headless:
        _run_headless(args)
        return

    from PyQt6.QtWidgets import QApplication
    from FINALE.core.ui_theme import fix_qt_plugin_path
    from FINALE.core.ui_tx import TxDashboardWindow

    fix_qt_plugin_path()
    app = QApplication(sys.argv)
    src = args.camera if args.camera is not None else (args.video if args.video is not None else 0)
    tx_engine = TxEngine(
        source=src,
        mode_id=MODE_BY_KEY[args.mode].mode_id,
        fec_enabled=not args.no_fec,
        yolo_enabled=not args.no_yolo,
    )
    win = TxDashboardWindow(
        tx_engine,
        sim_mode=False,
        default_port=args.port,
        baud=args.baud,
        default_source=src,
        auto_start=not args.no_autostart,
        lang=args.lang,
    )
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
