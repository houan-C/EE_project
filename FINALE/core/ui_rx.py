"""PyQt6 Receiver Dashboard matching Report Fig. 2-15 (shared by rx.py and sim_rx.py)."""

from __future__ import annotations

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QComboBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from FINALE.core.rx_pipeline import RxEngine
from FINALE.core.transport import (
    DEFAULT_BAUD,
    DEFAULT_SIM_PORT,
    SerialRxTransport,
    UdpSimRxTransport,
    list_serial_ports,
)
from FINALE.core.ui_theme import DARK_QSS, TEXTS


def _bgr_to_qpixmap(bgr: np.ndarray, target_w: int, target_h: int) -> QPixmap:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    h, w, ch = rgb.shape
    qimg = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888).copy()
    pix = QPixmap.fromImage(qimg)
    return pix.scaled(target_w, target_h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.FastTransformation)


def _metric_card(title: str, init_val: str, unit: str, val_obj: str = "MetricValue"):
    card = QFrame()
    card.setObjectName("Card")
    lay = QVBoxLayout(card)
    lay.setContentsMargins(12, 10, 12, 10)
    lay.setSpacing(4)
    lbl_t = QLabel(title)
    lbl_t.setObjectName("MetricTitle")
    row = QHBoxLayout()
    row.setSpacing(5)
    lbl_v = QLabel(init_val)
    lbl_v.setObjectName(val_obj)
    lbl_u = QLabel(unit)
    lbl_u.setObjectName("MetricUnit")
    lbl_u.setAlignment(Qt.AlignmentFlag.AlignBottom)
    row.addWidget(lbl_v)
    row.addWidget(lbl_u)
    row.addStretch()
    lay.addWidget(lbl_t)
    lay.addLayout(row)
    return card, lbl_t, lbl_v, lbl_u


class RxDashboardWindow(QMainWindow):
    """Unified Dark-Mode RX GUI for both hardware serial (rx.py) and UDP simulator (sim_rx.py)."""

    def __init__(
        self,
        rx_engine: RxEngine,
        sim_mode: bool = False,
        default_port: str | None = None,
        baud: int = DEFAULT_BAUD,
        udp_port: int = DEFAULT_SIM_PORT,
        auto_start: bool = True,
        lang: str = "en",
    ):
        super().__init__()
        self.rx = rx_engine
        self.sim_mode = sim_mode
        self.baud = baud
        self.default_port = default_port
        self.udp_port = udp_port
        self.lang = lang

        self.setStyleSheet(DARK_QSS)
        self.resize(1380, 820)

        root = QWidget()
        root.setObjectName("RootWidget")
        self.setCentralWidget(root)
        main_lay = QVBoxLayout(root)
        main_lay.setContentsMargins(16, 12, 16, 14)
        main_lay.setSpacing(10)

        # ---- Top Bar ----
        top = QHBoxLayout()
        self.lbl_brand = QLabel()
        self.lbl_brand.setObjectName("TitleBrand")
        self.lbl_sub = QLabel()
        self.lbl_sub.setObjectName("TitleSub")
        self.btn_lang = QPushButton("🌐 EN / 中")
        self.btn_lang.setObjectName("LangBtn")
        self.btn_lang.clicked.connect(self._toggle_lang)
        self.lbl_pill = QLabel("○ LINK IDLE")
        self.lbl_pill.setObjectName("LinkPillIdle")

        top.addWidget(self.lbl_brand)
        top.addSpacing(8)
        top.addWidget(self.lbl_sub)
        top.addSpacing(14)
        top.addWidget(self.btn_lang)
        top.addStretch()
        top.addWidget(self.lbl_pill)
        main_lay.addLayout(top)

        # ---- Body: Left Video Feed + Right Telemetry & Control Sidebar ----
        body = QHBoxLayout()
        body.setSpacing(14)

        left_col = QVBoxLayout()
        left_col.setSpacing(6)
        self.lbl_feed_hdr = QLabel()
        self.lbl_feed_hdr.setObjectName("SectionHeader")
        self.video_frame = QFrame()
        self.video_frame.setObjectName("VideoFrame")
        vf_lay = QVBoxLayout(self.video_frame)
        vf_lay.setContentsMargins(4, 4, 4, 4)
        self.lbl_video = QLabel("Waiting for video stream...")
        self.lbl_video.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_video.setMinimumSize(860, 500)
        vf_lay.addWidget(self.lbl_video)
        left_col.addWidget(self.lbl_feed_hdr)
        left_col.addWidget(self.video_frame, 1)
        body.addLayout(left_col, 1)

        # Right sidebar
        side = QVBoxLayout()
        side.setSpacing(10)
        side_widget = QWidget()
        side_widget.setFixedWidth(330)
        side_widget.setLayout(side)

        self.lbl_tel_hdr = QLabel()
        self.lbl_tel_hdr.setObjectName("SectionHeader")
        side.addWidget(self.lbl_tel_hdr)

        grid = QGridLayout()
        grid.setSpacing(8)
        c_fps, self.t_fps, self.v_fps, self.u_fps = _metric_card("DECODED FPS", "0.0", "FPS", "MetricValue")
        c_rssi, self.t_rssi, self.v_rssi, self.u_rssi = _metric_card("LINK RSSI", "--", "dBm", "MetricValue")
        c_ok, self.t_ok, self.v_ok, self.u_ok = _metric_card("FRAMES OK", "0", "FRM", "MetricValueCyan")
        c_psr, self.t_psr, self.v_psr, self.u_psr = _metric_card("SUCCESS RATE", "0.0", "%", "MetricValueGreen")
        grid.addWidget(c_fps, 0, 0)
        grid.addWidget(c_rssi, 0, 1)
        grid.addWidget(c_ok, 1, 0)
        grid.addWidget(c_psr, 1, 1)
        side.addLayout(grid)

        # Display Queue + FEC detail card
        q_card = QFrame()
        q_card.setObjectName("Card")
        ql = QVBoxLayout(q_card)
        ql.setContentsMargins(12, 9, 12, 9)
        ql.setSpacing(4)
        self.t_queue = QLabel("DISPLAY QUEUE & FEC")
        self.t_queue.setObjectName("MetricTitle")
        self.v_queue = QLabel("RIFE ✓  SR ✓  Q: 0  |  BALANCED")
        self.v_queue.setStyleSheet("color: #38BDF8; font-size: 12px; font-weight: 700;")
        self.v_fec = QLabel("FEC Rescued: 0  |  Lost: 0  |  AuthFail: 0")
        self.v_fec.setStyleSheet("color: #94A3B8; font-size: 11px;")
        self.v_ai_lat = QLabel("STVSR: --")
        self.v_ai_lat.setStyleSheet("color: #64748B; font-size: 10px;")
        ql.addWidget(self.t_queue)
        ql.addWidget(self.v_queue)
        ql.addWidget(self.v_fec)
        ql.addWidget(self.v_ai_lat)
        side.addWidget(q_card)

        # Control section
        self.lbl_ctrl_hdr = QLabel()
        self.lbl_ctrl_hdr.setObjectName("SectionHeader")
        side.addWidget(self.lbl_ctrl_hdr)

        port_row = QHBoxLayout()
        if self.sim_mode:
            self.edit_udp = QLineEdit(str(self.udp_port))
            self.edit_udp.setPlaceholderText("UDP Port (e.g. 5500)")
            port_row.addWidget(QLabel("UDP :"))
            port_row.addWidget(self.edit_udp, 1)
        else:
            self.combo_port = QComboBox()
            self.combo_port.setEditable(True)
            self._refresh_ports()
            btn_ref = QPushButton("↻")
            btn_ref.setFixedWidth(36)
            btn_ref.clicked.connect(self._refresh_ports)
            port_row.addWidget(self.combo_port, 1)
            port_row.addWidget(btn_ref)
        side.addLayout(port_row)

        self.btn_link = QPushButton()
        self.btn_link.clicked.connect(self._toggle_link)
        side.addWidget(self.btn_link)

        # AI Models toggles
        self.lbl_ai_hdr = QLabel()
        self.lbl_ai_hdr.setObjectName("SectionHeader")
        side.addWidget(self.lbl_ai_hdr)

        self.btn_sr = QPushButton()
        self.btn_sr.clicked.connect(self._toggle_sr)
        self.btn_rife = QPushButton()
        self.btn_rife.clicked.connect(self._toggle_rife)
        side.addWidget(self.btn_sr)
        side.addWidget(self.btn_rife)

        side.addStretch()

        # YOLO Alert Lamp
        self.lbl_yolo = QLabel()
        self.lbl_yolo.setObjectName("YoloIdle")
        self.lbl_yolo.setAlignment(Qt.AlignmentFlag.AlignCenter)
        side.addWidget(self.lbl_yolo)

        body.addWidget(side_widget)
        main_lay.addLayout(body, 1)

        self._apply_language()
        self._sync_button_styles()

        # 60 Hz display timer + 5 Hz telemetry timer
        self._disp_timer = QTimer(self)
        self._disp_timer.timeout.connect(self._tick_display)
        self._disp_timer.start(16)

        self._tel_timer = QTimer(self)
        self._tel_timer.timeout.connect(self._tick_telemetry)
        self._tel_timer.start(200)

        if auto_start:
            QTimer.singleShot(150, self._start_link)

    def _refresh_ports(self):
        if self.sim_mode:
            return
        cur = self.combo_port.currentText()
        self.combo_port.clear()
        ports = list_serial_ports()
        for dev, desc in ports:
            self.combo_port.addItem(f"{dev} ({desc})" if desc else dev, dev)
        if self.default_port:
            self.combo_port.setCurrentText(self.default_port)
        elif cur:
            self.combo_port.setCurrentText(cur)

    def _toggle_lang(self):
        self.lang = "zh" if self.lang == "en" else "en"
        self._apply_language()
        self._sync_button_styles()

    def _apply_language(self):
        T = TEXTS[self.lang]
        self.setWindowTitle(f"{T['rx_brand']} — {T['rx_title_sim' if self.sim_mode else 'rx_title_hw']}")
        self.lbl_brand.setText(T["rx_brand"])
        self.lbl_sub.setText(T["rx_title_sim"] if self.sim_mode else T["rx_title_hw"])
        self.lbl_feed_hdr.setText(T["primary_feed"])
        self.lbl_tel_hdr.setText(T["telemetry"])
        self.t_fps.setText(T["decoded_fps"])
        self.t_rssi.setText(T["link_rssi"])
        self.t_ok.setText(T["frames_ok"])
        self.t_psr.setText(T["success_rate"])
        self.t_queue.setText(T["display_queue"])
        self.lbl_ctrl_hdr.setText(T["control"])
        self.lbl_ai_hdr.setText(T["ai_models"])

    def _sync_button_styles(self):
        T = TEXTS[self.lang]
        if self.rx.is_running:
            self.btn_link.setText(T["stop_link"])
            self.btn_link.setObjectName("BtnStop")
            self.lbl_pill.setText(f"● LINK ACTIVE: {self.rx.snapshot()['transport_label']}")
            self.lbl_pill.setObjectName("LinkPillActive")
        else:
            self.btn_link.setText(T["start_link"])
            self.btn_link.setObjectName("BtnStart")
            self.lbl_pill.setText("○ LINK IDLE")
            self.lbl_pill.setObjectName("LinkPillIdle")

        if not self.rx.stvsr.sr_available:
            self.btn_sr.setText(T["sr_na"])
            self.btn_sr.setObjectName("BtnToggleOff")
            self.btn_sr.setEnabled(False)
        elif self.rx.sr_enabled:
            self.btn_sr.setText(T["sr_on"])
            self.btn_sr.setObjectName("BtnSrOn")
            self.btn_sr.setEnabled(True)
        else:
            self.btn_sr.setText(T["sr_off"])
            self.btn_sr.setObjectName("BtnToggleOff")
            self.btn_sr.setEnabled(True)

        if not self.rx.stvsr.rife_available:
            self.btn_rife.setText(T["rife_na"])
            self.btn_rife.setObjectName("BtnToggleOff")
            self.btn_rife.setEnabled(False)
        elif self.rx.rife_enabled:
            self.btn_rife.setText(T["rife_on"])
            self.btn_rife.setObjectName("BtnRifeOn")
            self.btn_rife.setEnabled(True)
        else:
            self.btn_rife.setText(T["rife_off"])
            self.btn_rife.setObjectName("BtnToggleOff")
            self.btn_rife.setEnabled(True)

        for w in (self.btn_link, self.lbl_pill, self.btn_sr, self.btn_rife):
            w.style().unpolish(w)
            w.style().polish(w)

    def _start_link(self):
        try:
            if self.sim_mode:
                port_num = int(self.edit_udp.text().strip() or self.udp_port)
                tr = UdpSimRxTransport(port=port_num)
            else:
                idx = self.combo_port.currentIndex()
                raw_txt = self.combo_port.currentText().strip()
                port_arg = self.combo_port.itemData(idx) if (idx >= 0 and self.combo_port.itemText(idx) == raw_txt) else raw_txt
                tr = SerialRxTransport(port=port_arg or None, baud=self.baud)
            self.rx.start(tr)
        except Exception as exc:
            QMessageBox.warning(self, "Link Error", str(exc))
        self._sync_button_styles()

    def _toggle_link(self):
        if self.rx.is_running:
            self.rx.stop()
            self._sync_button_styles()
        else:
            self._start_link()

    def _toggle_sr(self):
        self.rx.set_sr_enabled(not self.rx.sr_enabled)
        self._sync_button_styles()

    def _toggle_rife(self):
        self.rx.set_rife_enabled(not self.rx.rife_enabled)
        self._sync_button_styles()

    def _tick_display(self):
        if not self.rx.is_running:
            return
        frame, _is_interp = self.rx.poll_display_frame()
        if frame is not None and frame.size > 0:
            tw = max(320, self.lbl_video.width() - 4)
            th = max(180, self.lbl_video.height() - 4)
            self.lbl_video.setPixmap(_bgr_to_qpixmap(frame, tw, th))

    def _tick_telemetry(self):
        T = TEXTS[self.lang]
        s = self.rx.snapshot()
        self.v_fps.setText(f"{s['display_fps']:.1f}")
        self.u_fps.setText(f"FPS (TX {s['decoded_fps']:.1f})")
        self.v_rssi.setText("--" if s["rssi_dbm"] is None else f"{s['rssi_dbm']}")
        self.v_ok.setText(f"{s['frames_ok']}")
        self.v_psr.setText(f"{s['psr_pct']:.1f}")

        rife_mark = "✓" if s["rife_on"] else "✗"
        sr_mark = "✓" if s["sr_on"] else "✗"
        m = s["mode"]
        m_name = m.name_zh if self.lang == "zh" else m.name_en
        self.v_queue.setText(f"RIFE {rife_mark}   SR {sr_mark}   Q: {s['disp_q']}   |   {m_name} (CRF {m.crf})")
        self.v_fec.setText(
            f"OK {s['blocks_ok']} (FEC {s['blocks_fec']})  |  Lost {s['blocks_lost']}  |  AuthFail {s['auth_fail']}"
        )
        ai_tag = "Hybrid FP16" if (s["sr_available"] and s["rife_available"]) else s["stvsr_status"]
        self.v_ai_lat.setText(f"{ai_tag}  |  SR {s['sr_ms']:.1f}ms  RIFE {s['rife_ms']:.1f}ms")

        if s["yolo_alert"]:
            self.lbl_yolo.setText(T["yolo_hit"])
            if self.lbl_yolo.objectName() != "YoloAlert":
                self.lbl_yolo.setObjectName("YoloAlert")
                self.lbl_yolo.style().unpolish(self.lbl_yolo)
                self.lbl_yolo.style().polish(self.lbl_yolo)
        else:
            self.lbl_yolo.setText(T["yolo_wait"])
            if self.lbl_yolo.objectName() != "YoloIdle":
                self.lbl_yolo.setObjectName("YoloIdle")
                self.lbl_yolo.style().unpolish(self.lbl_yolo)
                self.lbl_yolo.style().polish(self.lbl_yolo)

    def closeEvent(self, event):
        self._disp_timer.stop()
        self._tel_timer.stop()
        self.rx.stop()
        super().closeEvent(event)
