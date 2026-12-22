"""PyQt6 TX Dashboard (shared by tx.py & sim_tx.py) + Separate Channel Simulator Window (sim_tx.py)."""

from __future__ import annotations

import os

import cv2
import numpy as np
from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QImage, QPixmap
from PyQt6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QSlider,
    QVBoxLayout,
    QWidget,
)

from FINALE.core.channel_sim import ChannelSimulator, FieldPreset, load_field_presets
from FINALE.core.protocol import MODES
from FINALE.core.transport import (
    DEFAULT_BAUD,
    DEFAULT_SIM_HOST,
    DEFAULT_SIM_PORT,
    SerialTxTransport,
    UdpSimTxTransport,
    list_serial_ports,
)
from FINALE.core.tx_pipeline import TxEngine, discover_demo_videos
from FINALE.core.ui_theme import DARK_QSS, TEXTS


def _bgr_to_pixmap(bgr: np.ndarray, w: int, h: int) -> QPixmap:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    ih, iw, ch = rgb.shape
    qimg = QImage(rgb.data, iw, ih, ch * iw, QImage.Format.Format_RGB888).copy()
    return QPixmap.fromImage(qimg).scaled(w, h, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.FastTransformation)


class ChannelSimulatorWindow(QMainWindow):
    """Separate window spawned by sim_tx.py for live PSR / L sliders & 19+ logged field presets."""

    def __init__(self, channel_sim: ChannelSimulator, lang: str = "zh"):
        super().__init__()
        self.sim = channel_sim
        self.lang = lang
        self._suppress_slider_cb = False
        self.presets: list[FieldPreset] = []

        self.setStyleSheet(DARK_QSS)
        self.resize(560, 740)

        root = QWidget()
        root.setObjectName("RootWidget")
        self.setCentralWidget(root)
        lay = QVBoxLayout(root)
        lay.setContentsMargins(16, 14, 16, 14)
        lay.setSpacing(10)

        # Header
        top = QHBoxLayout()
        self.lbl_title = QLabel()
        self.lbl_title.setObjectName("TitleBrand")
        self.lbl_title.setStyleSheet("font-size: 15px;")
        self.btn_lang = QPushButton("🌐 EN / 中")
        self.btn_lang.setObjectName("LangBtn")
        self.btn_lang.clicked.connect(self._toggle_lang)
        top.addWidget(self.lbl_title, 1)
        top.addWidget(self.btn_lang)
        lay.addLayout(top)

        # Live channel telemetry banner
        stat_card = QFrame()
        stat_card.setObjectName("Card")
        sl = QVBoxLayout(stat_card)
        sl.setContentsMargins(12, 10, 12, 10)
        sl.setSpacing(4)
        self.lbl_active_preset = QLabel("Active: Ideal Lab Link (100% PSR)")
        self.lbl_active_preset.setStyleSheet("color: #4ADE80; font-size: 13px; font-weight: 700;")
        self.lbl_live_stats = QLabel("Live 2s PSR: 100.0%  |  Live Burst L: 0.00  |  Sim RSSI: -55 dBm")
        self.lbl_live_stats.setStyleSheet("color: #38BDF8; font-size: 12px; font-weight: 600;")
        self.lbl_pkt_counts = QLabel("TX Pkts: 0  |  Passed: 0  |  Dropped: 0")
        self.lbl_pkt_counts.setStyleSheet("color: #94A3B8; font-size: 11px;")
        sl.addWidget(self.lbl_active_preset)
        sl.addWidget(self.lbl_live_stats)
        sl.addWidget(self.lbl_pkt_counts)
        lay.addWidget(stat_card)

        # PSR & Burst L Sliders Card
        ctrl_card = QFrame()
        ctrl_card.setObjectName("Card")
        cl = QVBoxLayout(ctrl_card)
        cl.setContentsMargins(14, 12, 14, 12)
        cl.setSpacing(8)

        # PSR row (slider 0..1000 -> 0.0%..100.0%)
        psr_hdr = QHBoxLayout()
        self.lbl_psr = QLabel()
        self.spin_psr = QDoubleSpinBox()
        self.spin_psr.setRange(0.0, 100.0)
        self.spin_psr.setSingleStep(0.5)
        self.spin_psr.setDecimals(2)
        self.spin_psr.setSuffix(" %")
        self.spin_psr.setValue(self.sim.psr_pct)
        psr_hdr.addWidget(self.lbl_psr)
        psr_hdr.addStretch()
        psr_hdr.addWidget(self.spin_psr)
        cl.addLayout(psr_hdr)

        self.slider_psr = QSlider(Qt.Orientation.Horizontal)
        self.slider_psr.setRange(0, 1000)
        self.slider_psr.setValue(int(round(self.sim.psr_pct * 10)))
        cl.addWidget(self.slider_psr)

        # Burst L row (slider 100..2500 -> 1.00..25.00; spinbox allows up to 2000 for extreme presets)
        l_hdr = QHBoxLayout()
        self.lbl_L = QLabel()
        self.spin_L = QDoubleSpinBox()
        self.spin_L.setRange(1.0, 2000.0)
        self.spin_L.setSingleStep(0.1)
        self.spin_L.setDecimals(2)
        self.spin_L.setSuffix(" pkts")
        self.spin_L.setValue(self.sim.mean_L)
        l_hdr.addWidget(self.lbl_L)
        l_hdr.addStretch()
        l_hdr.addWidget(self.spin_L)
        cl.addLayout(l_hdr)

        self.slider_L = QSlider(Qt.Orientation.Horizontal)
        self.slider_L.setRange(100, 2500)
        self.slider_L.setValue(int(round(min(25.0, self.sim.mean_L) * 100)))
        cl.addWidget(self.slider_L)

        # Channel Dropper Mode radio buttons
        self.rb_gilbert = QRadioButton()
        self.rb_trace = QRadioButton()
        self.rb_gilbert.setChecked(True)
        self.rb_trace.setEnabled(False)
        self._mode_group = QButtonGroup(self)
        self._mode_group.addButton(self.rb_gilbert)
        self._mode_group.addButton(self.rb_trace)
        cl.addWidget(self.rb_gilbert)
        cl.addWidget(self.rb_trace)

        lay.addWidget(ctrl_card)

        # Presets Header + Reload / Reset buttons
        ph_row = QHBoxLayout()
        self.lbl_presets_hdr = QLabel()
        self.lbl_presets_hdr.setObjectName("SectionHeader")
        self.btn_reload = QPushButton()
        self.btn_reload.setFixedHeight(28)
        self.btn_reload.clicked.connect(self._reload_presets)
        self.btn_reset = QPushButton()
        self.btn_reset.setFixedHeight(28)
        self.btn_reset.clicked.connect(self.sim.reset_stats)
        ph_row.addWidget(self.lbl_presets_hdr, 1)
        ph_row.addWidget(self.btn_reload)
        ph_row.addWidget(self.btn_reset)
        lay.addLayout(ph_row)

        # Clickable Field Experiment Preset List
        self.list_presets = QListWidget()
        self.list_presets.itemClicked.connect(self._on_preset_clicked)
        lay.addWidget(self.list_presets, 1)

        # Wire slider & spinbox signals
        self.slider_psr.valueChanged.connect(self._on_psr_slider)
        self.spin_psr.valueChanged.connect(self._on_psr_spin)
        self.slider_L.valueChanged.connect(self._on_L_slider)
        self.spin_L.valueChanged.connect(self._on_L_spin)
        self.rb_gilbert.toggled.connect(self._on_mode_radio)
        self.rb_trace.toggled.connect(self._on_mode_radio)

        self._apply_language()
        self._reload_presets()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick_stats)
        self._timer.start(250)

    def set_language(self, lang: str):
        self.lang = lang
        self._apply_language()
        self._populate_list()

    def _toggle_lang(self):
        self.set_language("zh" if self.lang == "en" else "en")

    def _apply_language(self):
        T = TEXTS[self.lang]
        self.setWindowTitle(T["ch_title"])
        self.lbl_title.setText(T["ch_title"])
        self.lbl_psr.setText(T["psr_lbl"])
        self.lbl_L.setText(T["l_lbl"])
        self.lbl_presets_hdr.setText(T["presets_hdr"])
        self.rb_gilbert.setText(T["mode_gilbert"])
        self.rb_trace.setText(T["mode_trace"])
        self.btn_reload.setText(T["reload_logs"])
        self.btn_reset.setText(T["reset_stats"])

    def _reload_presets(self):
        self.presets = load_field_presets()
        self._populate_list()

    def _populate_list(self):
        T = TEXTS[self.lang]
        self.list_presets.clear()
        ideal = QListWidgetItem(f"★  {T['ideal_preset']}")
        ideal.setData(Qt.ItemDataRole.UserRole, None)
        self.list_presets.addItem(ideal)

        for idx, p in enumerate(self.presets):
            tag = "📍" if p.is_official else "🆕"
            item = QListWidgetItem(f"{tag}  {p.display_label(self.lang)}")
            item.setData(Qt.ItemDataRole.UserRole, idx)
            self.list_presets.addItem(item)

    def _on_preset_clicked(self, item: QListWidgetItem):
        idx = item.data(Qt.ItemDataRole.UserRole)
        self._suppress_slider_cb = True
        try:
            if idx is None:
                self.sim.set_manual_params(psr_pct=100.0, mean_L=1.0)
                self.slider_psr.setValue(1000)
                self.spin_psr.setValue(100.0)
                self.slider_L.setValue(100)
                self.spin_L.setValue(1.0)
                self.rb_gilbert.setChecked(True)
                self.rb_trace.setEnabled(False)
            else:
                preset = self.presets[idx]
                prefer_trace = self.rb_trace.isChecked()
                self.sim.apply_preset(preset, prefer_exact_trace=prefer_trace)
                self.slider_psr.setValue(int(round(preset.psr_pct * 10)))
                self.spin_psr.setValue(preset.psr_pct)
                self.slider_L.setValue(int(round(min(25.0, preset.mean_L) * 100)))
                self.spin_L.setValue(preset.mean_L)
                has_tr = bool(preset.trace_path and os.path.exists(preset.trace_path))
                self.rb_trace.setEnabled(has_tr)
                if not has_tr:
                    self.rb_gilbert.setChecked(True)
        finally:
            self._suppress_slider_cb = False
        self._tick_stats()

    def _on_psr_slider(self, val: int):
        if self._suppress_slider_cb:
            return
        psr = val / 10.0
        self._suppress_slider_cb = True
        self.spin_psr.setValue(psr)
        self.rb_gilbert.setChecked(True)
        self._suppress_slider_cb = False
        self.sim.set_manual_params(psr_pct=psr)

    def _on_psr_spin(self, val: float):
        if self._suppress_slider_cb:
            return
        self._suppress_slider_cb = True
        self.slider_psr.setValue(int(round(val * 10)))
        self.rb_gilbert.setChecked(True)
        self._suppress_slider_cb = False
        self.sim.set_manual_params(psr_pct=val)

    def _on_L_slider(self, val: int):
        if self._suppress_slider_cb:
            return
        mean_L = val / 100.0
        self._suppress_slider_cb = True
        self.spin_L.setValue(mean_L)
        self.rb_gilbert.setChecked(True)
        self._suppress_slider_cb = False
        self.sim.set_manual_params(mean_L=mean_L)

    def _on_L_spin(self, val: float):
        if self._suppress_slider_cb:
            return
        self._suppress_slider_cb = True
        self.slider_L.setValue(int(round(min(25.0, val) * 100)))
        self.rb_gilbert.setChecked(True)
        self._suppress_slider_cb = False
        self.sim.set_manual_params(mean_L=val)

    def _on_mode_radio(self):
        if self._suppress_slider_cb:
            return
        self.sim.set_use_exact_trace(self.rb_trace.isChecked())

    def _tick_stats(self):
        s = self.sim.snapshot()
        preset: FieldPreset | None = s["preset"]
        if preset is not None:
            site = preset.site_zh if self.lang == "zh" else preset.site_en
            self.lbl_active_preset.setText(f"[{s['mode']}] {site} {preset.distance}  (Target PSR {s['target_psr']:.2f}%, L={s['target_L']:.2f})")
        else:
            self.lbl_active_preset.setText(f"[{s['mode']}] Custom Sliders  (Target PSR {s['target_psr']:.1f}%, L={s['target_L']:.2f})")
        self.lbl_live_stats.setText(
            f"Live 2s PSR: {s['live_psr']:5.1f}%  |  Live Avg L: {s['live_L']:4.2f}  |  Sim RSSI: {s['base_rssi']:.1f} dBm"
        )
        self.lbl_pkt_counts.setText(
            f"TX Pkts: {s['total_tx']}  |  Passed: {s['total_rx']}  |  Dropped: {s['total_dropped']}"
        )


class TxDashboardWindow(QMainWindow):
    """Dark-mode PyQt6 TX Dashboard for both tx.py (CC1352R1) and sim_tx.py (UDP + Channel Sim)."""

    def __init__(
        self,
        tx_engine: TxEngine,
        sim_mode: bool = False,
        channel_sim: ChannelSimulator | None = None,
        channel_win: ChannelSimulatorWindow | None = None,
        default_port: str | None = None,
        baud: int = DEFAULT_BAUD,
        sim_host: str = DEFAULT_SIM_HOST,
        sim_port: int = DEFAULT_SIM_PORT,
        default_source: str | int | None = None,
        auto_start: bool = True,
        lang: str = "zh",
    ):
        super().__init__()
        self.tx = tx_engine
        self.sim_mode = sim_mode
        self.channel_sim = channel_sim
        self.channel_win = channel_win
        self.default_port = default_port
        self.baud = baud
        self.sim_host = sim_host
        self.sim_port = sim_port
        self.lang = lang
        self._active_transport = None

        self.setStyleSheet(DARK_QSS)
        self.resize(1120, 680)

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
        self.lbl_pill = QLabel("○ TX IDLE")
        self.lbl_pill.setObjectName("LinkPillIdle")

        top.addWidget(self.lbl_brand)
        top.addSpacing(8)
        top.addWidget(self.lbl_sub)
        top.addSpacing(12)
        top.addWidget(self.btn_lang)
        top.addStretch()
        if self.sim_mode and self.channel_win is not None:
            self.btn_open_ch = QPushButton()
            self.btn_open_ch.clicked.connect(self._show_channel_win)
            top.addWidget(self.btn_open_ch)
            top.addSpacing(8)
        else:
            self.btn_open_ch = None
        top.addWidget(self.lbl_pill)
        main_lay.addLayout(top)

        # ---- Body ----
        body = QHBoxLayout()
        body.setSpacing(14)

        # Left Preview
        left = QVBoxLayout()
        left.setSpacing(6)
        self.lbl_prev_hdr = QLabel()
        self.lbl_prev_hdr.setObjectName("SectionHeader")
        vf = QFrame()
        vf.setObjectName("VideoFrame")
        vfl = QVBoxLayout(vf)
        vfl.setContentsMargins(4, 4, 4, 4)
        self.lbl_preview = QLabel("Starting TX capture...")
        self.lbl_preview.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.lbl_preview.setMinimumSize(640, 380)
        vfl.addWidget(self.lbl_preview)
        left.addWidget(self.lbl_prev_hdr)
        left.addWidget(vf, 1)

        # TX Telemetry bar below preview
        tel_card = QFrame()
        tel_card.setObjectName("Card")
        tl = QVBoxLayout(tel_card)
        tl.setContentsMargins(12, 8, 12, 8)
        self.lbl_tx_tel1 = QLabel("Enc FPS: 0.0  |  Block: k=0, r=0 (FEC 0.0%)  |  GOP: 0 B")
        self.lbl_tx_tel1.setStyleSheet("color: #38BDF8; font-size: 12px; font-weight: 700;")
        self.lbl_tx_tel2 = QLabel("Sent: 0  |  Overwritten: 0  |  Data Pkts: 0  |  Filler Pkts: 0")
        self.lbl_tx_tel2.setStyleSheet("color: #94A3B8; font-size: 11px;")
        tl.addWidget(self.lbl_tx_tel1)
        tl.addWidget(self.lbl_tx_tel2)
        left.addWidget(tel_card)
        body.addLayout(left, 1)

        # Right Controls Sidebar
        side_w = QWidget()
        side_w.setFixedWidth(340)
        side = QVBoxLayout(side_w)
        side.setSpacing(9)

        # Source Picker
        self.lbl_src_hdr = QLabel()
        self.lbl_src_hdr.setObjectName("SectionHeader")
        side.addWidget(self.lbl_src_hdr)
        src_row = QHBoxLayout()
        self.combo_src = QComboBox()
        self._populate_sources(default_source)
        self.combo_src.currentIndexChanged.connect(self._on_source_changed)
        btn_browse = QPushButton("...")
        btn_browse.setFixedWidth(38)
        btn_browse.clicked.connect(self._browse_video)
        src_row.addWidget(self.combo_src, 1)
        src_row.addWidget(btn_browse)
        side.addLayout(src_row)

        # 3 Iso-Bandwidth Modes
        self.lbl_modes_hdr = QLabel()
        self.lbl_modes_hdr.setObjectName("SectionHeader")
        side.addWidget(self.lbl_modes_hdr)
        self.mode_buttons: dict[int, QPushButton] = {}
        for m in MODES:
            btn = QPushButton(f"{m.name_zh} / {m.name_en}  (CRF {m.crf} | {m.tx_fps:.2f}→{m.rife_fps:.1f} fps)")
            btn.clicked.connect(lambda _checked=False, mid=m.mode_id: self._select_mode(mid))
            self.mode_buttons[m.mode_id] = btn
            side.addWidget(btn)

        # Edge AI & FEC Controls
        self.lbl_edge_hdr = QLabel()
        self.lbl_edge_hdr.setObjectName("SectionHeader")
        side.addWidget(self.lbl_edge_hdr)
        self.btn_fec = QPushButton()
        self.btn_fec.clicked.connect(self._toggle_fec)
        self.btn_yolo = QPushButton()
        self.btn_yolo.clicked.connect(self._toggle_yolo)
        self.chk_boxes = QCheckBox("Draw YOLO boxes on TX preview")
        self.chk_boxes.setChecked(self.tx.draw_yolo_boxes)
        self.chk_boxes.toggled.connect(lambda v: setattr(self.tx, "draw_yolo_boxes", v))
        side.addWidget(self.btn_fec)
        side.addWidget(self.btn_yolo)
        side.addWidget(self.chk_boxes)

        # Link Control
        self.lbl_ctrl_hdr = QLabel()
        self.lbl_ctrl_hdr.setObjectName("SectionHeader")
        side.addWidget(self.lbl_ctrl_hdr)
        lrow = QHBoxLayout()
        if self.sim_mode:
            self.edit_host = QLineEdit(self.sim_host)
            self.edit_port = QLineEdit(str(self.sim_port))
            self.edit_port.setFixedWidth(72)
            lrow.addWidget(QLabel("UDP:"))
            lrow.addWidget(self.edit_host, 1)
            lrow.addWidget(self.edit_port)
        else:
            self.combo_port = QComboBox()
            self.combo_port.setEditable(True)
            self._refresh_ports()
            btn_ref = QPushButton("↻")
            btn_ref.setFixedWidth(36)
            btn_ref.clicked.connect(self._refresh_ports)
            lrow.addWidget(self.combo_port, 1)
            lrow.addWidget(btn_ref)
        side.addLayout(lrow)

        self.btn_tx = QPushButton()
        self.btn_tx.clicked.connect(self._toggle_tx)
        side.addWidget(self.btn_tx)

        side.addStretch()

        self.lbl_yolo_status = QLabel()
        self.lbl_yolo_status.setObjectName("YoloIdle")
        self.lbl_yolo_status.setAlignment(Qt.AlignmentFlag.AlignCenter)
        side.addWidget(self.lbl_yolo_status)

        body.addWidget(side_w)
        main_lay.addLayout(body, 1)

        self._apply_language()
        self._sync_buttons()

        self._timer = QTimer(self)
        self._timer.timeout.connect(self._tick)
        self._timer.start(60)

        if auto_start:
            QTimer.singleShot(150, self._start_tx)

    def _populate_sources(self, default_source):
        self.combo_src.clear()
        self.combo_src.addItem("📷 Webcam (Camera 0)", "camera:0")
        vids = discover_demo_videos()
        for label, path in vids:
            self.combo_src.addItem(f"🎬 {label}", path)

        if default_source is not None:
            if isinstance(default_source, int):
                self.combo_src.setCurrentIndex(0)
            else:
                abs_def = os.path.abspath(str(default_source))
                found = False
                for i in range(self.combo_src.count()):
                    d = self.combo_src.itemData(i)
                    if isinstance(d, str) and not d.startswith("camera:") and os.path.abspath(d) == abs_def:
                        self.combo_src.setCurrentIndex(i)
                        found = True
                        break
                if not found:
                    self.combo_src.addItem(f"🎬 {os.path.basename(abs_def)}", abs_def)
                    self.combo_src.setCurrentIndex(self.combo_src.count() - 1)
        elif self.sim_mode and self.combo_src.count() > 1:
            # Prefer UAVdataset50/40.mp4 or first demo video in simulator mode
            target_idx = 1
            for i in range(1, self.combo_src.count()):
                if "40.mp4" in str(self.combo_src.itemData(i)):
                    target_idx = i
                    break
            self.combo_src.setCurrentIndex(target_idx)

        self.tx.set_source(self.combo_src.currentData())

    def _on_source_changed(self, idx: int):
        if idx >= 0:
            self.tx.set_source(self.combo_src.itemData(idx))

    def _browse_video(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select Video File", "", "Video Files (*.mp4 *.MP4 *.mkv *.avi *.mov)")
        if path:
            self.combo_src.addItem(f"🎬 {os.path.basename(path)}", path)
            self.combo_src.setCurrentIndex(self.combo_src.count() - 1)

    def _refresh_ports(self):
        if self.sim_mode:
            return
        cur = self.combo_port.currentText()
        self.combo_port.clear()
        for dev, desc in list_serial_ports():
            self.combo_port.addItem(f"{dev} ({desc})" if desc else dev, dev)
        if self.default_port:
            self.combo_port.setCurrentText(self.default_port)
        elif cur:
            self.combo_port.setCurrentText(cur)

    def _show_channel_win(self):
        if self.channel_win is not None:
            self.channel_win.show()
            self.channel_win.raise_()
            self.channel_win.activateWindow()

    def _toggle_lang(self):
        self.lang = "zh" if self.lang == "en" else "en"
        self._apply_language()
        self._sync_buttons()
        if self.channel_win is not None:
            self.channel_win.set_language(self.lang)

    def _apply_language(self):
        T = TEXTS[self.lang]
        self.setWindowTitle(f"{T['tx_brand']} — {T['tx_title_sim' if self.sim_mode else 'tx_title_hw']}")
        self.lbl_brand.setText(T["tx_brand"])
        self.lbl_sub.setText(T["tx_title_sim"] if self.sim_mode else T["tx_title_hw"])
        self.lbl_prev_hdr.setText(T["tx_preview"])
        self.lbl_src_hdr.setText(T["source_hdr"])
        self.lbl_modes_hdr.setText(T["modes_hdr"])
        self.lbl_edge_hdr.setText(T["edge_hdr"])
        self.lbl_ctrl_hdr.setText(T["control"])
        if self.btn_open_ch is not None:
            self.btn_open_ch.setText(T["open_ch"])

    def _sync_buttons(self):
        T = TEXTS[self.lang]
        s = self.tx.snapshot()
        want_mode = s["want_mode_id"]
        for mid, btn in self.mode_buttons.items():
            btn.setObjectName("ModeActive" if mid == want_mode else "ModeInactive")

        if s["fec_enabled"]:
            self.btn_fec.setText("🛡 RS FEC SATURATED (~34.5%) [ ON ]" if self.lang == "en" else "🛡 飽和式 RS FEC（~34.5%）[ 開啟 ]")
            self.btn_fec.setObjectName("BtnSrOn")
        else:
            self.btn_fec.setText("🛡 RS FEC (r=0) [ OFF ]" if self.lang == "en" else "🛡 RS FEC（r=0 關閉對照）[ 關閉 ]")
            self.btn_fec.setObjectName("BtnToggleOff")

        if s["yolo_enabled"]:
            self.btn_yolo.setText("👁 YOLOv10n EDGE DETECT [ ON ]" if self.lang == "en" else "👁 YOLOv10n 邊緣人員偵測 [ 開啟 ]")
            self.btn_yolo.setObjectName("BtnRifeOn")
        else:
            self.btn_yolo.setText("👁 YOLOv10n EDGE DETECT [ OFF ]" if self.lang == "en" else "👁 YOLOv10n 邊緣人員偵測 [ 關閉 ]")
            self.btn_yolo.setObjectName("BtnToggleOff")

        if self._active_transport is not None:
            self.btn_tx.setText(T["stop_tx"])
            self.btn_tx.setObjectName("BtnStop")
            self.lbl_pill.setText(f"● TX ACTIVE: {self._active_transport.label}")
            self.lbl_pill.setObjectName("LinkPillActive")
        else:
            self.btn_tx.setText(T["start_tx"])
            self.btn_tx.setObjectName("BtnStart")
            self.lbl_pill.setText("○ TX IDLE")
            self.lbl_pill.setObjectName("LinkPillIdle")

        for w in (*self.mode_buttons.values(), self.btn_fec, self.btn_yolo, self.btn_tx, self.lbl_pill):
            w.style().unpolish(w)
            w.style().polish(w)

    def _select_mode(self, mode_id: int):
        self.tx.set_mode(mode_id)
        self._sync_buttons()

    def _toggle_fec(self):
        self.tx.set_fec_enabled(not self.tx.fec_enabled)
        self._sync_buttons()

    def _toggle_yolo(self):
        self.tx.set_yolo_enabled(not self.tx.yolo_enabled)
        self._sync_buttons()

    def _start_tx(self):
        try:
            if self.sim_mode:
                host = self.edit_host.text().strip() or self.sim_host
                port = int(self.edit_port.text().strip() or self.sim_port)
                tr = UdpSimTxTransport(self.channel_sim, host=host, port=port)
            else:
                idx = self.combo_port.currentIndex()
                raw_txt = self.combo_port.currentText().strip()
                port_arg = self.combo_port.itemData(idx) if (idx >= 0 and self.combo_port.itemText(idx) == raw_txt) else raw_txt
                tr = SerialTxTransport(port=port_arg or None, baud=self.baud)
            self._active_transport = tr
            self.tx.set_transport(tr)
            self.tx.start()
        except Exception as exc:
            QMessageBox.warning(self, "TX Start Error", str(exc))
        self._sync_buttons()

    def _stop_tx(self):
        self.tx.stop()
        if self._active_transport is not None:
            self._active_transport.close()
            self._active_transport = None
            self.tx.set_transport(None)
        self._sync_buttons()

    def _toggle_tx(self):
        if self._active_transport is not None:
            self._stop_tx()
        else:
            self._start_tx()

    def _tick(self):
        T = TEXTS[self.lang]
        pv = self.tx.get_preview_frame()
        if pv is not None:
            tw = max(320, self.lbl_preview.width() - 4)
            th = max(180, self.lbl_preview.height() - 4)
            self.lbl_preview.setPixmap(_bgr_to_pixmap(pv, tw, th))

        s = self.tx.snapshot()
        m = MODES[s["mode_id"]]
        self.lbl_tx_tel1.setText(
            f"[{m.name_en} CRF {m.crf}] Enc: {s['enc_fps']:.2f} fps  |  Block k={s['last_k']}, r={s['last_r']} "
            f"(FEC {s['last_fec_pct']:.1f}%)  |  GOP: {s['last_gop_bytes']} B"
        )
        self.lbl_tx_tel2.setText(
            f"Blocks Sent: {s['blocks_sent']} (Overwritten: {s['blocks_overwritten']})  |  "
            f"Data: {s['data_pkts']}  Filler: {s['filler_pkts']}  |  YOLO: {s['yolo_ms']:.1f} ms"
        )
        if s["yolo_alert"]:
            self.lbl_yolo_status.setText(f"{T['yolo_hit']} ({s['yolo_count']})")
            if self.lbl_yolo_status.objectName() != "YoloAlert":
                self.lbl_yolo_status.setObjectName("YoloAlert")
                self.lbl_yolo_status.style().unpolish(self.lbl_yolo_status)
                self.lbl_yolo_status.style().polish(self.lbl_yolo_status)
        else:
            self.lbl_yolo_status.setText(T["yolo_wait"])
            if self.lbl_yolo_status.objectName() != "YoloIdle":
                self.lbl_yolo_status.setObjectName("YoloIdle")
                self.lbl_yolo_status.style().unpolish(self.lbl_yolo_status)
                self.lbl_yolo_status.style().polish(self.lbl_yolo_status)

    def closeEvent(self, event):
        self._timer.stop()
        self._stop_tx()
        if self.channel_win is not None:
            self.channel_win.close()
        super().closeEvent(event)
