"""Shared dark-mode QSS theme (matching Report Fig. 2-15) and EN/中 bilingual labels."""

from __future__ import annotations

import os


def fix_qt_plugin_path():
    """Prevent opencv-python's bundled Qt5 plugin path from breaking PyQt6 on Linux/Wayland/X11."""
    cur = os.environ.get("QT_QPA_PLATFORM_PLUGIN_PATH", "")
    if "cv2" in cur or "opencv" in cur:
        os.environ.pop("QT_QPA_PLATFORM_PLUGIN_PATH", None)
    try:
        from PyQt6.QtCore import QLibraryInfo
        qt6_plugins = QLibraryInfo.path(QLibraryInfo.LibraryPath.PluginsPath)
        if qt6_plugins and os.path.isdir(qt6_plugins):
            os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = os.path.join(qt6_plugins, "platforms")
    except Exception:
        pass


DARK_QSS = """
QMainWindow, QWidget#RootWidget {
    background-color: #0B0F17;
    color: #E2E8F0;
    font-family: "Noto Sans CJK TC", "Microsoft JhengHei", "Segoe UI", sans-serif;
}
QLabel {
    color: #CBD5E1;
}
QCheckBox, QRadioButton {
    color: #E2E8F0;
    spacing: 8px;
    font-size: 12px;
}
QCheckBox:disabled, QRadioButton:disabled {
    color: #475569;
}
QScrollBar:vertical {
    background: #0F172A;
    width: 10px;
    margin: 2px 0;
    border-radius: 5px;
}
QScrollBar::handle:vertical {
    background: #334155;
    min-height: 24px;
    border-radius: 5px;
}
QScrollBar::handle:vertical:hover {
    background: #475569;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0px;
}
QLabel#TitleBrand {
    color: #38BDF8;
    font-size: 18px;
    font-weight: 700;
}
QLabel#TitleSub {
    color: #E2E8F0;
    font-size: 16px;
    font-weight: 500;
}
QLabel#SectionHeader {
    color: #64748B;
    font-size: 11px;
    font-weight: 700;
    letter-spacing: 1px;
}
QFrame#Card {
    background-color: #121826;
    border: 1px solid #1E293B;
    border-radius: 10px;
}
QFrame#VideoFrame {
    background-color: #05080F;
    border: 1px solid #1E293B;
    border-radius: 10px;
}
QLabel#MetricTitle {
    color: #64748B;
    font-size: 10px;
    font-weight: 700;
}
QLabel#MetricValue {
    color: #C084FC;
    font-size: 20px;
    font-weight: 700;
}
QLabel#MetricValueGreen {
    color: #4ADE80;
    font-size: 20px;
    font-weight: 700;
}
QLabel#MetricValueCyan {
    color: #38BDF8;
    font-size: 20px;
    font-weight: 700;
}
QLabel#MetricUnit {
    color: #64748B;
    font-size: 11px;
    font-weight: 600;
}
QPushButton {
    background-color: #1E293B;
    color: #E2E8F0;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 8px 12px;
    font-weight: 600;
}
QPushButton:hover {
    background-color: #273549;
    border-color: #475569;
}
QPushButton:disabled {
    background-color: #111827;
    color: #475569;
    border-color: #1E293B;
}
QPushButton#LangBtn {
    background-color: #161E2E;
    border: 1px solid #334155;
    border-radius: 14px;
    padding: 4px 12px;
    font-size: 12px;
}
QPushButton#BtnStart {
    background-color: #16A34A;
    border: none;
    color: #FFFFFF;
    font-size: 13px;
    font-weight: 700;
    padding: 10px;
}
QPushButton#BtnStart:hover { background-color: #15803D; }
QPushButton#BtnStop {
    background-color: #EF4444;
    border: none;
    color: #FFFFFF;
    font-size: 13px;
    font-weight: 700;
    padding: 10px;
}
QPushButton#BtnStop:hover { background-color: #DC2626; }
QPushButton#BtnSrOn {
    background-color: #22C55E;
    border: none;
    color: #052E16;
    font-size: 12px;
    font-weight: 700;
    padding: 9px;
}
QPushButton#BtnRifeOn {
    background-color: #38BDF8;
    border: none;
    color: #082F49;
    font-size: 12px;
    font-weight: 700;
    padding: 9px;
}
QPushButton#BtnToggleOff {
    background-color: #1E293B;
    border: 1px solid #334155;
    color: #94A3B8;
    font-size: 12px;
    font-weight: 700;
    padding: 9px;
}
QPushButton#ModeActive {
    background-color: #2563EB;
    border: 1px solid #60A5FA;
    color: #FFFFFF;
    font-weight: 700;
    padding: 8px;
}
QPushButton#ModeInactive {
    background-color: #161E2E;
    border: 1px solid #334155;
    color: #94A3B8;
    padding: 8px;
}
QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {
    background-color: #0F172A;
    color: #E2E8F0;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 6px 8px;
    font-size: 12px;
}
QListWidget {
    background-color: #0F172A;
    color: #E2E8F0;
    border: 1px solid #1E293B;
    border-radius: 8px;
    padding: 4px;
    font-size: 12px;
}
QListWidget::item {
    padding: 6px 8px;
    border-radius: 5px;
    margin: 1px 0;
}
QListWidget::item:hover {
    background-color: #1E293B;
}
QListWidget::item:selected {
    background-color: #1D4ED8;
    color: #FFFFFF;
}
QSlider::groove:horizontal {
    height: 8px;
    background: #1E293B;
    border-radius: 4px;
}
QSlider::handle:horizontal {
    background: #38BDF8;
    border: 2px solid #0B0F17;
    width: 18px;
    height: 18px;
    margin: -5px 0;
    border-radius: 9px;
}
QSlider::sub-page:horizontal {
    background: #2563EB;
    border-radius: 4px;
}
QLabel#LinkPillActive {
    background-color: #052E16;
    color: #4ADE80;
    border: 1px solid #16A34A;
    border-radius: 12px;
    padding: 4px 12px;
    font-size: 12px;
    font-weight: 700;
}
QLabel#LinkPillIdle {
    background-color: #1E293B;
    color: #94A3B8;
    border: 1px solid #334155;
    border-radius: 12px;
    padding: 4px 12px;
    font-size: 12px;
    font-weight: 700;
}
QLabel#YoloIdle {
    background-color: #121826;
    color: #F59E0B;
    border: 1px solid #334155;
    border-radius: 8px;
    padding: 9px 12px;
    font-size: 12px;
    font-weight: 700;
}
QLabel#YoloAlert {
    background-color: #7C2D12;
    color: #FEF08A;
    border: 2px solid #F97316;
    border-radius: 8px;
    padding: 9px 12px;
    font-size: 13px;
    font-weight: 800;
}
"""

TEXTS = {
    "en": {
        "rx_brand": "Long-Range UAV",
        "rx_title_hw": "923 MHz Receiver Dashboard (Hardware)",
        "rx_title_sim": "923 MHz Receiver Dashboard (Simulator)",
        "tx_brand": "Long-Range UAV TX",
        "tx_title_hw": "923 MHz Transmitter (CC1352R1)",
        "tx_title_sim": "923 MHz Transmitter (Simulator)",
        "ch_title": "RF Channel Simulator — PSR, Burst L & Field Presets",
        "primary_feed": "▸ PRIMARY FEED (1920×1080 HYBRID STVSR)",
        "tx_preview": "▸ TX INPUT & EDGE YOLOv10n PREVIEW",
        "telemetry": "TELEMETRY",
        "decoded_fps": "DECODED / OUT FPS",
        "link_rssi": "LINK RSSI",
        "frames_ok": "FRAMES OK",
        "success_rate": "SUCCESS RATE",
        "display_queue": "DISPLAY QUEUE & FEC",
        "control": "CONTROL",
        "start_link": "▶ START LINK",
        "stop_link": "■ TERMINATE LINK",
        "start_tx": "▶ START TX (113 pps)",
        "stop_tx": "■ STOP TX",
        "ai_models": "AI MODELS (HYBRID STVSR)",
        "sr_on": "● REAL-ESRGAN 4× [ ON ]",
        "sr_off": "○ REAL-ESRGAN 4× [ OFF ]",
        "sr_na": "✕ REAL-ESRGAN [ N/A ]",
        "rife_on": "◆ RIFE INTERPOLATION 6× [ ON ]",
        "rife_off": "◇ RIFE INTERPOLATION 6× [ OFF ]",
        "rife_na": "✕ RIFE INTERPOLATION [ N/A ]",
        "yolo_wait": "YOLO DETECTED: WAITING...",
        "yolo_hit": "⚠ YOLO DETECTED: PERSON ALERT!",
        "source_hdr": "VIDEO SOURCE",
        "modes_hdr": "ISO-BANDWIDTH MODES (H.265 GOP=3)",
        "edge_hdr": "EDGE AI & SATURATING FEC",
        "open_ch": "📡 OPEN CHANNEL SIMULATOR",
        "psr_lbl": "Packet Success Rate (PSR %)",
        "l_lbl": "Avg Continuous Loss Length (L pkts)",
        "presets_hdr": "LOGGED FIELD EXPERIMENTS (CLICK TO SNAP)",
        "mode_gilbert": "Gilbert–Elliott 2-State Burst Model (PSR, L)",
        "mode_trace": "Replay Exact Logged Field Trace (.txt)",
        "reload_logs": "↻ Reload results/",
        "reset_stats": "Reset Counters",
        "ideal_preset": "Ideal Lab Link  |  PSR 100.0%  |  L=1.00  (-55 dBm)",
    },
    "zh": {
        "rx_brand": "長距離無人機圖傳",
        "rx_title_hw": "923 MHz 接收端監控介面（硬體板）",
        "rx_title_sim": "923 MHz 接收端監控介面（模擬器）",
        "tx_brand": "長距離無人機發送端",
        "tx_title_hw": "923 MHz 發送端控制台（CC1352R1）",
        "tx_title_sim": "923 MHz 發送端控制台（模擬器）",
        "ch_title": "無線通道模擬器 — PSR、平均連掉包 L 與實測場域預設",
        "primary_feed": "▸ 主影像視窗（1920×1080 混合式 STVSR）",
        "tx_preview": "▸ TX 來源影像與邊緣 YOLOv10n 偵測預覽",
        "telemetry": "即時遙測數據",
        "decoded_fps": "解碼 / 輸出幀率",
        "link_rssi": "鏈路訊號強度",
        "frames_ok": "正確解碼幀數",
        "success_rate": "封包成功率",
        "display_queue": "顯示佇列與 FEC 狀態",
        "control": "連線控制",
        "start_link": "▶ 啟動連線",
        "stop_link": "■ 終止連線",
        "start_tx": "▶ 啟動發送（113 pps）",
        "stop_tx": "■ 停止發送",
        "ai_models": "AI 重建模型（混合 STVSR）",
        "sr_on": "● REAL-ESRGAN 4× [ 開啟 ]",
        "sr_off": "○ REAL-ESRGAN 4× [ 關閉 ]",
        "sr_na": "✕ REAL-ESRGAN [ 未載入 ]",
        "rife_on": "◆ RIFE 光流補幀 6× [ 開啟 ]",
        "rife_off": "◇ RIFE 光流補幀 6× [ 關閉 ]",
        "rife_na": "✕ RIFE 光流補幀 [ 未載入 ]",
        "yolo_wait": "YOLO 警示：待機中...",
        "yolo_hit": "⚠ YOLO 警示：偵測到人員目標！",
        "source_hdr": "影像來源選擇",
        "modes_hdr": "等頻寬三模式（H.265 GOP=3）",
        "edge_hdr": "邊緣 AI 與飽和式 FEC 控制",
        "open_ch": "📡 開啟通道模擬器視窗",
        "psr_lbl": "封包成功率 PSR (%)",
        "l_lbl": "平均連續掉包長度 L（封包數）",
        "presets_hdr": "場測實錄預設條件（點擊自動套用滑桿與參數）",
        "mode_gilbert": "Gilbert–Elliott 兩態突發模型（依 PSR、L 連續模擬）",
        "mode_trace": "重播該場測完整逐包掉包紀錄檔（trace.txt）",
        "reload_logs": "↻ 重新掃描 results/",
        "reset_stats": "歸零統計",
        "ideal_preset": "理想無損實驗室鏈路  |  PSR 100.0%  |  L=1.00  (-55 dBm)",
    },
}
