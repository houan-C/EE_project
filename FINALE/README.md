# FINALE — 923 MHz 長距離無人機 AI 影像傳輸完整系統（硬體版＋模擬器版）

完整實作專題報告書（`report/專題報告書_v2.pdf`）所有端到端功能，提供**無硬體本機模擬器**與**CC1352R1 實板連線**兩套對稱入口，共用 100% 相同的編碼、加密、FEC、解碼與混合式 STVSR 管線。

## 資料夾結構
- `FINALE/sim_tx.py`：無硬體發送端（開啟 TX 控制台＋**獨立通道模擬器視窗**，可即時拖拉 `PSR` 與平均連掉包長度 `L`，或一鍵點擊 19 組海岸實測紀錄自動套用）
- `FINALE/sim_rx.py`：無硬體接收端（UDP 接收與 CC1352R1 v8 相同格式的封包流，運行完整 RS FEC＋AES-GCM＋Hybrid STVSR＋深色 PyQt6 監控介面）
- `FINALE/tx.py`：硬體發送端（經 UART 921600 baud 連續以 113 pps 寫入 CC1352R1 v8 TX 板；亦支援 `--headless` 無介面模式）
- `FINALE/rx.py`：硬體接收端（經 UART 921600 baud 解析 CC1352R1 v8 RX 韌體紀錄，運行與 `sim_rx.py` 完全相同的 AI 還原與監控介面）
- `FINALE/core/`：共用核心模組（`protocol.py`、`transport.py`、`channel_sim.py`、`tx_pipeline.py`、`stvsr_engine.py`、`rx_pipeline.py`、`ui_theme.py`、`ui_tx.py`、`ui_rx.py`）

## 核心功能一覽（對齊報告書規格）
1. **等頻寬三模式 H.265（`480×270`, `GOP=3`, `libx265 ultrafast/zerolatency/info=0`）**：
   - **高畫質 Quality**：`CRF=34`, `2.45 fps` TX $\rightarrow$ `14.7 fps` RIFE $6\times$
   - **平衡預設 Balanced**：`CRF=36`, `5.00 fps` TX $\rightarrow$ `30.0 fps` RIFE $6\times$
   - **高流暢 Performance**：`CRF=38`, `9.80 fps` TX $\rightarrow$ `58.8 fps` RIFE $6\times$
2. **單向飽和式 RS FEC（`GF(2^8)` Cauchy MDS）**：自動以 $r_{\text{sat}} = \max(0, \min(\lfloor 113\times 3 / F_{\text{tx}} \rfloor - k,\; 255 - k))$ 填滿剩餘通道（約 34%–35% 冗餘），並支援於 TX 介面一鍵開關 FEC 做即時對比。
3. **邊緣 YOLOv10n 人員偵測＋AES-256-GCM AEAD 加密**：原畫質端偵測人員，將 Alert 旗標直接寫入 **8-byte FEC 封包標頭**（`0xC6` vs `0xC5`）及 12-byte 加密影格標頭，弱訊號下收到任一封包即刻點亮 RX 端警示燈。
4. **接收端混合式 STVSR（`480×270 -> 1920×1080`, RIFE $6\times$）**：使用 `models/realesr-general-x4v3_480x270_fp16.engine` 與 `models/flownet_512x320_flow_fp16.engine`（修正金字塔尺度 `[16, 8, 4, 2, 1]`），支援 4 種 SR／RIFE 開關組合與無 GPU 環境自動降級。
5. **獨立通道模擬器視窗（`sim_tx.py`）**：
   - 即時調整 **封包成功率 `PSR`（0–100%）** 與 **平均連續掉包長度 `L`（1–25+）**。
   - 內建全部 **19 組瑞芳／福隆海岸場測預設**（並自動掃描 `results/` 中新增的場測紀錄），點擊即自動吸附 `PSR`、`L` 與模擬 `RSSI`，並可自由切換 **Gilbert–Elliott 兩態模型**或**精準重播該場測逐包 `trace.txt`**。

## 快速執行（於專案根目錄或 `FINALE/` 內皆可）

### 1. 本機模擬器（無需 RF 硬體）
開兩個終端機分別執行：
```bash
# 終端機 1（接收端，啟動 GPU Hybrid STVSR 監控介面）
python FINALE/sim_rx.py

# 終端機 2（發送端，自動開啟 TX 控制台 ＋ 獨立通道模擬器視窗）
python FINALE/sim_tx.py
```

### 2. CC1352R1 實板連線
```bash
# 查看可用 COM / tty 序列埠
python FINALE/tx.py --list-ports

# 接收端接 RX 板
python FINALE/rx.py --port COM5          # Linux 例：--port /dev/ttyACM1

# 發送端接 TX 板（攝影機或影片檔）
python FINALE/tx.py --port COM6 --camera 0
python FINALE/tx.py --port COM6 --video UAVdataset50/40.mp4
python FINALE/tx.py --port COM6 --camera 0 --headless   # 機載無螢幕模式
```
