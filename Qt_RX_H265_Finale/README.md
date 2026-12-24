# Qt_RX_H265_Finale：最終版 RX 介面

接收 `FINALE/tx.py`（實際硬體）或 `FINALE/sim_tx.py`（模擬器）。外觀沿用 `Qt_RX_H265`，接收流程直接呼叫 `FINALE/core`。

## 第一次使用

1. **產生 AI engine**（每台電腦做一次）。用跑 RX 的 Python 執行：

   ```
   cd /d D:\EE_project\Qt_RX_H265_Finale
   python build_engines.py
   ```

   最後看到 `[OK]` 才算成功。沒做這步也能收影像，但 RealESRGAN 和 RIFE 會顯示「未載入」，畫面只用一般放大。

2. **編譯**：Qt Creator 開啟這個資料夾的 `CMakeLists.txt`，按執行。需要 Qt 6.5 以上和 Qt Serial Port 模組（和舊版相同）。

Python 需要的套件：`av opencv-python cryptography pyserial numpy`，AI 另外要 `torch tensorrt`。

## 操作

- 選 RX 板的 COM 埠 → 開始連線。使用 CP210x 晶片的 RX 板會自動選好；插拔後按 ⟳ 重新掃描。
- 沒有硬體時選 `SIM  UDP 5500`，另外執行 `python FINALE\sim_tx.py`。不能和 `FINALE/sim_rx.py` 同時開，兩個會搶同一個埠。
- 模式（高畫質／平衡／高流暢）由 TX 決定，RX 會自動跟著切換。
- **雙畫面比較**：左邊是 RX 收到的原始畫面，右邊是 RealESRGAN + RIFE 都開的結果，兩邊是同一時刻。打開時兩個模型鎖定為開，關掉後恢復原本的設定。影像左右的黑邊會自動裁掉。AI 載入完成前不能切換，但可以在開始連線前先打開。
- 「正確幀數」後面若出現「N 解不出」，代表有 N 張已收到、但 H.265 解不出畫面；細節在 Qt Creator 的「應用程式輸出」。

## 換電腦或搬資料夾

| 要改的東西 | 做法 |
| --- | --- |
| Python 路徑 | 改 `mainwindow.cpp` 最上面的 `Config::PYTHON`，或設環境變數 `RX_PYTHON` |
| 資料夾不在 `EE_project` 底下 | 設環境變數 `FINALE_ROOT` 指向 `EE_project` |

## 出問題時

錯誤訊息會直接顯示在影像區。要看完整紀錄就手動跑 bridge：

```
python rx_bridge_finale.py COM3 > nul
```

## 檔案

| 檔案 | 用途 |
| --- | --- |
| `mainwindow.cpp/.h`、`main.cpp`、`CMakeLists.txt` | Qt 介面 |
| `rx_bridge_finale.py` | 接收程式，由介面自動啟動 |
| `build_engines.py` | 產生並檢查 TensorRT engine，輸出到 `EE_project\models` |
