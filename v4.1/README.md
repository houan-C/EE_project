# v4.1：H.265 GOP2 + 封包層 FEC + 兩種壓縮模式（TX 只用 CPU，RX 用 GPU 跑 RIFE、Real-ESRGAN）

報告第四章的設計實作版本。TX 只用 CPU；RX 的 RIFE 補幀與 Real-ESRGAN 超解析用 GPU（模型檔不放在這個資料夾）。

## 檔案

| 檔案 | 用途 |
|---|---|
| `TX_H265_FEC.py` | 發送端：H.265 GOP2 編碼、AES-GCM 加密、FEC、每秒 113 包送出 |
| `RX_H265_FEC.py` | 接收端：解析韌體輸出、FEC 還原、解密、H.265 解碼、RIFE、Real-ESRGAN、顯示 |
| `ai_models.py` | RX 用的 RIFE / Real-ESRGAN 推論（TensorRT 或 onnxruntime） |
| `h265fec_common.py` | TX、RX 共用：封包格式、Reed-Solomon 抹除碼、區塊組裝、AES-GCM |
| `selftest_v41.py` | 離線自我測試（不需要開發板、不需要 PyAV，需要 ffmpeg） |

需要的套件：`pip install opencv-python numpy av cryptography pyserial`
（`av` 是 PyAV，v4.0.x 已經在用；自我測試另外需要有 libx265 的 ffmpeg。）
RX 的 GPU 部分另外需要 tensorrt + torch（CUDA），和跑 v4.0.1 RX 的環境相同；或改用 onnxruntime-gpu。

## 使用方式

```
python TX_H265_FEC.py --video input.mp4          # 影片檔，循環播放
python TX_H265_FEC.py --camera 0                 # 攝影機
python TX_H265_FEC.py --video input.mp4 --port 6 # 指定 COM6（不指定會自動找 LaunchPad）
python TX_H265_FEC.py --video input.mp4 --dry-run   # 不開 COM port，只測試編碼

python RX_H265_FEC.py --port 5                   # 在程式資料夾找 engine
python RX_H265_FEC.py --port 5 --rife-model D:\xxx\flownet.engine --sr-model D:\xxx\realesr-general-x4v3.engine
python RX_H265_FEC.py --port 5 --backend ort-cuda --rife-model D:\xxx\flownet.onnx --sr-model D:\xxx\realesr-general-x4v3.onnx
python RX_H265_FEC.py --port 5 --no-ai           # 不載入模型，只用 CPU
```

不指定 `--port` 時會自動找 COM port（優先 CP210x）。

RX 沒有指定模型路徑時，會在程式資料夾依序找：

- RIFE：`rife*.engine` → `flownet*.engine`
- Real-ESRGAN：`realesr-general*.engine` → `realesr_*.engine`

用 ONNX 時副檔名改成 `.onnx`。找不到或載入失敗時，該功能自動關閉，其他照常運作，啟動時會印出原因。

可以直接用的模型（兩組都是 realesr-general-x4v3 與 flownet）：

| 來源 | RIFE | Real-ESRGAN |
|---|---|---|
| v4.0.1 RX 用的 | `flownet.engine`（輸入高 256） | `realesr-general-x4v3.engine`（輸入 240×320） |
| `fec_field/ai_trt/build_engines.py` 建的 | `rife_320x192_fp16.engine` | `realesr_320x240_fp16.engine` |

`RX_release` 裡的 `RealESRGAN_x4plus_fp16_NEW.engine` 是另一個模型（x4plus），報告的模擬沒有用它。

RX 視窗中按鍵：

| 按鍵 | 動作 |
|---|---|
| `r` | 開關 RIFE |
| `s` | 開關 Real-ESRGAN |
| `q` | 結束 |

TX 視窗中按鍵：

| 按鍵 | 動作 |
|---|---|
| `+` | 高畫質模式：CRF 34，r = 1 |
| `-` | 高流暢模式：CRF 38，r = 2（預設） |
| `q` | 結束 |

切換會在目前這組 I+P 送完後生效（重新建立編碼器，第一幀一定是 I 幀）。RX 不需要操作，模式會顯示在畫面上。

## 資料流程

TX：

1. 影像縮成 320×180（INTER_AREA；高度依來源比例計算）。
2. libx265 編碼：ultrafast、zerolatency、keyint = 2、不使用 B 幀、關閉場景切換偵測、`info=0`。每個 I 幀前都附有 VPS/SPS/PPS，所以每一組 I+P 都能獨立解碼。
3. 每一組 I+P 為一個區塊。每一幀各自加上 12 B 標頭並以 AES-GCM 加密（nonce 12 B + tag 16 B），每幀開銷共 40 B。
4. 區塊資料切成 k 個 222 B 資料包，k = ⌈(I + 40 + P + 40) / 222⌉，再以 Reed-Solomon（Cauchy 系統碼）產生 r 個冗餘包。
5. 每包加上 8 B 標頭成為 230 B，固定每秒 113 包寫入 CC1352。只送最新的區塊；前一個區塊還沒送完時產生的新區塊，會蓋掉還在等待的舊區塊。沒有資料時送填充封包，讓位元組流保持連續（韌體約 100 ms 沒收到資料會切出短包）。

RX：

1. 解析韌體輸出 `[L][內容][RSSI][狀態]`。
2. 在位元組流中找出 230 B 封包，以 CRC16 檢查。
3. 同一區塊收到任意 k 包，即可用 RS 還原；少於 k 包則整個區塊放棄。
4. AES-GCM 解密並驗證，然後 H.265 解碼，畫面放進 RIFE 佇列（上限 30 張，滿了丟棄）。
5. RIFE：前一張和這一張的平均絕對差 < 60 時，先插入中間幀（timestep 0.5），再放這一張。差太多時不補，避免補出很怪的中間幀。
6. 顯示佇列：每 1/29.97 秒取一張，佇列超過 17 張時丟到剩 17 張。
7. Real-ESRGAN 4 倍放大成 1280×720；關閉時用 INTER_LINEAR 放大。

以上 RX 行為和報告 6.5 節的模擬（`fec_field/render_video.py`，照 `Qt_RX_H265/rx_bridge_h265.py`）相同。

畫面是 320×180，模型輸入是 320×240（Real-ESRGAN）或 320×256、320×192（RIFE）。程式在畫面下方補邊（重複最後一列），輸出後再裁掉，不把畫面拉伸成 4:3。這也和模擬相同。

畫面左上角依序顯示：
- 顯示 FPS（括號內是其中 RIFE 補的幀數）、目前模式、RSSI
- 封包成功率（每秒收到的封包數 / 113，包含填充封包）
- 區塊統計（成功／其中靠 FEC 還原／遺失／驗證失敗）
- RIFE、SR 是否開啟

終端機每秒印一次統計，包含 RIFE 與 SR 每張花的時間。

## FEC 封包格式（230 B）

| 欄位 | 大小 | 說明 |
|---|---|---|
| magic | 1 B | 0xC5 |
| blk | 2 B | 區塊編號（16-bit，循環） |
| idx | 1 B | 0..k-1 為資料包，k..k+r-1 為冗餘包 |
| k | 1 B | 0 代表填充封包 |
| r | 1 B | 冗餘包數 |
| crc16 | 2 B | CRC-CCITT（前 6 B + payload） |
| payload | 222 B | 區塊資料或冗餘資料 |

區塊內每一幀的紀錄：`'HV'`（2 B）、類型（1 B，1 = I、2 = P）、模式（1 B）、幀序號（4 B）、長度（4 B），之後接 nonce + 密文 + tag。紀錄標頭同時作為 AES-GCM 的 AAD，所以標頭被竄改也會驗證失敗。

## 自我測試結果（selftest_v41.py）

測試方式：用 ffmpeg 以相同參數編碼 fly_1 的前 60 秒，照 TX 的方式組區塊、加密、FEC、排程，套用 11/29 3.9 km 的實測掉包序列，再交給 RX 的解析流程。最後以 ffmpeg 解碼還原出的 H.265。

| 模式 | 通道 | 成功區塊（靠 FEC 還原） | 模型預期 | 解出幀數 |
|---|---|---|---|---|
| 高畫質 | 不掉包 | 888（0） | 888 | 1776，全部正常 |
| 高畫質 | 3.9 km，RF 封包對齊 | 174（51） | 174 | 348，全部正常 |
| 高畫質 | 3.9 km，RF 封包錯位 37 B | 117（12） | 174 | 234，全部正常 |
| 高流暢 | 不掉包 | 898（0） | 898 | 1796，全部正常 |
| 高流暢 | 3.9 km，RF 封包對齊 | 274（117） | 274 | 548，全部正常 |
| 高流暢 | 3.9 km，RF 封包錯位 37 B | 183（48） | 274 | 366，全部正常 |

RS 抹除碼另外以 500 組隨機的 k、r 與遺失位置測試，全部正確。

RIFE 與 Real-ESRGAN 的前後處理：用 ONNX（CPU）跑 `ai_models.py`，和報告模擬用的 `render_video.py` 比對，輸出逐像素完全相同。補幀的條件（差 < 60 才補）也另外測過。

對齊時，成功的區塊數與報告模擬模型（區塊內遺失封包數 ≤ r 就成功）完全一致。前 60 秒是 3.9 km 實測中成功率最低的一段，所以幀數比 150 秒的平均低。

## 注意事項

1. **PyAV 與 TensorRT 沒有在我的環境測過。** 自我測試用 ffmpeg 取代 PyAV，用 ONNX CPU 取代 TensorRT。
   - TX 的 PyAV 寫法沿用 v4.0.1，只多了 `x265-params`、`gop_size = 2` 和 `pts`。請先用 `--dry-run` 確認 TX 能正常編碼，再接上開發板。
   - TensorRT 的呼叫方式沿用 `fec_field/ai_trt/run_ai.py`，你之前在這台電腦上跑過。
   - 如果 RX 啟動時印出模型載入失敗，把訊息貼給我。
2. **RF 封包錯位時效果會變差。** 10/16 曾發現 TX 韌體以 32 B 為單位接收 UART 資料，RF 封包邊界可能和 230 B 錯開。錯位時，每個 FEC 封包會跨兩個 RF 封包，掉一個 RF 封包就會毀掉兩個 FEC 封包。程式仍能正確運作，但在 3.9 km 時成功區塊約少三成。如果 RX 的「CRC 不符」次數很多，但封包成功率不低，就可能是錯位了，可以重新插拔 TX 板再試。
3. **YOLO 尚未加入。** 紀錄標頭中保留了模式欄位；Alert 標籤之後可以放在紀錄標頭或新增一種紀錄類型。
4. **Qt 介面（Qt_RX_H265）還沒有改成 v4.1 的格式**，目前請使用 `RX_H265_FEC.py`。
5. 顯示是固定 29.97 Hz（和模擬相同），不是 v4.0.1 的「依收到的速度動態調整」。如果 Real-ESRGAN 一張超過約 33 ms，實際顯示 FPS 會被它限制住，可以看終端機印出的 SR 時間。
6. AES 金鑰沿用 v4.0.x，正式使用時請更換。
