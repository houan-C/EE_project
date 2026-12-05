# ai_trt：用 4060 跑 RIFE 與 Real-ESRGAN（TensorRT）

最終優化組（FEC + RIFE + Real-ESRGAN）需要的 AI 推論在這裡用 GPU 做，其餘（傳輸模擬、渲染影片、算 SSIM / FPS）由 `render_video.py` 處理。

## 執行步驟（Windows）

1. 打開「跑 RX 程式（`Qt_RX_H265/rx_bridge_h265.py`）的那個 Python 環境」的終端機。
   先確認：`python -c "import tensorrt, torch; print(tensorrt.__version__, torch.cuda.is_available())"` 要印出版本與 `True`。
2. 進到這個資料夾：

   ```
   cd /d D:\EE_project\fec_field\ai_trt
   ```

3. 把 ONNX 轉成 TensorRT engine（只要做一次，約幾分鐘）：

   ```
   python build_engines.py
   ```

4. 跑推論（fly_2：RIFE 844 對、Real-ESRGAN 1520 張）：

   ```
   python run_ai.py --video fly_2
   ```

   - 一開始會先拿 GPU 結果和 CPU（ONNX FP32）算的參考答案比 PSNR；Real-ESRGAN < 40 dB 或 RIFE < 35 dB 會自動停下來。這時改用 FP32：`python build_engines.py --fp32`，再重跑第 4 步。
   - 結果存在 `..\render_work\fly_2\sr_cache_gpu\`；中斷後重跑會從沒做完的地方接著做。
   - 完成後會寫 `..\render_work\fly_2\ai_done.json`。

如果 TensorRT 有問題、但有裝 onnxruntime-gpu，可以改用：`python run_ai.py --video fly_2 --backend ort-cuda`。

## 檔案

| 檔案 | 用途 |
| --- | --- |
| `make_ai_jobs.py` | 從傳輸模擬結果列出要做 AI 的畫面，並產生 CPU 參考答案（已經跑過） |
| `build_engines.py` | ONNX → TensorRT engine，輸出到 `engines\`（不會動到 `models\`、`RX_release\` 原本的檔案） |
| `run_ai.py` | GPU 推論，輸出 PNG |

## 和 RX 程式的差異

前後處理照 `rx_bridge_h265.py`（RGB/255、RIFE timestep 0.5、取輸出 `2787`）。唯一的差別是：RX 把畫面拉成 320x240（4:3）再丟模型，這裡的測試影片是 16:9（320x180），所以改成「下方補邊到模型尺寸，輸出再裁掉」，畫面不會被拉伸。
