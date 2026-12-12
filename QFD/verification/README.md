# QFD / Q–F–G–PSR 驗證程式與資料說明

本目錄整理了 `QFD/` 所有理論推導、實測序列回放、跨模式展開驗證與圖表繪製腳本，並統一改為相對於專案根目錄的路徑，可直接在任何機器或工作目錄重現所有數據與圖表。

## 1. 目錄結構

```text
QFD/verification/
├── README.md                    # 本說明文件
├── run_all.py                   # 一鍵執行完整數值驗證與 5 張核心圖表重建
├── verify_qfpsr.py              # Step 1：SSIM-to-MSE RD 擬合 + 19 組實錄序列 FEC 回放驗證
├── verify_expanded_qfpsr.py     # Step 2：四項對數可分離主方程式 (G, F, Q, PSR) 與 1 fps 無巢狀化驗算
├── make_qfpsr_plots.py          # 繪製 Fig 1（跨資料集 SSIM-to-MSE 統一率失真證明）
├── make_expanded_plots.py       # 繪製 Fig 2–4（距離失效、G/F 顯式展開、57 點實證與工程設計律）
├── make_shannon_vs_mf.py        # 繪製 Fig 5（Shannon 高斯指數 vs. Mallat–Falzon 冪律對照）
├── data/
│   ├── encoding_summary.json           # test_footage.MP4 (320×180, GOP=1/2, CRF 18–50) 實測統計
│   ├── uav50_5fps_crf_sweep.json       # UAVdataset50 (480×270, 5 fps, GOP=3, CRF 20–46) 逐幀資料
│   ├── uav50_modes_qp.json             # UAVdataset50 Quality / Balanced / Performance 逐幀大小
│   ├── qfpsr_verification_results.json # Step 1 輸出之完整驗證快取
│   └── expanded_qfpsr_results.json     # Step 2 輸出之四項展開式與 1 fps 等價性驗算結果
└── legacy_qfd/                  # 早期「幾何距離 D → RSSI → PSR」初版 Q–F–D 驗證程式與試算資料
    ├── qfd_verify.py                   # 從 test_footage.MP4 萃取 H.265 GOP=1/2 數據
    ├── simulate_and_verify.py          # 11/29 三點場測與雙點對數距離留一驗證
    ├── make_plots.py                   # 產生舊版 fig1_qk_fit ~ fig4_trace_timeline
    ├── frames_crf34_gop*.csv           # 320×180 CRF=34 逐幀封包數與 SSIM 明細
    └── qfd_verification_results.json   # 初版 Q–F–D 留一驗證輸出
```

## 2. 執行方式

建議於專案根目錄（`EE_project/`）執行，確保 Python 環境已安裝 `numpy`、`scipy`、`matplotlib`：

```bash
# 執行完整驗證與圖表重建（依序執行 verify_qfpsr -> verify_expanded_qfpsr -> make_*_plots）
python QFD/verification/run_all.py

# 僅重新計算數值（不覆寫圖表）
python QFD/verification/run_all.py --skip-plots

# 僅從 data/*.json 重建圖表
python QFD/verification/run_all.py --plots-only
```

若系統系統預設寫入 `~/.config/matplotlib` 受權限限制，可加上 `MPLCONFIGDIR=/tmp/mpl`。

## 3. 腳本與報告圖表對應

| 腳本 | 主要輸入 | 主要輸出 | 對應報告章節／圖表 |
| :--- | :--- | :--- | :--- |
| `verify_qfpsr.py` | `data/encoding_summary.json`、`data/uav50_*.json`、`results/test_*/trace_r1_s0_113pps.txt` | `data/qfpsr_verification_results.json` | 統一 SSIM-to-MSE RD、19 組海岸實錄統計 |
| `verify_expanded_qfpsr.py` | `data/qfpsr_verification_results.json` | `data/expanded_qfpsr_results.json` | $1\text{ fps}$ 基準 $c_{0,I}=1.9443$、表 4-2 零重擬合 ($0.104\text{ fps}$)、57 點 ($R^2=0.9902$) |
| `make_qfpsr_plots.py` | `data/qfpsr_verification_results.json` | `../figures/fig1_ssim_mse_rd_proof.png` | `QFD_Verification_Report` 圖 1 / 報告書圖 6-3 |
| `make_expanded_plots.py` | `data/qfpsr_verification_results.json`、`data/expanded_qfpsr_results.json` | `../figures/fig2_why_psr_replaces_d.png`、`fig3_qfpsr_19traces_proof.png`、`fig4_qfpsr_operating_manifold.png` | `QFD_Verification_Report` 圖 2–4 / 報告書圖 6-10～6-12 |
| `make_shannon_vs_mf.py` | `data/qfpsr_verification_results.json`、`data/expanded_qfpsr_results.json` | `../figures/fig5_shannon_vs_mallat_falzon.png` | `Shannon_vs_Mallat_Falzon` 圖 1 |

> 註：`QFD/figures/fig6_qf_slice_verify.png`（$Q$–$F$ 切片檢驗圖）則由 [compression_test/scripts/verify_qf_slice_curves.py](../../compression_test/scripts/verify_qf_slice_curves.py) 產生。
