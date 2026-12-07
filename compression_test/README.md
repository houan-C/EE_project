# UAVdataset50 Compression, TX-Saturating FEC & Theoretical QFD Benchmark (`compression_test`)

This directory stores the scripts, numerical results, generated figures, verified engineering conclusions, and open **"To Be Decided" (TBD)** items for reworking [report/專題報告書_v2.tex](../report/%E5%B0%88%E9%A1%8C%E5%A0%B1%E5%91%8A%E6%9B%B8_v2.tex).

---

## Directory Contents

### Scripts (`scripts/`, run from repository root)
- [calibrate_codecs.py](scripts/calibrate_codecs.py): Fixed-preset calibration on 5 clips (`UAVdataset50/01, 10, 20, 30, 40.mp4`) at `480×270` (`1/4` of `1920×1080`).
- [bench_uav50.py](scripts/bench_uav50.py): Full 50-video benchmark (`29,999` frames, stripped container headers) for **Table 4-1** (6 codecs) and initial fixed-CRF GOP sweep.
- [run_matched_uav50_and_fec.py](scripts/run_matched_uav50_and_fec.py): Per-GOP Y-SSIM-matched (`Y-SSIM ≈ 0.821`) benchmark for both `30 fps` (`r=0`) and `5 fps` source intervals (`200 ms` step), plus paced `5 fps` **TX-Saturating RS FEC (`113 pkts/s`, `RIFE 6× → 30 fps`)** evaluation and **Theoretical QFD** distance–RSSI–PSR mapping.
- [gen_uav50_modes_and_visual.py](scripts/gen_uav50_modes_and_visual.py): Encodes `UAVdataset50` under `GOP=2` High-Smoothness (`CRF=36.0`) vs. High-Quality (`CRF=31.3`) modes and renders visual comparison strips.
- [analyze_19traces_and_fec_opt.py](scripts/analyze_19traces_and_fec_opt.py): Analyzes consecutive packet loss length `L` across all **19 field recordings** (`11/29` Ruifang `3` traces + `12/06` `16` traces across `2.6–12.3 km`), builds the **constant-`L` (`4.31`) + `(PSR, r)` FEC optimization** lookup landscape, and evaluates `r_opt` vs. `r_sat` (`50.2 pkts/GOP`) on all 19 real traces.
- [plot_uav50_results.py](scripts/plot_uav50_results.py), [plot_matched_and_fec.py](scripts/plot_matched_and_fec.py), & [plot_19traces_and_fec_opt.py](scripts/plot_19traces_and_fec_opt.py): Generate all figures in `figures/` and `../report/images/`.

### Results (`results/`)
- [uav50_bench_results.json](results/uav50_bench_results.json): Table 4-1 (`UAVdataset50`, 6 codecs) and fixed `CRF=32` baseline GOP sweep.
- [uav50_matched_and_fec_results.json](results/uav50_matched_and_fec_results.json): Per-GOP SSIM-matched `30 fps` (`r=0`) sweep, calibrated `5 fps` (`Y-SSIM ≈ 0.821`) **TX-Saturating FEC** benchmark, and theoretical QFD adaptive GOP curve.
- [uav50_gop1_crf26_eval.json](results/uav50_gop1_crf26_eval.json): Supplemental `H.265 (GOP=1, CRF=26)` evaluation.
- [uav50_gop2_crf36_smooth.json](results/uav50_gop2_crf36_smooth.json): `UAVdataset50` `H.265 (GOP=2, CRF=36)` High-Smoothness baseline (`avg=1,497.5 B`, `I=2,944.0 B`, `P=50.9 B`, `Y-SSIM=0.7346`).
- [uav50_19traces_and_fec_opt.json](results/uav50_19traces_and_fec_opt.json): Burst-loss `L` statistics across 19 field traces (`PSR < 98%` degraded median `L = 4.31`, mean `4.63`; `PSR ≥ 98%` plateau mean `1.37`), `(PSR, L=4.31)` FEC optimization landscape, and real-trace `r_opt` vs. `r_sat = 50.2` comparison.
- [uav50_raw_cache.json](results/uav50_raw_cache.json) & [uav50_matched_raw_cache.json](results/uav50_matched_raw_cache.json): Per-video cached frame sizes & Y-SSIMs across all 50 videos (`30 fps` and `5 fps`).

### Figures (`figures/` and mirrored to `../report/images/`)
- [uav50_table41_mdu.png](figures/uav50_table41_mdu.png): Table 4-1 single-frame bytes vs. Minimum Decodable Unit (`最小獨立解碼單元資料量`, MDU).
- [uav50_matched_gop_nofec.png](figures/uav50_matched_gop_nofec.png): SSIM-matched (`Y-SSIM ≈ 0.820`) `30 fps` `H.265` without FEC (`r=0`) across PSR `50%–100%` and `11/29` traces.
- [uav50_5fps_tx_saturation_fec.png](figures/uav50_5fps_tx_saturation_fec.png): Verification of near-field TX headroom, `5 fps` TX-saturating RS FEC + `RIFE 6× (→ 30 fps)`, Gilbert ($L=4.21$) curves, and GOP block freeze latency.
- [uav50_qfd_theoretical_adaptive_gop.png](figures/uav50_qfd_theoretical_adaptive_gop.png): **Purely Theoretical** QFD Distance/RSSI/PSR model and resulting adaptive H.265 GOP switching envelope.
- [uav50_modes_visual.png](figures/uav50_modes_visual.png): Visual quality comparison (`Original` vs. `GOP=2 CRF=31.3 Quality` vs. `GOP=2 CRF=36.0 Smoothness`) on `UAVdataset50` (Section 4.2).
- [uav50_19traces_env_L.png](figures/uav50_19traces_env_L.png): Site/environment PSR divergence (`11/29` vs. `12/06`, `19` runs) and consecutive packet-loss burst length `L` distribution (`L = 4.31` degraded median) (Section 6.5.1–6.5.2).
- [uav50_fec_psr_l_and_rsat.png](figures/uav50_fec_psr_l_and_rsat.png): Constant-`L=4.31` `(PSR, r)` optimization landscape + `19`-trace `r_opt` vs. `r_sat` verification (`5 fps GOP=5 + RIFE 6×`) (Section 6.5.3–6.5.4).
- *(Earlier un-matched CRF=32 baseline plots archived in `figures/`: [uav50_gop_sweep_curves.png](figures/uav50_gop_sweep_curves.png), [uav50_1129_traces_gop.png](figures/uav50_1129_traces_gop.png)).*

---

## Key Quantitative Findings (`UAVdataset50`, `480×270`, Stripped Headers)

### 1. Table 4-1 Codec Comparison (`Y-SSIM ≈ 0.822`)
| Codec Configuration | Avg Frame Size | Min Decodable Unit (MDU) | Avg Y-SSIM | Key Takeaway |
| --- | ---: | ---: | ---: | --- |
| `WebP (Q=15)` | 6,251.6 B | 6,251.6 B | 0.8203 | Intra-only baseline |
| `AVIF (Q=34)` | 5,262.0 B | 5,262.0 B | 0.8236 | Best pure intra still-image compression |
| `AV1 (GOP=30, CRF=55)` | 998.4 B | 29,960.5 B | 0.8225 | 30-frame MDU fragility under packet loss |
| `CustomDiffAVIF (GOP=30, Q=34)` *(same-Q)* | 5,111.3 B | 5,565.9 B | 0.8178 | **91.8% resets**; `-2.9%` vs. `AVIF Q=34` at identical `Q`, but loses SSIM (`0.8178 < 0.8236`) due to mask/warp distortion |
| `CustomDiffAVIF (GOP=30, Q=35)` *(SSIM-matched)* | 5,610.2 B | 6,097.9 B | 0.8280 | **92.0% full resets**; low MDU beats `AV1` (`29,960.5 B`), but higher `Q` to recover SSIM loses to intra `AVIF` (`5,262.0 B`) |
| `H.265 (GOP=1, CRF=26)` | 6,157.5 B | 6,157.5 B | 0.8215 | Intra-only H.265 |
| `H.265 (GOP=30, CRF=32)` | **800.9 B** | 24,023.1 B | 0.8206 | **7.0× smaller** than CustomDiffAVIF; large 30-frame MDU motivates FEC + GOP adaptation |

### 2. Quality-Matched `30 fps` H.265 Sweep (`r=0` No FEC, `113 pkts/s`)
| GOP | Matched CRF | Avg Size (Bytes) | Avg Pkts | MDU (Bytes) | Y-SSIM | TX Cap (fps) | 0.86 km FPS | 1.5 km FPS | 3.9 km FPS |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 26.0 | 6,157.5 | 28.42 | 6,157.5 | 0.8215 | 3.98 | 3.88 | 3.25 | 0.46 |
| 2 | 31.3 | 3,249.2 | 15.33 | 6,498.1 | 0.8170 | 7.37 | 7.19 | 5.97 | 0.83 |
| 3 | 31.9 | 2,399.3 | 11.49 | 7,197.3 | 0.8190 | 9.83 | 9.56 | 7.86 | 1.02 |
| 5 | 32.0 | 1,724.9 | 8.44 | 8,623.8 | 0.8225 | 13.38 | 12.97 | 10.47 | 1.22 |
| 10 | 32.5 | 1,111.3 | 5.67 | 11,111.9 | 0.8190 | 19.92 | 19.16 | 15.07 | 1.54 |
| 30 | 32.0 | 800.9 | 4.28 | 24,023.1 | 0.8206 | 26.43 | 24.68 | 17.38 | 1.10 |

- Confirms that in `30 fps` mode, near-field FPS (`0.86 km`) is capped strictly by the **`113 pkts/s` TX rate** (`3.88–24.68 fps < 30 fps`), not by unstable wireless links.

### 3. Verified `5 fps TX + RIFE 6× (→ 30 fps)` & TX-Saturating RS FEC Strategy (`Y-SSIM ≈ 0.821`)
Because `libx265` CRF also scales with `-r 5` (`200 ms` delta), CRFs were re-calibrated for `5 fps` source intervals to hold `Y-SSIM ≈ 0.821`:

| GOP | `5 fps` CRF | `5 fps` Y-SSIM | Packed Data Rate (pps) | Spare Capacity vs `113 pps` | Saturating FEC Overhead | `0.86 km` TX→RIFE (Surv) | `1.5 km` TX→RIFE (Surv) | `3.9 km` TX→RIFE (vs `r=0`) | Block Win / `0.86 km` Max Freeze |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32.3 | 0.8199 | **141.0** *(>113)* | -28.0 pps | 5.7% | 4.02 → 24.1 (98.4%) | 3.47 → 20.8 (85.0%) | 0.94 → 5.7 *(vs 0.53)* | 0.2s / 1.24s |
| **2** | 35.9 | 0.8227 | **94.6** *(per-frm 95.8)* | **+17.2 pps** | **22.9%** | 4.64 → **27.8** (98.9%) | 4.14 → 24.8 (88.2%) | 1.99 → 11.9 *(vs 0.49)* | **0.4s / 1.27s** |
| **3** | 36.0 | 0.8194 | **74.6** *(per-frm 77.3)* | **+35.7 pps** | **34.5%** | 4.84 → **29.0** (99.2%) | 4.39 → 26.3 (89.9%) | 2.42 → 14.5 *(vs 0.42)* | **0.6s / 1.56s** |
| **5** | 35.8 | 0.8215 | **63.2** *(per-frm 65.1)* | **+47.9 pps** | **44.3%** | 4.89 → **29.4** (99.2%) | 4.49 → 26.9 (91.0%) | 2.68 → 16.1 *(vs 0.27)* | 1.0s / 2.20s |
| **10** | 35.5 | 0.8222 | **54.5** *(per-frm 56.7)* | **+56.3 pps** | **51.9%** | 4.93 → **29.6** (100%) | 4.67 → **28.0** (94.6%) | **3.12 → 18.7** *(vs 0.14)* | 2.0s / 4.00s |
| 30 | 35.1 | 0.8228 | **49.4** *(per-frm 52.5)* | **+60.5 pps** | 56.3% | 4.80 → 28.8 (100%) | 4.40 → 26.4 (91.7%) | 2.69 → 16.1 *(vs 0.01)* | **6.0s / 12.00s** |

**Verified Takeaways:**
1. At `target_fps = 5 fps`, **every inter-frame GOP (`2, 3, 5, 10, 30`) uses strictly less than `113 pkts/s`**, confirming spare TX bandwidth exists and can be saturated with RS FEC without sacrificing near-field FPS (`27.8–29.6 RIFE fps` at `0.86 km`).
2. Only `GOP=1` (`141.0 pps`) still overflows `113 pkts/s` at matched `SSIM = 0.82`.
3. `GOP=30` (`678` pkts per 6s window) exceeds the `GF(2^8)` RS `255`-packet codeword ceiling (`v4.1` 1-byte `idx/k/r`), forcing 3 sub-blocks and causing **both lower throughput and a 12s near-field max freeze** compared to `GOP=10`.

---

## Resolved Engineering Decisions vs. Open Items (TBD)

### Decided
1. **Per-GOP (and per-FPS) CRF Normalization:** Calibrated distinct CRFs for every GOP so all comparisons hold `Y-SSIM ≈ 0.821`.
2. **TX-Saturating FEC at `5 fps` TX + `RIFE 6× (→ 30 fps)`:** Verified spare near-field capacity (`17–61 pps`) and saturated all remaining slots up to `113 pkts/s` with RS parity.
3. **Modified AVIF (`CustomDiffAVIF`) Conclusion:** Retains lower MDU (`6,097.9 B`) than native `AV1 GOP=30` (`29,960.5 B`), but loses to all-intra `AVIF` (`5,262.0 B` vs. `5,610.2 B`) because it requires higher `Q` to compensate for motion-warping, SkyMask boundary losses, and `92.0%` full-frame resets across dynamic UAV flights.
4. **QFD Adaptive GOP Framing — Purely Theoretical:** Treated strictly as a theoretical model mapping `RSSI → Distance → PSR` (using QFD's piecewise-linear knee-point equations, `D_knee ≈ 1,265 m` at `RSSI_knee = -55.4 dBm`, without claiming experimental verification of continuous RSSI-distance accuracy; experimental theory-vs-reality validation left for future work).

5. **Distance-Decoupled `(PSR, L=4.31)` Analysis & One-Way Constant `r_sat ≈ 50` Strategy (Sections 6.5.1–6.5.5):**
   - Across `19` daytime coastal field runs (`11/29` Ruifang Coast `0.86–3.9 km` + `12/06` Fulong Coast `2.6–12.3 km`, clock-offset timestamps omitted from day/night comparison), PSR is non-proportional to distance across different sites/times (`4.9 km` at `99.32%`, `12.3 km #2` at `94.31%` vs. `8.5 km #4` at `45.43%`).
   - Mean burst loss length in degraded runs (`PSR < 98%`, `n=10`) converges around **`median L = 4.31` (`mean = 4.63`)**, while `PSR ≥ 98%` runs (`n=9`) average **`L = 1.37`**.
   - **One-way transmission constraint:** Because the UAV TX has no RX feedback channel (and cannot reliably infer PSR from distance), a real-time per-PSR `r` lookup table is infeasible. Instead, given acceptable `5 fps GOP=5` quality (`CRF=35.8`, `Y-SSIM=0.8215`), TX adopts a **single constant saturating redundancy `r_sat = 113 - 63.2 ≈ 50 pkts/GOP`**.
   - Across all 19 real traces, constant `r_sat ≈ 50` preserves near-field throughput (`28.1–29.4 RIFE fps` at `0.86–4.9 km`), delivers **`+0.6 to +21.3 RIFE fps`** (`1.0× to 77.0×`) gain over `r = 0`, and stays within **`0.2–2.0 RIFE fps`** of the theoretical oracle `r_opt` bound without needing RX feedback.

### Completed Milestones
- Standardized Sections `4.1`–`4.4`, `6.1`–`6.3`, and `6.5.1`–`6.5.5` in [report/專題報告書_v2.tex](../report/%E5%B0%88%E9%A1%8C%E5%A0%B1%E5%91%8A%E6%9B%B8_v2.tex) onto `UAVdataset50` (`480×270`), updated `12/06` site to Fulong Coast (`福隆海岸`) without inaccurate day/night labels, simplified Table `6-12` around constant `r_sat ≈ 50` FEC frame-rate boosts, unified `923 MHz` carrier frequency references, and recompiled [report/專題報告書_v2.pdf](../report/%E5%B0%88%E9%A1%8C%E5%A0%B1%E5%91%8A%E6%9B%B8_v2.pdf).
