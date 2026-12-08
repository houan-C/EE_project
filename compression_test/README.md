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
- [bench_iso_bw_and_fec_g3.py](scripts/bench_iso_bw_and_fec_g3.py) & [solve_int_crf_modes.py](scripts/solve_int_crf_modes.py): Solves the iso-bandwidth `(CRF, TX_FPS)` curve (`~74.6 pps` payload = `66.1%` of `113 pps`) at **Unified `GOP=3`** across `UAVdataset50` (`480×270`), establishing integer-CRF presets **Quality (`CRF 34`, `2.45→14.7 fps`, `SSIM 0.8679`)**, **Balanced (`CRF 36`, `5.00→30.0 fps`, `SSIM 0.8194`)**, and **Performance (`CRF 38`, `9.80→58.8 fps`, `SSIM 0.7632`)**, plus `GOP=3` constant-`L=4.31` landscape & 19-trace FEC evaluation.
- [plot_g3_isobw_and_fec.py](scripts/plot_g3_isobw_and_fec.py): Plots iso-bandwidth `(CRF, FPS)` curve, 3-mode integer-CRF visual strips, and `GOP=3` constant saturating `r_sat ≈ 24` (`34.5%`) FEC boost across all 19 traces (`11/29` Ruifang Coast + `12/06` Fulong Coast).
- [../STVSR/setup_trt_480x270.py](../STVSR/setup_trt_480x270.py) & [../STVSR/benchmark_480x270.py](../STVSR/benchmark_480x270.py): Builds `480×270 → 1920×1080` (`512×320` & `1920×1088` RIFE) TensorRT FP16 engines on RTX 2060 and benchmarks `K=1..5` timing & quality across `UAVdataset50`.

### Results (`results/`)
- [uav50_bench_results.json](results/uav50_bench_results.json): Table 4-1 (`UAVdataset50`, 6 codecs) and fixed `CRF=32` baseline GOP sweep.
- [uav50_matched_and_fec_results.json](results/uav50_matched_and_fec_results.json): Per-GOP SSIM-matched `30 fps` (`r=0`) sweep, calibrated `5 fps` (`Y-SSIM ≈ 0.821`) **TX-Saturating FEC** benchmark, and theoretical QFD adaptive GOP curve.
- [uav50_gop1_crf26_eval.json](results/uav50_gop1_crf26_eval.json): Supplemental `H.265 (GOP=1, CRF=26)` evaluation.
- [uav50_gop2_crf36_smooth.json](results/uav50_gop2_crf36_smooth.json): `UAVdataset50` `H.265 (GOP=2, CRF=36)` High-Smoothness baseline (`avg=1,497.5 B`, `I=2,944.0 B`, `P=50.9 B`, `Y-SSIM=0.7346`).
- [uav50_19traces_and_fec_opt.json](results/uav50_19traces_and_fec_opt.json): Burst-loss `L` statistics across 19 field traces (`PSR < 98%` degraded median `L = 4.31`, mean `4.63`; `PSR ≥ 98%` plateau mean `1.37`), `(PSR, L=4.31)` FEC optimization landscape, and real-trace `r_opt` vs. `r_sat = 50.2` comparison.
- [uav50_g3_isobw_and_fec.json](results/uav50_g3_isobw_and_fec.json): Unified `GOP=3` iso-bandwidth `(CRF, FPS)` curve (`2.0–10.0 fps`), `Quality / Balanced / Performance` stats, and 19-trace `r_sat ≈ 24` (`34.5%`) FEC simulation results.
- [stvsr_480x270_benchmarks.json](results/stvsr_480x270_benchmarks.json): RTX 2060 TensorRT FP16 `480×270 → 1920×1080` Real-ESRGAN, RIFE `K=1..5`, `5→30 fps` E2E (`77.92 ms/keyframe` Hybrid = `2.57×` real-time), and 5-clip holdout quality metrics.
- [uav50_raw_cache.json](results/uav50_raw_cache.json) & [uav50_matched_raw_cache.json](results/uav50_matched_raw_cache.json): Per-video cached frame sizes & Y-SSIMs across all 50 videos (`30 fps` and `5 fps`).

### Figures (`figures/` and mirrored to `../report/images/`)
- [uav50_table41_mdu.png](figures/uav50_table41_mdu.png): Table 4-1 single-frame bytes vs. Minimum Decodable Unit (`最小獨立解碼單元資料量`, MDU).
- [uav50_matched_gop_nofec.png](figures/uav50_matched_gop_nofec.png): SSIM-matched (`Y-SSIM ≈ 0.820`) `30 fps` `H.265` without FEC (`r=0`) across PSR `50%–100%` and `11/29` traces.
- [uav50_5fps_tx_saturation_fec.png](figures/uav50_5fps_tx_saturation_fec.png): Verification of near-field TX headroom, `5 fps` TX-saturating RS FEC + `RIFE 6× (→ 30 fps)`, Gilbert ($L=4.21$) curves, and GOP block freeze latency.
- [uav50_qfd_theoretical_adaptive_gop.png](figures/uav50_qfd_theoretical_adaptive_gop.png): **Purely Theoretical** QFD Distance/RSSI/PSR model and resulting adaptive H.265 GOP switching envelope.
- [uav50_isobw_crf_fps.png](figures/uav50_isobw_crf_fps.png): Unified `GOP=3` iso-bandwidth integer `CRF (34/36/38) → FPS/SSIM` curve and `~66% / ~34%` bandwidth split across `Quality / Balanced / Performance` (Section 4.2).
- [uav50_modes_visual.png](figures/uav50_modes_visual.png): 4-column visual comparison (`Reference 480×270` vs. `Quality CRF 34` vs. `Balanced CRF 36` vs. `Performance CRF 38`) on `UAVdataset50` (Section 4.2).
- [uav50_19traces_env_L.png](figures/uav50_19traces_env_L.png): Site/environment PSR divergence (`11/29` Ruifang vs. `12/06` Fulong, `19` runs) and consecutive packet-loss burst length `L` distribution (`L = 4.31` degraded median) (Section 6.5.1–6.5.2).
- [uav50_fec_psr_l_and_rsat.png](figures/uav50_fec_psr_l_and_rsat.png): Constant-`L=4.31` `(PSR, r)` landscape + `19`-trace constant saturating FEC `r_sat ≈ 24` (`34.5%`) verification (`GOP=3 Balanced 5 fps + RIFE 6×`) (Section 6.5.3–6.5.4).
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
- Standardized the entire report ([專題報告書_v2.tex](../report/%E5%B0%88%E9%A1%8C%E5%A0%B1%E5%91%8A%E6%9B%B8_v2.tex) & [專題報告書_v2.pdf](../report/%E5%B0%88%E9%A1%8C%E5%A0%B1%E5%91%8A%E6%9B%B8_v2.pdf)) onto self-collected multi-terrain `UAVdataset50` at unified `480×270 → 1920×1080` (`1920×1080 / 4`), replaced `320×180` STVSR GPU benchmarks via live RTX 2060 runs, retired distance-based dynamic GOP switching in favor of fixed `GOP=3` across all distances, introduced integer-CRF iso-bandwidth `Quality (CRF 34, 2.45→14.7 fps)` / `Balanced (CRF 36, 5.00→30.0 fps)` / `Performance (CRF 38, 9.80→58.8 fps)` modes, restructured `AVIF Dynamic Diff` into Section `4.1.2` while Section `4.2` covers `H.265 GOP=3` optimization, replaced `image1.png` with vector TikZ `\sysarchdiagram` featuring grouped `Hybrid STVSR`, fixed Figure `5-1` Pipeline `(c)` arrows, and updated Section `6.5` onto `GOP=3, CRF=36, r_sat ≈ 24 (34.5%)`.
