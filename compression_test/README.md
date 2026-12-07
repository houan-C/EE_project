# UAVdataset50 Compression & GOP/Packet-Loss Benchmark (`compression_test`)

This folder archives the benchmark scripts, numerical results, generated figures, resolved methodology choices, and open **"To Be Decided" (TBD)** strategy questions for reworking the image coding and channel/GOP sections of [report/專題報告書_v2.tex](../report/%E5%B0%88%E9%A1%8C%E5%A0%B1%E5%91%8A%E6%9B%B8_v2.tex).

---

## Directory Contents

### Scripts (`scripts/`, run from repository root)
- [calibrate_codecs.py](scripts/calibrate_codecs.py): Global codec parameter calibration on 5 representative clips (`UAVdataset50/01, 10, 20, 30, 40.mp4`) at `480×270` (`1/4` of `1920×1080`), targeting `H.265 CRF=32` average Y-SSIM.
- [bench_uav50.py](scripts/bench_uav50.py): Full 50-video benchmark (`UAVdataset50/*.mp4`, `29,999` frames total at `480×270`) for **Table 4-1** (6 codecs) and **Section 6.3** (`H.265 GOP ∈ {1, 2, 3, 5, 10, 30}` across PSR `50%–100%` i.i.d. $L=1$, Gilbert burst $L=4.21$, and the three `11/29` Ruifang field traces `0.86 km`, `1.5 km`, `3.9 km` with no FEC `r=0`). Supports caching via `report/uav50_raw_cache.json`.
- [plot_uav50_results.py](scripts/plot_uav50_results.py): Generates the 3 summary charts in `figures/` (and `report/images/`).

### Results (`results/`)
- [uav50_bench_results.json](results/uav50_bench_results.json): Aggregated Table 4-1 metrics and Section 6.3 GOP sweep (`CRF=32`) survival rates / effective FPS.
- [uav50_gop1_crf26_eval.json](results/uav50_gop1_crf26_eval.json): Supplemental Section 6.3 evaluation for quality-matched `H.265 (GOP=1, CRF=26)` (`Y-SSIM = 0.8215`), computed directly from cached frame sizes.
- [uav50_raw_cache.json](results/uav50_raw_cache.json): Per-video raw frame sizes (stripped container headers) and mean Y-SSIMs across all 50 videos for fast offline re-evaluation of FEC or alternative CRF/FPS policies.

### Figures (`figures/`)
- [uav50_table41_mdu.png](figures/uav50_table41_mdu.png): Table 4-1 comparison of average single-frame payload bytes vs. Minimum Decodable Unit (最小獨立解碼單元資料量, MDU) bytes across the 6 codecs.
- [uav50_gop_sweep_curves.png](figures/uav50_gop_sweep_curves.png): Survival rate (%) and Effective Decodable FPS vs. PSR (`50%–100%`) under i.i.d. ($L=1$) and Gilbert ($L=4.21$) without FEC (`r=0`) at `H.265 CRF=32`.
- [uav50_1129_traces_gop.png](figures/uav50_1129_traces_gop.png): Replay across the `11/29` Ruifang traces (`0.86 km`, `1.5 km`, `3.9 km`) without FEC (`r=0`).

---

## Experimental Setup Summary

- **Dataset:** `UAVdataset50` (`50` videos, `29,999` frames total, `30 fps`, downscaled `1/4` from `1920×1080` to `480×270`).
- **Header Stripping:** Reconstructible fixed container headers/metadata removed to measure pure codec bitstream + minimal framing overhead:
  - `WebP`: stripped 20 B RIFF/VP8 header (`PIL Q=15`).
  - `AVIF`: extracted raw `mdat` AV1 OBU payload (`PIL Q=34, speed=10`).
  - `AV1 Native`: `libaom-av1 -usage realtime -cpu-used 8 -lag-in-frames 0 -crf 55 -g 30 -keyint_min 30 -f ivf`, measured via `ffprobe` packet sizes (`GOP=30`).
  - `CustomDiffAVIF`: GMC + SkyMask (`GOP=30, Q=35, >75% area full-reset threshold`), stripped ISOBMFF box + `6 B` `(dx, dy, cx, cy)` patch metadata on P-patches (`0 B` on full frames).
  - `H.265`: `libx265 -preset ultrafast -tune zerolatency` with `scenecut=0:bframes=0:info=0:repeat-headers=0` to `.mp4`, measured via `ffprobe` elementary packet sizes.
- **Channel & Packetization Parameters:** `222 B/pkt` payload + `40 B` AES/frame header, `113 pkts/s` link rate (`TX_fps_cap = min(30, 113 / avg_pkts)`), `r = 0` (no FEC).
- **`11/29` Field Traces (`16,950` slots each at `113 pps`):**
  - `0.86 km`: `PSR = 99.92%`, `bursts = 14`, `L = 1.00`
  - `1.5 km`: `PSR = 93.50%`, `bursts = 140`, `L = 7.86`
  - `3.9 km`: `PSR = 58.01%`, `bursts = 1,692`, `L = 4.21`

---

## Observed Results

### Table 4-1 (`UAVdataset50`, `480×270`, matched `Y-SSIM ≈ 0.822`)

| Codec Configuration | Avg Frame Size | Min Decodable Unit (MDU) | Avg Y-SSIM | Notes |
| --- | ---: | ---: | ---: | --- |
| `WebP (Q=15)` | 6,251.6 B | 6,251.6 B | 0.8203 | Intra-only |
| `AVIF (Q=34)` | 5,262.0 B | 5,262.0 B | 0.8236 | Intra-only |
| `AV1 (GOP=30, CRF=55)` | 998.4 B | 29,960.5 B | 0.8225 | 30-frame MDU |
| `CustomDiffAVIF (GOP=30, Q=35)` | 5,610.2 B | 6,097.9 B | 0.8280 | **92.0% full-frame resets** |
| `H.265 (GOP=1, CRF=26)` | 6,157.5 B | 6,157.5 B | 0.8215 | Intra-only |
| `H.265 (GOP=30, CRF=32)` | **800.9 B** | 24,023.1 B | 0.8206 | Smallest per-frame; 30-frame MDU |

### Section 6.3 GOP Sweep (`H.265`, `480×270`, `r=0` without FEC)

| GOP | CRF | Avg Frame Size | Avg Pkts/Frame | MDU Size | Y-SSIM | TX Cap (fps) | i.i.d. 80% FPS | Gilbert $L=4.21$ 80% FPS | 0.86 km FPS (Surv) | 1.5 km FPS (Surv) | 3.9 km FPS (Surv) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 32 | 2,290.2 B | 10.98 | 2,290.2 B | **0.7116** | 10.29 | 1.16 | 4.59 | 10.20 (99.1%) | 9.11 (88.5%) | 2.32 (22.6%) |
| **1** | **26** | 6,157.5 B | 28.42 | 6,157.5 B | **0.8215** | 3.98 | 0.04 | 0.72 | 3.88 (97.7%) | 3.25 (81.6%) | 0.46 (11.6%) |
| 2 | 32 | 2,923.9 B | 13.87 | 5,847.5 B | 0.8062 | 8.15 | 0.12 | 1.60 | 7.97 (97.8%) | 6.69 (82.1%) | 0.99 (12.2%) |
| 3 | 32 | 2,365.9 B | 11.34 | 7,097.5 B | 0.8176 | 9.96 | 0.08 | 1.51 | 9.70 (97.3%) | 7.98 (80.1%) | 1.04 (10.5%) |
| 5 | 32 | 1,724.9 B | 8.44 | 8,623.8 B | 0.8225 | 13.38 | 0.06 | 1.60 | 12.97 (96.9%) | 10.47 (78.2%) | 1.22 (9.2%) |
| 10 | 32 | 1,219.6 B | 6.17 | 12,194.3 B | 0.8267 | 18.33 | 0.04 | 1.45 | 17.59 (96.0%) | 13.66 (74.5%) | 1.30 (7.1%) |
| 30 | 32 | 800.9 B | 4.28 | 24,023.1 B | 0.8206 | 26.43 | 0.02 | 0.92 | 24.68 (93.4%) | 17.38 (65.8%) | 1.10 (4.2%) |

---

## Decisions Made vs. To Be Decided (TBD)

### Decided
1. **Replace `fly_1/fly_2/fly_4` with `UAVdataset50` (`480×270`)** across Table 4-1 and Section 6.3; strip container headers for fair codec payload comparison.
2. **Condense `Custom Differential AVIF` (Section 4.3)** into a concise engineering summary explaining why 2D GMC + SkyMask failed (`92.0%` full-frame resets, `5,610.2 B` > plain `AVIF` `5,262.0 B`, vs. `H.265 GOP=30` `800.9 B`).
3. **Per-GOP CRF normalization for similar SSIM:** Confirmed by user (`yes, gop1 and gop2 can use different crf to achieve similar ssim`). Fixed `CRF=32` caused `GOP=1` (`SSIM=0.7116`) to drop far below `GOP=5..30` (`0.821–0.827`) and `GOP=2` (`0.8062`) to lag slightly. Using matched CRF per GOP makes the GOP comparison quality-fair.

### To Be Decided (Before Editing `report/專題報告書_v2.tex`)
1. **Exact Per-GOP CRF Values for Section 6.3 Quality Normalization:**
   - Calibrate `CRF` independently for each `GOP ∈ {1, 2, 3, 5, 10, 30}` targeting `Y-SSIM ≈ 0.821` (matching `H.265 GOP=30 CRF=32`), expected roughly:
     - `GOP=1`: `CRF=26` (`SSIM=0.8215` already verified)
     - `GOP=2`: `CRF≈30` or `31` (since `CRF=32` gave `0.8062`)
     - `GOP=3`: `CRF≈31` or `32` (since `CRF=32` gave `0.8176`)
     - `GOP=5, 10, 30`: `CRF=32` (`0.8206–0.8267`), or fine-tuned if needed.
   - Re-run GOP sweep once CRFs are finalized and regenerate `uav50_gop_sweep_curves.png` and `uav50_1129_traces_gop.png`.
2. **Role of FEC (`r > 0`) vs. No-FEC (`r = 0`) in Section 6.3:**
   - At `480×270` without FEC (`r=0`), packet-per-frame count is `~4.3–28.4 pkts/frame`, so under `3.9 km` (`58.01%`) survival drops to `4.2%–12.2%` (`~0.46–1.30 fps`) and under `PSR=80%` i.i.d. survival is `<0.15 fps`.
   - **Decision needed:** Should Section 6.3 (a) show *only* `r=0` as the baseline establishing why small MDU alone isn't enough without FEC, or (b) add a comparison subplot with optimal FEC (`r <= 15`) showing where GOP=2 / GOP=3 / GOP=5 peak once parity shields short MDUs?
3. **Target Operating GOP & Frame-Rate Policy in the Final Report:**
   - At `480×270` & `30 fps` source, `GOP=2` at matched SSIM (~`CRF=30–31`) uses `>14 pkts/frame`, saturating `113 pkts/s` at `<8 fps`, whereas `GOP=10–30` reach `17.4–24.7 fps` at `0.86–1.5 km`.
   - **Decision needed:** Should the report keep recommending fixed `GOP=2` (now coupled with `6 fps` TX sub-sampling + RX STVSR so `6 fps × ~14–16 pkts = 84–96 pkts/s` fits inside `113 pkts/s` with headroom for FEC!), or recommend adaptive / `GOP=5–10` when FEC headroom is tight?
4. **Final Text Rewrite Scope in `report/專題報告書_v2.tex`:**
   - Update Section 4.1 (`tab:codec_evolution`, removing Effective FPS, adding MDU bytes + `uav50_table41_mdu.png`), condense Section 4.3, and replace Section 6.3 (`fly_1/2/4` Sky Mask) with the finalized `UAVdataset50` GOP/PSR/Gilbert/trace study.
