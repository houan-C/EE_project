# 基於率失真理論之「畫質－幀率－群組－封包成功率 (Q–F–G–PSR)」可分離系統守恆方程式推導

本文件從 **Shannon 率失真理論** 與原創之 **SSIM-to-MSE 感知失真橋樑** 出發，將原 **Q–F–D（Quality–FPS–Distance）** 中不可跨域預測的幾何距離鏈路（<i>D</i> → RSSI → PSR）徹底重構為直接以通道狀態變數 **封包成功率（<i>p</i> ≡ PSR）** 為核心的極簡系統方程式。進一步地，我們將隱含的編碼封包項 <i>k</i>(<i>Q</i>, <i>G</i>) 與差分壓縮幀率效應 **完全顯式展開** 為結構相似性 <i>Q</i>、編碼群組長度 <i>G</i> 與幀率彈性指數 <i>δ</i><sub>G</sub>；於比例飽和 FEC 架構下取自然對數 ln 後，整個系統嚴格分離為四個彼此獨立的可加性物理項——**幀率項（<i>F</i><sub>eff</sub>）、群組架構項（<i>G</i>）、畫質編碼項（<i>Q</i>）與純通道衰減項（PSR）**，完全消除未知場域參數與黑盒函數。

---

## 1. 影像壓縮理論與 MSE–封包數轉換

將單幀基準畫面（All-Intra, <i>G</i> = 1）近似為高斯訊源或具稀疏變換係數之自然影像，探討傳輸單張幀內編碼畫面所需資料封包數 <i>k</i><sub>I</sub> 與均方誤差 <i>D</i><sub>mse</sub> 之解析關係。

### 1.1 理想高斯訊源率失真函數（分支 A）

對於變異數為 σ<sub>x</sub><sup>2</sup> 的無記憶高斯訊源，單位像素均方誤差不超過 <i>D</i><sub>mse</sub> 所需之最小位元率（bits/pixel）為：

$$
R(D_{\text{mse}}) = \frac{1}{2} \log_2 \left( \frac{\sigma_x^2}{D_{\text{mse}}} \right)
\quad \Longleftrightarrow \quad
D_{\text{mse}}(R) = \sigma_x^2 \exp\big(-2 \ln(2)\, R\big)
$$

設總解析度為 <i>P</i><sub>res</sub>、單封包有效視訊酬載 <i>B</i><sub>pay</sub> = 222 bytes、單幀加密封裝開銷 <i>B</i><sub>hdr</sub> = 40 bytes（對應固定開銷封包 <i>k</i><sub>0</sub> ≈ <i>B</i><sub>hdr</sub> / <i>B</i><sub>pay</sub> ≈ 0.18 加上標頭負擔），則單幀封包數 <i>k</i><sub>I</sub> = (<i>P</i><sub>res</sub> <i>R</i>) / (8 <i>B</i><sub>pay</sub>) + <i>k</i><sub>0</sub>。代回並定義編碼效率斜率 <i>β</i><sub>c</sub>，即得指數率失真律：

$$
\text{MSE}_{\text{Gauss}}(k_I) = \sigma_x^2 \exp\big(-\beta_c (k_I - k_0)\big)
$$

### 1.2 自然空拍影像之冪律率失真（分支 B，Mallat–Falzon）

真實空拍影像經 H.265 空間變換後，高頻係數呈重尾稀疏分佈而非單一高斯分佈。依 Mallat 與 Falzon 稀疏變換編碼率失真理論，在實務工作碼率區間中，均方誤差對幀內封包預算 <i>k</i><sub>I</sub> 遵守 **冪律率失真衰減**：

$$
\text{MSE}_{\text{Pow}}(k_I) = \kappa \cdot k_I^{-\alpha}
$$

其中 <i>α</i> > 0 為率失真冪指數，<i>κ</i> > 0 為影像空間複雜度尺度常數。此形式在 <i>k</i><sub>I</sub> → 0<sup>+</sup> 時不產生人工非零誤差截距，且與真實 H.265 跨廣域 CRF 數據吻合度較分支 A 高出三倍以上。

---

## 2. SSIM 與 MSE 之間的感知橋樑（核心原創推導）

衡量原圖 <i>x</i> 與重建圖 <i>y</i> 結構相似度之指標定義為：

$$
\text{SSIM}(x, y) = \frac{(2\mu_x \mu_y + C_1)(2\sigma_{xy} + C_2)}{(\mu_x^2 + \mu_y^2 + C_1)(\sigma_x^2 + \sigma_y^2 + C_2)}
$$

令重建誤差為 <i>e</i> = <i>y</i> − <i>x</i>，在無偏與近不相關條件（μ<sub>y</sub> ≈ μ<sub>x</sub>、E[<i>e</i>] ≈ 0、Cov(<i>x</i>, <i>e</i>) ≈ 0）下，σ<sub>xy</sub> ≈ σ<sub>x</sub><sup>2</sup>、σ<sub>y</sub><sup>2</sup> ≈ σ<sub>x</sub><sup>2</sup> + MSE；略去極小穩定常數 <i>C</i><sub>2</sub> 即得 **通用 SSIM-to-MSE 感知轉換橋樑**：

$$
Q = \text{SSIM} \approx \frac{2\sigma_x^2}{\sigma_x^2 + (\sigma_x^2 + \text{MSE})} = \frac{1}{1 + \frac{\text{MSE}}{2\sigma_x^2}} = \frac{1}{1 + \frac{D(k_I)}{D_0}}
$$

其中 <i>D</i><sub>0</sub> = 2σ<sub>x</sub><sup>2</sup>。兩邊整理即得對數勝算比（Logit）與歸一化失真之等價關係：

$$
\frac{1 - Q}{Q} = \frac{D(k_I)}{D_0}
$$

---

## 3. 顯式畫質轉換 <i>k</i><sub>I</sub>(<i>Q</i>) 與差分群組・幀率雙維度展開

為避免將 <i>k</i>(<i>Q</i>, <i>G</i>) 保留為不透明的雙變數黑盒函數，本節依序將「畫質 <i>Q</i>」、「編碼群組長度 <i>G</i>」與「時間幀率彈性 <i>δ</i><sub>G</sub>」完全展開為初等解析式。

### 3.1 基準幀內封包需求 <i>k</i><sub>I</sub>(<i>Q</i>) 之顯式解析式

將第 1 節兩條率失真律代入式（Logit 等價）：
- **分支 B（全域冪律邏輯形式，主推）**：令 <i>c</i><sub>0,I</sub> = κ / <i>D</i><sub>0</sub> 為基準幀內品質尺度常數，解得：

$$
Q_{\text{Pow}}(k_I) = \frac{1}{1 + c_{0,I}\, k_I^{-\alpha}}
\quad \Longleftrightarrow \quad
k_I(Q) = \left(\frac{c_{0,I}\, Q}{1 - Q}\right)^{1/\alpha}
$$

- **分支 A（局部高斯指數近似）**：令 γ<sub>c</sub> = (1/2) exp(β<sub>c</sub> <i>k</i><sub>0</sub>)，解得：

$$
Q_{\text{Gauss}}(k_I) = \frac{1}{1 + \gamma_c \exp(-\beta_c k_I)}
\quad \Longleftrightarrow \quad
k_I(Q) = \frac{1}{\beta_c} \ln\left(\frac{\gamma_c Q}{1 - Q}\right)
$$

壓縮編碼器所屬之特定常數（<i>c</i><sub>0,I</sub>, <i>α</i> 或 <i>β</i><sub>c</sub>, <i>γ</i><sub>c</sub>）全數集中於此純 <i>Q</i> 函數內部，與通道及後續鏈路無關。

### 3.2 顯式群組長度展開（<i>G</i> 對 <i>k</i><sub>I</sub> 與 <i>k</i><sub>P</sub> 的物理結構）

當採用差分壓縮群組 GOP = <i>G</i> 時，每個最小獨立解碼單元包含 1 張幀內編碼關鍵幀（I 幀，大小 <i>k</i><sub>I</sub>）與 (<i>G</i> − 1) 張前向預測幀（P 幀，平均大小為基準幀內之固定比例 <i>η</i><sub>P</sub> = <i>k</i><sub>P</sub> / <i>k</i><sub>I</sub> ∈ (0, 1)）。因此於參考採樣幀率 <i>F</i><sub>ref</sub>（例如本系統預設 5 fps）下，平均每幀資料封包需求嚴格展開為：

$$
\bar{k}(Q, G; F_{\text{ref}}) = \frac{k_I(Q) + (G - 1)\,\eta_P\, k_I(Q)}{G}
= \left(\frac{1 + (G - 1)\,\eta_P}{G}\right) \cdot \left(\frac{c_{0,I}\, Q}{1 - Q}\right)^{1/\alpha}
$$

當 <i>G</i> = 1（All-Intra）時，括號項 (1 + (1−1)<i>η</i><sub>P</sub>) / 1 = 1 自動消失，精確退回純幀內形式 <i>k</i><sub>I</sub>(<i>Q</i>)；在 `UAVdataset50` 跨 <i>G</i> ∈ {1, 2, 3, 5, 10, 30} 等畫質實測中，僅憑單一物理常數 <i>η</i><sub>P</sub> 即達到 <i>R</i><sup>2</sup> = 0.9982–0.9993 之極高擬合度。

### 3.3 為何幀率項必須引入群組彈性指數 <i>δ</i><sub>G</sub>？

在 All-Intra（<i>G</i> = 1）下，每一幀完全獨立壓縮，增加一倍 TX 幀率 <i>F</i><sub>tx</sub> 即嚴格增加一倍資料量（總封包率 ∝ <i>F</i><sub>tx</sub><sup>1.00</sup>）。然而於差分壓縮（<i>G</i> ≥ 2）下，提高 <i>F</i><sub>tx</sub> 會縮短相鄰影格之時間間隔 Δ<i>t</i> = 1/<i>F</i><sub>tx</sub>、提升時域相關性並縮小 P 幀運動殘差，使相同畫質 <i>Q</i> 下之平均每幀包數微幅下降。據此，將編碼器輸出純視訊封包率 <i>R</i><sub>vid</sub> 展開為對參考幀率 <i>F</i><sub>ref</sub> 之冪次彈性縮放：

$$
R_{\text{vid}}(Q, F_{\text{tx}}, G)
= F_{\text{ref}} \left(\frac{F_{\text{tx}}}{F_{\text{ref}}}\right)^{\!\delta_G}
  \left(\frac{1 + (G - 1)\,\eta_P}{G}\right)
  \left(\frac{c_{0,I}\, Q}{1 - Q}\right)^{1/\alpha}
$$

其中 <i>δ</i><sub>G</sub> ∈ (0, 1] 為 **幀率資料彈性指數**：All-Intra 嚴格有 <i>δ</i><sub>1</sub> = 1（線性）；GOP=3 實測為 <i>δ</i><sub>3</sub> = 0.8520（加倍幀率僅增加 2<sup>0.852</sup> ≈ 1.80× 資料率）。

---

## 4. 由 Q–F–D 重構為可分離之 Q–F–G–PSR 系統守恆方程式

### 4.1 捨棄距離 <i>D</i> 與定比例飽和 FEC 下之純 PSR 通道定律

11/29 瑞芳海岸與 12/06 福隆海岸共 19 組場測證實，幾何距離 <i>D</i> 對 PSR 幾乎不具跨場域預測力（PSR 對 log<sub>10</sub>(<i>D</i>) 之 <i>R</i><sup>2</sup> = 0.2373）。相反地，若直接以通道封包成功率 <i>p</i> ≡ PSR ∈ (0, 1] 為系統自變數，且發送端依單向飽和原則配置固定比例之封包層 Reed-Solomon 冗餘（<i>ρ</i> = <i>r</i>/<i>k</i>，本系統預設 <i>ρ</i> ≈ 0.52，使總開銷倍率 1 + <i>ρ</i> ≈ 1.514、視訊佔用 <i>C</i><sub>pkts</sub> / (1 + <i>ρ</i>) ≈ 74.65 pps 填滿 <i>C</i><sub>pkts</sub> = 113 pps），則突發長度 <i>L</i><sub>b</sub>(PSR) 與各模式塊大小變異之統計效應將自然塌縮。跨全 19 組場測與 3 種整數 CRF 模式實證顯示，區塊解碼存活率 <i>P</i><sub>dec</sub> 與 <i>Q</i>, <i>G</i> 高度解耦（三模式間存活率差距多僅 0.3%–3.9%），並精準遵守單參數純通道冪律：

$$
P_{\text{dec}}(\text{PSR}) \approx \text{PSR}^{\,\gamma_{\text{ch}}},
\qquad
F_{\text{eff}} = F_{\text{tx}} \cdot \text{PSR}^{\,\gamma_{\text{ch}}}
$$

其中 <i>γ</i><sub>ch</sub> ≥ 1 為有效通道突發懲罰指數（理想慢衰落開關極限為 <i>γ</i><sub>ch</sub> = 1；本系統全 19 組實測為 <i>γ</i><sub>ch</sub> = 1.235，<i>R</i><sup>2</sup> = 0.9821）。（註：僅當系統完全關閉 FEC <i>r</i> = 0 時，群組內掉任一包即牽連後續 <i>G</i> − 1 幀，通道存活才無法脫離 <i>G</i> 與 <i>k</i>；但在本系統採用的飽和比例 FEC 架構下，上式完全成立。）

### 4.2 完整顯式守恆方程式及其對數四項完全分離形式

將 <i>F</i><sub>tx</sub> = <i>F</i><sub>eff</sub> · PSR<sup>−γ<sub>ch</sub></sup> 與 (1 + ρ) <i>R</i><sub>vid</sub> = <i>C</i><sub>pkts</sub> 代入編碼輸出公式，立即得到 **不含黑盒 <i>k</i>(<i>Q</i>, <i>G</i>)、不含未定距離常數** 之完全顯式乘積守恆式：

$$
F_{\text{ref}} \cdot
\left(\frac{F_{\text{eff}}}{F_{\text{ref}}\,\text{PSR}^{\,\gamma_{\text{ch}}}}\right)^{\!\delta_G}
\cdot \left(\frac{1 + (G - 1)\,\eta_P}{G}\right)
\cdot \left(\frac{c_{0,I}\, Q}{1 - Q}\right)^{1/\alpha}
\cdot (1 + \rho) = C_{\text{pkts}}
$$

兩邊取自然對數 ln 並整理為獨立物理項，即得 **四項完全分離之對數守恆主方程式**：

$$
\underbrace{\ln F_{\text{eff}}}_{\text{1. 幀率項 }(F)}
\;+\;
\underbrace{\frac{1}{\delta_G}\ln\!\left(\frac{1 + (G - 1)\,\eta_P}{G}\right)}_{\text{2. 群組架構項 }(G)}
\;+\;
\underbrace{\frac{1}{\delta_G\,\alpha}\ln\!\left(\frac{c_{0,I}\, Q}{1 - Q}\right)}_{\text{3. 畫質編碼項 }(Q)}
\;+\;
\underbrace{\gamma_{\text{ch}}\ln\!\left(\frac{1}{\text{PSR}}\right)}_{\text{4. 純通道衰減項 }(\text{PSR})}
\;=\;
\ln\!\left[F_{\text{ref}}\left(\frac{C_{\text{pkts}}}{F_{\text{ref}}(1+\rho)}\right)^{\!1/\delta_G}\right]
$$

若選用原本之高斯率失真分支 A，僅需將第 3 項替換為 (1 / <i>δ</i><sub>G</sub>) ln[(1 / <i>β</i><sub>c</sub>) ln(<i>γ</i><sub>c</sub> <i>Q</i> / (1 − <i>Q</i>))]，其餘三項結構完全不變。

### 4.3 特例檢查與系統設計意義

1. **All-Intra 單幀極限（<i>G</i> = 1）**：代入 <i>G</i> = 1 與 <i>δ</i><sub>1</sub> = 1，第 2 項 ln(1) = 0 消滅且 <i>F</i><sub>ref</sub> 完全消去，主方程式退回極簡三項守恆律：

$$
\ln F_{\text{eff}}
+ \frac{1}{\alpha}\ln\!\left(\frac{c_{0,I}\, Q}{1 - Q}\right)
+ \gamma_{\text{ch}}\ln\!\left(\frac{1}{\text{PSR}}\right)
= \ln\!\left(\frac{C_{\text{pkts}}}{1 + \rho}\right)
$$

2. **無損等頻寬模式設計律（PSR = 1）**：令 PSR = 1（第 4 項為 0）且固定 <i>G</i> = 3，直接反解出任意目標畫質 <i>Q</i> 所需之精準不壅塞幀率 <i>F</i><sub>tx</sub>(<i>Q</i>, <i>G</i>)：

$$
F_{\text{tx}}(Q, G)
= F_{\text{ref}}\left[\frac{C_{\text{pkts}}}{F_{\text{ref}}(1+\rho)} \cdot \frac{G}{1+(G-1)\eta_P} \cdot \left(\frac{1-Q}{c_{0,I}\, Q}\right)^{1/\alpha}\right]^{\!1/\delta_G}
$$

3. **任務臨界通道門檻 PSR<sub>min</sub>**：當要求有效幀率維持率達 <i>ζ</i> = <i>F</i><sub>eff</sub> / <i>F</i><sub>tx</sub> 時，第 1–3 項相抵後直接給出與畫質・模式無關的通用臨界門檻：

$$
\text{PSR}_{\min}(\zeta) = \zeta^{\,1/\gamma_{\text{ch}}}
$$
