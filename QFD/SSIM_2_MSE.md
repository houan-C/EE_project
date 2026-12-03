
以下為你整理的完整推導文件，內容涵蓋第一原理出發點、關鍵物理近似假設、雙向公式推導，以及最終代入對數物理守恆方程式的完整架構，你可以直接將其納入技術報告或論文的方法論（Methodology）章節中。

感知畫質與資訊量守恆之物理推導

本模型旨在建立「系統傳輸資源（封包數或位元組）」與「人類視覺感知畫質（\(Q = \text{SSIM}\)）」之間的解析關係。由於 \(\text{SSIM}\) 具備非線性與局部統計特性，難以直接由資訊理論求得封閉解，因此本研究採用半經驗物理建模（Semi-empirical Modeling）：先由香農率失真理論確立誤差衰減的指數骨架，再透過合理的物理近似橋接至 \(\text{SSIM}\)，最後藉由實測擬合係數吸收高階非線性誤差。

1. 香農率失真基礎（MSE 與資訊量的指數關係）

根據克勞德·香農（Claude Shannon）的高斯率失真理論（Rate–Distortion Theory），對於變異數為 \(\sigma _{x}^{2}\) 的連續訊號，在容許均方誤差為 \(\text{MSE}\) 的條件下，理論最低資訊率 \(R\) 與失真呈對數關係：
\(R(\text{MSE})=\frac{1}{2}\ln \left(\frac{\sigma _{x}^{2}}{\text{MSE}}\right)\)
將單點資訊率擴展至單幀傳輸封包數（或資訊量）\(k\)，並引入實際編碼器的壓縮效率係數 \(\beta _{c}\) 與基礎標頭開銷 \(k_{0}\)，可得到均方誤差隨資訊量呈指數衰減的物理關係：
\(\text{MSE}(k)=\sigma _{x}^{2}\exp \big(-\beta _{c}(k-k_{0})\big)\)

2. 由 MSE 轉換至 SSIM 的三大核心近似假設

原始結構相似度（\(\text{SSIM}\)）定義為亮度比較項 \(l(x,y)\) 與對比結構項 \(cs(x,y)\) 的乘積：
\(\text{SSIM}(x,y)=\underbrace{\left(\frac{2\mu _{x}\mu _{y}+C_{1}}{\mu _{x}^{2}+\mu _{y}^{2}+C_{1}}\right)}_{l(x,y)}\cdot \underbrace{\left(\frac{2\sigma _{xy}+C_{2}}{\sigma _{x}^{2}+\sigma _{y}^{2}+C_{2}}\right)}_{cs(x,y)}\)
為了將上述多維度統計量轉化為 \(\text{MSE}\) 的單變數函數，本推導引入以下三個符合影像壓縮物理特性的近似假設：
1. 亮度守恆近似（Luminance Conservation, \(\mu_y \approx \mu_x\)）
	• 物理依據：現代影像與視訊壓縮演算法（如 JPEG、H.264、H.265、AV1）在頻域轉換（DCT/Wavelet）時，對代表平均亮度的直流分量（DC Component）給予極高的量化精度。因此，壓縮前後的整體平均亮度差異 \(\Delta \mu = \mu_y - \mu_x\) 極微，幾乎不受壓縮率影響。
	• 數學簡化：令 \(\mu_y \approx \mu_x\)，使亮度比較項 \(l(x,y) \approx 1\)。這消除了 \(\text{SSIM}\) 對背景亮度的相對比例敏感度（韋伯定律效應）與高階交叉項，使畫質退化主要由結構與對比度失真主導。
2. 零均值不相關加性失真假設（Uncorrelated Additive Distortion）
	• 物理依據：在有效操作區間內，量化誤差 \(n = y - x\) 近似於零均值白雜訊（\(\mu_n = 0\)），且與原始影像結構統計獨立（共變異數 \(\sigma_{xn} \approx 0\)）。
	• 數學簡化：在此假設下，總均方誤差等於雜訊能量（\(\text{MSE} = \sigma_n^2\)），失真影像的總變異數可直接線性疊加（\(\sigma_y^2 \approx \sigma_x^2 + \text{MSE}\)），且原始與重建影像的共變異數保持不變（\(\sigma_{xy} \approx \sigma_x^2\)）。
3. 空間局部平穩性近似（Local Spatial Stationarity）
	• 物理依據：將滑動視窗內的局部變異數 \(\sigma _{x}^{2}\)，近似為整張影像的平均局部紋理複雜度 \(\overline{\sigma _{x}^{2}}\)，使結構敏感度成為一個與畫面內容相關的常數 \(c\)。
將上述三個近似代入 \(\text{SSIM}\) 定義式並化簡：
\(\text{SSIM}\approx 1\cdot \frac{2\overline{\sigma _{x}^{2}}+C_{2}}{2\overline{\sigma _{x}^{2}}+C_{2}+\text{MSE}}=\frac{1}{1+c\cdot \text{MSE}}\quad \left(\text{其中 }c\equiv \frac{1}{2\overline{\sigma _{x}^{2}}+C_{2}}\right)\)

3. 感知畫質正向模型 \(Q(k)\) 與資源反演函數 \(k(Q)\)

將第一步的指數衰減式 \(\text{MSE}(k)\) 代入第二步的 \(\text{SSIM}\) 近似關係式中：
\(Q(k)=\frac{1}{1+c\cdot \sigma _{x}^{2}\exp \big(-\beta _{c}(k-k_{0})\big)}\)
將所有與影像紋理複雜度、感知敏感度及基礎開銷相關的常數合併，定義無因次等效感知阻尼常數 \(\gamma_c \equiv c \cdot \sigma_x^2 e^{\beta_c k_0}\)，即得到符合邏輯斯函數（Logistic Function）形態的正向畫質模型：
\(Q(k)=\frac{1}{1+\gamma _{c}\exp (-\beta _{c}k)}\)
(註：極低位元率下因塊狀效應導致 \(\sigma_{xn} \neq 0\) 的非線性偏差，將於實際數據回歸時由實測參數 \(\beta _{c}\) 與 \(\gamma _{c}\) 吸收校正。)
將上式移項反解，即可求得達成特定目標畫質 \(Q\) 所必須消耗的單幀封包預算（或資訊量）\(k(Q)\)：
\(k(Q)=\frac{1}{\beta _{c}}\ln \left(\frac{\gamma _{c}\cdot Q}{1-Q}\right)\)

4. 代入 Q-F-D 對數物理守恆統一方程式（單幀獨立解碼基準，\(\text{GOP}=1\)）

在僅使用幀內壓縮（Intra-only，\(\text{GOP}=1\)，每幀獨立解碼）之系統中，若有效解碼幀率為 \(F\)（\(F = F_{\text{tx}} \cdot P_{\text{dec}}\)，其中傳送端幀率 \(F_{\text{tx}} = \min(F_{\text{src}},\, C_{\text{pkts}} / [k(Q)(1+\rho)])\)）、前向糾錯（FEC）冗餘度為 \(\rho\)（若採每幀固定附加 \(r\) 個冗餘封包，則等效冗餘比 \(\rho = r / k(Q)\)，即 \(k(Q)(1+\rho) = k(Q) + r\)）、單幀解碼成功機率為 \(P_{\text{dec}}\)，則總有效封包通量必須滿足通道實體容量上限 \(C_{\text{pkts}}\)（未達訊源幀率上限 \(F_{\text{src}}\) 時）：
\(F\cdot k(Q)\cdot (1+\rho )\cdot \frac{1}{P_{\text{dec}}\big(k(Q),p(D),\rho \big)}=C_{\text{pkts}}\)
將反演函數 \(k(Q)\) 代入並兩邊同取自然對數 \(\ln \)，即完成單幀獨立解碼之對數物理守恆統一方程式：
\(\underbrace{\ln F}_{\text{時間多工度}}+\underbrace{\ln \left[\frac{1}{\beta _{c}}\ln \left(\frac{\gamma _{c}\cdot Q}{1-Q}\right)\right]}_{\text{空間感知畫質代價}}+\underbrace{\ln (1+\rho )}_{\text{FEC 頻寬開銷}}-\underbrace{\ln P_{\text{dec}}\left(\frac{1}{\beta _{c}}\ln \left(\frac{\gamma _{c}\cdot Q}{1-Q}\right),\;p(D),\;\rho \right)}_{\text{信道衰減與依賴度懲罰}}=\underbrace{\ln C_{\text{pkts}}}_{\text{通道實體容量上限}}\)

5. 差分壓縮與幀間相依性修正（廣義 \(\text{GOP}\ge 2\) 方程式，如 H.265 \(\text{GOP}=2\)）

上述第 4 節方程式成立的隱含前提為「**各幀資訊量均勻且解碼彼此獨立**（\(\text{GOP}=1\)）」。當編碼器改採時間差分壓縮（如 H.265 \(\text{GOP}=G \ge 2\) 之 IPPP... 結構，低延遲模式無 B 幀）時，該假設在以下三個物理層面不再成立，必須進行廣義化修正：

5.1 I 幀與 P 幀封包預算異質性（Heterogeneous Frame Size）
在長度為 \(G\) 的 GOP 週期中，包含 1 張獨立關鍵幀（I-frame，資料封包數 \(k_I(Q)\)、FEC 冗餘封包 \(r_I\)）與 \(G-1\) 張差分預測幀（P-frame，每張資料封包數 \(k_P(Q)\)、FEC 冗餘封包 \(r_P\)）。系統無法再以單一常數 \(k(Q)\) 代表所有幀，而必須改用 GOP 平均資料封包預算 \(\bar{k}_{\text{GOP}}(Q)\) 與平均總傳輸封包數 \(\bar{n}_{\text{GOP}}(Q)\)：
\(\bar{k}_{\text{GOP}}(Q) = \frac{k_I(Q) + (G-1)\,k_P(Q)}{G}\)
\(\bar{n}_{\text{GOP}}(Q) = \frac{\big(k_I(Q)+r_I\big) + (G-1)\big(k_P(Q)+r_P\big)}{G} = \bar{k}_{\text{GOP}}(Q)\,\big(1+\bar{\rho}_{\text{GOP}}\big)\)
其中 GOP 等效 FEC 冗餘度定義為 \(\bar{\rho}_{\text{GOP}} \equiv \frac{r_I + (G-1)r_P}{k_I(Q) + (G-1)k_P(Q)}\)（若每幀固定附加 \(r\) 個 FEC 封包，即 \(r_I=r_P=r\)，則簡化為 \(\bar{n}_{\text{GOP}} = \bar{k}_{\text{GOP}} + r\)）。此外，時間預測使單幀平均大小 \(\bar{k}_{\text{GOP}}(Q)\) 顯著下降，且畫質 \(Q\) 與 \((k_I, k_P)\) 之映射為特定 GOP 結構下的率失真關係。

5.2 因果鏈式解碼相依性（Causal Chain Decoding Dependency）
在差分壓縮中，第 \(j\) 幀（\(j \in \{0,1,\dots,G-1\}\)，\(j=0\) 為 I 幀）本身封包透過 FEC 成功救回的事件記為 \(\mathcal{E}_j\)。由於第 \(j\) 張 P 幀必須參考第 \(0,\dots,j-1\) 幀重建之畫面，**任一前驅幀解碼失敗將導致該 GOP 後續所有 P 幀連鎖失效**，因此第 \(j\) 幀實際可解碼事件為因果交集：
\(\mathcal{D}_j = \bigcap_{m=0}^{j} \mathcal{E}_m\)
整個 GOP 的平均有效解碼存活率 \(\bar{P}_{\text{dec, GOP}}\) 必須取代原本的單幀 \(P_{\text{dec}}\)：
\(\bar{P}_{\text{dec, GOP}}\big(G, k_I, k_P, p(D), r_I, r_P\big) = \frac{1}{G}\sum_{j=0}^{G-1} \Pr\!\left(\bigcap_{m=0}^{j} \mathcal{E}_m\right)\)
- **獨立幀失真近似（i.i.d. 或短突發 \(L \ll k_P+r_P\)）**：記 \(P_I = \Pr(\mathcal{E}_0)\)、\(P_P = \Pr(\mathcal{E}_m)\)（\(m \ge 1\)），則：
  \(\bar{P}_{\text{dec, GOP}} \approx \frac{P_I}{G}\sum_{j=0}^{G-1} P_P^{\,j} = \begin{cases} P_I, & G = 1 \\ \dfrac{P_I(1+P_P)}{2}, & G = 2 \\ \dfrac{P_I(1-P_P^G)}{G(1-P_P)}, & G \ge 2,\; P_P < 1 \end{cases}\)
- **突發衰減通道（Bursty / Slow-Fading Channel）**：當通道存在長連續掉包或慢衰落時，相鄰幀處於相同好／壞狀態，故 \(\Pr(\mathcal{E}_0 \cap \mathcal{E}_1) \ge P_I P_P\)，應直接以聯合事件機率或實測序列計算 \(\Pr(\bigcap_{m=0}^j \mathcal{E}_m)\)。以 **H.265 \(\text{GOP}=2\)** 為例，正確式為 \(\bar{P}_{\text{dec, GOP=2}} = \frac{1}{2}\big[\Pr(\mathcal{E}_0) + \Pr(\mathcal{E}_0 \cap \mathcal{E}_1)\big]\)；若誤套單幀獨立公式 \(\frac{1}{2}(P_I+P_P)\)，在遠距離高掉包區（\(P_I \ll P_P\)）將嚴重高估可解碼 FPS。

5.3 訊源幀率上限與廣義 Q-F-D 守恆統一方程式
當 \(\bar{n}_{\text{GOP}}(Q)\) 因時間壓縮而變小時，通道理論可送幀率 \(C_{\text{pkts}}/\bar{n}_{\text{GOP}}(Q)\) 可能超過攝影機／影片訊源幀率 \(F_{\text{src}}\)，故實際有效通道消耗速率為 \(C_{\text{eff}} = \min\!\big(C_{\text{pkts}},\; F_{\text{src}}\cdot \bar{n}_{\text{GOP}}(Q)\big)\)。結合上述修正，適用於任意 \(\text{GOP}=G \ge 1\) 之廣義 Q-F-D 物理守恆統一方程式為：
\(F_{\text{eff}} \cdot \bar{k}_{\text{GOP}}(Q) \cdot (1+\bar{\rho}_{\text{GOP}}) \cdot \frac{1}{\bar{P}_{\text{dec, GOP}}\big(G, k_I(Q), k_P(Q), p(D), r_I, r_P\big)} = C_{\text{eff}}\)
兩邊同取自然對數，得廣義對數守恆形式：
\(\underbrace{\ln F_{\text{eff}}}_{\text{有效解碼幀率}} + \underbrace{\ln \bar{k}_{\text{GOP}}(Q)}_{\text{GOP 平均空間畫質代價}} + \underbrace{\ln (1+\bar{\rho}_{\text{GOP}})}_{\text{GOP 等效 FEC 開銷}} - \underbrace{\ln \bar{P}_{\text{dec, GOP}}\big(G, k_I(Q), k_P(Q), p(D), r_I, r_P\big)}_{\text{GOP 鏈式相依解碼懲罰}} = \underbrace{\ln C_{\text{eff}}}_{\text{有效通道通量上限}}\)
當 \(G=1\) 且 \(C_{\text{pkts}}/\bar{n}_{\text{GOP}} \le F_{\text{src}}\) 時，\(\bar{k}_{\text{GOP}}=k(Q)\)、\(\bar{P}_{\text{dec, GOP}}=P_{\text{dec}}\)、\(C_{\text{eff}}=C_{\text{pkts}}\)，本式精確退化為第 4 節之單幀方程式。

5.4 環境相依距離衰減項 \(p(D)\)：分段線性衰減＋100% 飽和平台（Knee-Point）模型
實測顯示無線鏈路在近距離高訊噪比區存在一段 **100% 封包成功率飽和平台**（\(\partial\,\text{PSR}/\partial\,\text{RSSI} \approx 0\)），因此**不可使用近端平台區測點來擬合衰減斜率或套用單一連續曲線外推**。正確的環境相依參數校正流程為：**選取兩個位於衰減區（\(0 < p < 1\)）的實測點** \((D_a, \text{RSSI}_a, p_a)\) 與 \((D_b, \text{RSSI}_b, p_b)\)，先由對數距離路徑損耗模型求得路徑損耗指數 \(n\)，再以 \(\text{RSSI}\)–\(\text{PSR}\) 線性衰減關係反推 **100% 轉折點（Knee Point）** \((\text{RSSI}_{\text{knee}}, D_{\text{knee}})\)：
\(\text{RSSI}(D) = \text{RSSI}(D_a) - 10\,n\,\log_{10}\!\left(\frac{D}{D_a}\right), \qquad p(\text{RSSI}) = \text{clip}\!\Big(p_a + m\,(\text{RSSI} - \text{RSSI}_a),\; 0,\; 1\Big)\)
其中 \(m = \frac{p_a - p_b}{\text{RSSI}_a - \text{RSSI}_b}\)，且 100% 飽和轉折點滿足：
\(\text{RSSI}_{\text{knee}} = \text{RSSI}_a + \frac{1 - p_a}{m}, \qquad D_{\text{knee}} = D_a \cdot 10^{\frac{\text{RSSI}_a - \text{RSSI}_{\text{knee}}}{10\,n}}\)
當 \(D \le D_{\text{knee}}\)（即 \(\text{RSSI}(D) \ge \text{RSSI}_{\text{knee}}\)）時，系統位於 100% 平台區（\(p(D)=1,\, P_{\text{dec}}=1\)）；當 \(D > D_{\text{knee}}\) 時才進入線性衰減區。此外，若現場存在陰影遮蔽或慢衰落（\(\text{RSSI} \sim \mathcal{N}(\overline{\text{RSSI}}(D), \sigma_s^2)\)），因 \(P_{\text{dec}}\) 對 \(p\) 具強烈非線性，建議將 \(\bar{P}_{\text{dec}}\) 對慢衰落分佈取期望值 \(\mathbb{E}_{\text{RSSI}}[P_{\text{dec}}(\cdot, p(\text{RSSI}), \cdot)]\)，以避免以平均 RSSI 直接代入時在邊界距離低估實測解碼率。
