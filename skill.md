# Skill: Statistical Arbitrage and Pairs Trading

## Metadata
- **知識領域**：量化金融 / 統計套利 / 配對交易
- **資料來源數量**：58 份文件
- **最後更新時間**：2026-04-18
- **適用 Agent 類型**：量化研究助手 / 交易策略顧問

## Overview
此模組涵蓋統計套利與配對交易核心知識，提供從策略建構到風險管理的完整指導。內容包括均值回歸理論（共整合、Ornstein-Uhlenbeck過程與半衰期）、配對篩選（距離法）、交易訊號與門檻設定，並延伸至前沿方法，如Copula依賴建模、機器學習配對選擇與最佳傳輸應用。風險管理聚焦均值回歸失效、結構性斷裂、多重比較與回測偏誤，並提出對應防禦機制，以提升策略穩健性。

## Core Concepts
*   **Cointegration (共整合)**：一種統計特性，用於評估兩組或多組時間序列之間是否存在統計上顯著的長期均衡關係，對於識別配對交易中的均值回歸行為至關重要 [來源: arxiv_2412_12458.pdf]。
*   **Engle-Granger Cointegration Test**：透過對一個時間序列對另一個執行OLS迴歸，並分析迴歸殘差的平穩性來檢定共整合關係的方法 [來源: arxiv_2412_12458.pdf]。
*   **Ornstein-Uhlenbeck (OU) Process**：一種用於建模均值回歸過程的隨機過程，在配對交易中常被用來將資產價差建模為均值回歸過程 [來源: arxiv_2412_12458.pdf, HnT_half_life.md]。
*   **Half-Life (半衰期)**：在數據遵循Ornstein-Uhlenbeck過程的假設下，量化均值回歸過程回歸到其長期均值所需時間的指標 [來源: HnT_half_life.md]。
*   **Distance Approach (距離法)**：一種在配對形成階段篩選資產配對的方法，旨在識別歷史上價格走勢相似、價差傾向於均值回歸的資產 [來源: HnT_distance_approach.md]。
*   **Spread (價差)**：配對交易中兩資產價格（或正規化價格）之間的差異，被假定遵循均值回歸過程，是生成交易訊號的基礎 [來源: arxiv_2412_12458.pdf, HnT_distance_approach.md]。
*   **Trading Signal Thresholds (交易訊號門檻)**：基於價差偏離其長期均值的程度所設定的觸發值，通常以標準差的倍數（如 `k · s`）表示，用於決定進場與出場時機 [來源: arxiv_2403_12180.pdf]。
*   **Mean Reversion Assumption (均值回歸假設)**：統計套利策略的根本前提，即資產價格或其價差會隨著時間回歸到其歷史平均值或均衡水平 [來源: mynote_risk_management.txt]。
*   **Structural Break (結構性斷裂)**：資產之間關係或其統計特性發生永久性、不可逆轉的變化，可能導致均值回歸假設失效，是統計套利策略的重大風險 [來源: mynote_risk_management.txt]。
*   **p-hacking / Multiple Comparisons Bias (多重比較偏誤)**：在進行大量統計測試時，因偶然性而發現虛假顯著結果的傾向，可能導致策略基於錯誤的統計推斷 [來源: QR_Lecture23-p-Hacking-and-Multiple-Comparisons-Bias.md]。
*   **Backtesting Biases (回測偏誤)**：在歷史回測中可能出現的系統性錯誤，如前視偏誤（Look-ahead Bias）和倖存者偏誤（Survivorship Bias），會導致策略表現被高估 [來源: mynote_risk_management.txt]。
*   **Copula (連接函數)**：一種數學函數，能夠將多變量分佈函數與其單變量邊際分佈函數耦合，用於建模隨機變數之間複雜的依賴關係 [來源: HnT_optimal_transport.md]。
*   **Optimal Transport (最佳傳輸)**：基於「地球移動距離 (Earth Mover’s Distance)」的理論，從幾何角度衡量分佈之間差異的方法，可用於量化金融時間序列的依賴性 [來源: HnT_optimal_transport.md]。
*   **Maximum Drawdown (最大回撤)**：衡量投資組合從峰值到谷底的最大跌幅，是評估策略風險承受能力和潛在虧損的關鍵指標 [來源: mynote_performance_metrics.txt]。
*   **Stationarity (平穩性)**：時間序列的統計特性（如均值、方差、自相關）不隨時間變化的性質，是許多統計模型和檢定方法的基礎假設 [來源: QR_Lecture41-Integration-Cointegration-and-Stationarity.md]。

## Key Trends
*   **Copula-based Dependency Modeling (基於Copula的依賴性建模)**：利用Copulas捕捉金融時間序列之間更複雜、非線性的依賴模式，超越傳統高斯相關性的限制，以改進配對選擇和風險評估 [來源: HnT_optimal_transport.md, HnT_codependence_marti.md]。
*   **ML-based Pairs Selection (基於機器學習的配對選擇)**：應用機器學習技術（如聚類分析）來系統化地識別和篩選具有統計套利潛力的資產配對，提高配對選擇的效率和準確性 [來源: HnT_ml_based_pairs_selection.md, HnT_optimal_transport.md]。
*   **Optimal Transport Metrics (最佳傳輸度量)**：將最佳傳輸理論（如地球移動距離）應用於衡量金融時間序列之間的依賴性，提供一種更穩健、幾何化的方法來分析分佈差異和依賴結構 [來源: HnT_optimal_transport.md]。
*   **Neural Network Spread Modeling (神經網路價差建模)**：探索使用深度學習模型（如神經網路）來建模資產價差的動態行為，以期捕捉更複雜的非線性關係和預測均值回歸模式 [來源: HnT_neural_networks.md]。
*   **Regime-Switching Models (狀態轉換模型)**：開發能夠識別和適應不同市場狀態（例如高波動或低波動體制）的模型，以動態調整策略參數和交易決策，提高策略在多變市場環境下的穩健性 [來源: HnT_regime_switching_arbitrage_rule.md, mynote_risk_management.txt]。
*   **Dynamic Parameter Estimation (動態參數估計)**：採用如Kalman Filter等動態貝葉斯方法，實時估計價差的均值和標準差，使交易訊號更具適應性，並能及早預警結構性斷裂 [來源: mynote_risk_management.txt]。

## Key Entities
*   **學術論文與作者**:
    *   Gatev, E., Goetzmann, W. & Rouwenhorst, K.G. (2006), "Pairs Trading: Performance of a Relative-Value Arbitrage Rule" [來源: mynote_GGR_pairs_trading.txt, HnT_pearson_approach.md]
    *   Engle, R.F. and Granger, C.W. (1987), "Co-Integration and Error Correction: Representation, Estimation, and Testing". *Econometrica*. [來源: HnT_threshold_ar.md]
    *   Terry W. Young (1991), "Calmar Ratio: A Smoother Tool". *Futures Magazine*. [來源: mynote_performance_metrics.txt]
    *   JP Morgan (1994) RiskMetrics Technical Document [來源: HnT_filters.md]
    *   Robert A. Haugen (2001), *Modern Investment Theory*. Prentice Hall. [來源: mynote_performance_metrics.txt]
    *   Ganapathy Vidyamurthy (2004), *Pairs Trading: Quantitative Methods and Analysis*. John Wiley & Sons. [來源: mynote_parameter_tuning.txt]
    *   Ernest P. Chan (2013), *Algorithmic Trading: Winning Strategies and Their Rationale*. John Wiley & Sons. [來源: mynote_parameter_tuning.txt]
    *   Marcos Lopez de Prado (2018), *Advances in Financial Machine Learning*. John Wiley & Sons. [來源: mynote_performance_metrics.txt, mynote_parameter_tuning.txt]
    *   DeFusco, McLeavey, Pinto, and Runkle, "Quantitative Investment Analysis". [來源: QR_Lecture43-Autocorrelation-and-AR-Models.md, QR_Lecture20-Hypothesis-Testing.md]
    *   Ruey Tsay, "Analysis of Financial Time Series". [來源: QR_Lecture43-Autocorrelation-and-AR-Models.md]
    *   Marti, G. et al., "Exploring and measuring non-linear correlations". [來源: HnT_codependence_marti.md]
*   **機構與教學平台**:
    *   QuantRocket LLC [來源: QR_Lecture44-ARCH-GARCH-and-GMM.md, QR_Lecture18-Residual-Analysis.md, QR_Lecture07-Variance.md, QR_Lecture40-VaR-and-CVaR.md, QR_Lecture45-Kalman-Filters.md]
    *   Quant Finance Lectures (adapted Quantopian Lectures) [來源: QR_Lecture44-ARCH-GARCH-and-GMM.md, QR_Lecture18-Residual-Analysis.md, QR_Lecture07-Variance.md, QR_Lecture40-VaR-and-CVaR.md, QR_Lecture45-Kalman-Filters.md]
*   **開源工具與 Python 框架**:
    *   ArbitrageLab (Hudson & Thames): 配對交易與統計套利研究框架，本知識庫中 `HnT_` 前綴文件均源自該項目文件 [來源: HnT_introduction.md]
    *   QuantStats Library (Python) [來源: mynote_performance_metrics.txt]
    *   `statsmodels.tsa.stattools` module [來源: QR_Lecture41-Integration-Cointegration-and-Stationarity.md]
*   **資料集與資料來源**:
    *   arXiv 論文 (例如 `arxiv_2412_12458.pdf`, `arxiv_2403_12180.pdf`)
    *   課程講義 (例如 `QR_Lecture...md`, `HnT_...md`, `mynote_...txt`)

## Methodology & Best Practices
1.  **Formation Period 配對篩選**:
    *   透過距離法 (Distance Approach) 篩選歷史價格走勢相似的資產，其價差傾向於均值回歸；此過程涉及對輸入數據進行正規化 [來源: HnT_distance_approach.md]。
2.  **Spread 建構與 Hedge Ratio 估計**:
    *   價差 (price spread) 通常被建構為正規化後資產價格序列之間的差異，並假定其遵循 Ornstein-Uhlenbeck (OU) 過程，以捕捉均值回歸行為 [來源: arxiv_2412_12458.pdf, HnT_distance_approach.md]。
3.  **統計檢定**:
    *   使用 Engle-Granger 共整合檢定評估資產對之間是否存在統計上顯著的長期均衡關係，若 p 值低於 0.05 則視為共整合 [來源: arxiv_2412_12458.pdf]。均值回歸過程的半衰期 (Half-Life) 則量化了過程回歸到其長期均值所需的時間 [來源: HnT_half_life.md]。
4.  **訊號生成**:
    *   交易訊號基於價差偏離其長期均值的程度，當價差的價格偏差低於估計標準差的倍數（例如 `k` 倍標準差）時觸發交易 [來源: arxiv_2403_12180.pdf]。
5.  **Trading Period 進出場規則**:
    *   當價差偏離均值超過預設門檻時（例如 `Xt − x < −k · s`）啟動多頭頭寸，並在價差回歸至均值上方（例如 `Xt − x > k · s`）時平倉 [來源: arxiv_2403_12180.pdf]。最佳門檻的選擇旨在最大化每單位時間的預期收益或 Sharpe Ratio [來源: HnT_ou_optimal_threshold_zeng.md, HnT_ou_optimal_threshold_bertram.md]。
6.  **風險控管**:
    *   透過 Kalman Filter 或 Hidden Markov Model (HMM) 即時監控價差的均值回歸動態，以預警均值回歸假設失效或結構性斷裂 [來源: mynote_risk_management.txt]。同時，需防範回測偏誤（如前視偏誤、倖存者偏誤）並考量交易成本與滑價對利潤的侵蝕 [來源: mynote_risk_management.txt, mynote_GGR_pairs_trading.txt]。

## Knowledge Gaps & Limitations
1.  **資料層面的客觀邊界**:
    *   **市場覆蓋範圍**：本知識庫主要聚焦於傳統股票市場的配對交易策略，對於加密貨幣、商品期貨等其他資產類別的統計套利應用討論較少。
    *   **視角侷限**：知識庫內容偏重於學術理論與模型介紹，對於實盤交易記錄、Live Trading 數據分析或實際策略容量 (capacity) 的深入探討較為有限。
2.  **此領域本身的開放挑戰**:
    *   **均值回歸假設在極端市場下的脆弱性**：統計套利策略的核心假設——均值回歸，在如 2008 年金融海嘯或 2020 年 COVID-19 疫情等極端市場條件下，可能因結構性斷裂而失效，導致策略面臨巨大虧損 [來源: mynote_risk_management.txt, mynote_GGR_pairs_trading.txt]。
    *   **策略容量 (capacity) 與擁擠效應 (crowding) 的影響**：隨著更多參與者進入統計套利領域，套利機會可能被迅速侵蝕，導致策略容量受限，且擁擠交易可能加劇市場波動，影響策略表現。
    *   **交易成本與滑價對低頻策略報酬的侵蝕**：頻繁的進出場操作會產生顯著的手續費與滑價，尤其對於低頻策略而言，這些交易成本可能大幅壓縮甚至吞噬潛在利潤 [來源: mynote_GGR_pairs_trading.txt]。
    *   **高頻交易環境下統計套利的適用性**：在當前高頻交易主導的市場環境中，傳統的統計套利策略可能難以捕捉轉瞬即逝的微小價差，其有效性面臨挑戰。
    *   **進階方法論的實踐挑戰**：雖然知識庫提及了 Copula-based approach 和 Optimal Transport 等新興方法，但這些方法的計算複雜度高，尤其在處理高維度數據時，其計算成本可能成為實際應用的瓶頸 [來源: HnT_optimal_transport.md]。此外，對於 Neural Network spread modeling 和 Regime-Switching models 等方法的探討相對有限，反映了這些領域在實踐中仍有待深入研究和驗證。
    *   **風險度量與管理工具的深度**：知識庫提及了最大回撤作為關鍵績效指標，並引用了 VaR 相關文獻，但對於 VaR/CVaR 等更全面的風險度量工具在統計套利策略中的具體應用、計算方法及風險管理實踐的深度討論較為缺乏。

## Example Q&A

*   Q1: **流程與分工** — 共整合檢定與 Ornstein-Uhlenbeck (OU) 過程在配對交易策略的建構流程中，分別扮演什麼角色與處於哪個階段？
    *   A1: 共整合檢定主要用於「形成期 (Formation Period)」的配對篩選階段，以識別具有統計上顯著長期均衡關係的資產對 [來源: arxiv_2412_12458.pdf]。Ornstein-Uhlenbeck (OU) 過程則用於「交易期 (Trading Period)」的價差建模階段，將篩選出的配對價差建模為均值回歸過程，以評估其動態並計算半衰期 [來源: arxiv_2412_12458.pdf, HnT_half_life.md]。

*   Q2: **理論定義** — 在量化金融中，Copula 的核心理論定義與其在建模隨機變數依賴關係上的數學意義為何？
    *   A2: Copula 是一種函數，其核心理論定義是能夠將多變量分佈函數與其單變量邊際分佈函數耦合起來 [來源: HnT_optimal_transport.md]。其數學意義在於能夠完整地編碼隨機變數之間的依賴關係，並將依賴性與分佈分開，而不會丟失任何資訊，這使其能夠捕捉比傳統 Gaussian copula 更複雜、非線性的依賴模式 [來源: HnT_codependence_marti.md, HnT_optimal_transport.md]。

*   Q3: **實務操作** — 在配對交易策略中，如何基於價差的偏離程度設定實務上的進出場門檻？請說明常見的觸發機制與參數考量。
    *   A3: 實務上，進出場門檻通常基於價差偏離其長期均值的標準差倍數來設定 [來源: arxiv_2403_12180.pdf]。常見的觸發機制是當價差 $X_t$ 偏離其樣本均值 $\bar{x}$ 超過 $k$ 倍的樣本標準差 $s$ 時觸發交易。例如，當 $X_t - \bar{x} < −k \cdot s$ 時買入開倉，當 $X_t - \bar{x} > k \cdot s$ 時平倉多頭頭寸 [來源: arxiv_2403_12180.pdf]。實驗中 $k$ 值常設為 1 [來源: arxiv_2403_12180.pdf]。最佳門檻的選擇旨在最大化每單位時間的預期收益或 Sharpe Ratio，需權衡交易頻率與單筆利潤 [來源: HnT_ou_optimal_threshold_zeng.md, HnT_ou_optimal_threshold_bertram.md]。

*   Q4: **風險控管** — 配對交易策略最主要的崩壞模式為何？有哪些進階的風險控管機制可以應對這些風險？
    *   A4: 配對交易最主要的崩壞模式是「均值回歸假設失效」與「結構性斷裂」 [來源: mynote_risk_management.txt, mynote_GGR_pairs_trading.txt]。當資產對的長期均衡關係因公司併購、產業變革等結構性因素永久破裂時，價差將不會收斂，導致無限制虧損 [來源: mynote_risk_management.txt]。進階的風險控管機制包括：
        *   **Kalman Filter**：動態估計價差均值與標準差，即時捕捉關係漂移並觸發警告 [來源: mynote_risk_management.txt]。
        *   **Hidden Markov Model (HMM)**：將市場劃分為不同體制，僅在適合的體制下執行策略，提升穩健性 [來源: mynote_risk_management.txt]。
        *   **p-hacking / 多重比較偏誤**：透過謹慎的假設檢定和常識判斷，減少因大量測試而產生的錯誤正例 [來源: QR_Lecture23-p-Hacking-and-Multiple-Comparisons-Bias.md]。

*   Q5: **策略比較** — 相較於傳統的距離法或共整合方法，基於 Copula 或 Optimal Transport 的配對選擇方法有何核心優勢？
    *   A5: 相較於傳統的距離法或共整合方法，基於 Copula 或 Optimal Transport 的配對選擇方法能捕捉更複雜、非線性的依賴關係 [來源: HnT_optimal_transport.md]。Copula 能夠完整編碼隨機變數之間的依賴關係，並將依賴性與分佈分開，突顯傳統 Gaussian copula 無法捕捉的依賴模式 [來源: HnT_codependence_marti.md, HnT_optimal_transport.md]。Optimal Transport 則從幾何角度衡量經驗 Copula 與參考 Copulas 的距離，允許提出複雜的依賴性問題並提供精確答案 [來源: HnT_optimal_transport.md]。

## Source References

### PDF 論文 (2 份)
  - `arxiv_2403_12180.pdf` (2024-03): 主要涵蓋內容：探討基於價差偏差的交易訊號生成與進出場策略，並將價差建模為高斯馬可夫鏈均值回歸過程。
  - `arxiv_2412_12458.pdf` (2024-12): 主要涵蓋內容：闡述共整合檢定在配對交易中的應用，以及 Ornstein-Uhlenbeck 過程在價差建模中的角色。

### Markdown 文件 (52 份)
  - `HnT_basic_copula.md`: 主要涵蓋內容：介紹 Copula 的基本概念及其在建模依賴關係中的應用。
  - `HnT_cir_model.md`: 主要涵蓋內容：描述 Cox-Ingersoll-Ross (CIR) 模型，一種常見的利率模型。
  - `HnT_codependence_marti.md`: 主要涵蓋內容：探討基於 Copula 的依賴性度量，強調其捕捉隨機變數間複雜依賴關係的能力。
  - `HnT_codependence_matrix.md`: 主要涵蓋內容：討論如何構建和分析資產之間的共依賴矩陣。
  - `HnT_cointegration_spread_selection.md`: 主要涵蓋內容：介紹共整合方法在配對交易中篩選資產對和構建價差的應用。
  - `HnT_cointegration_tests.md`: 主要涵蓋內容：詳細說明各種共整合檢定方法及其在時間序列分析中的用途。
  - `HnT_correlation_based_metrics.md`: 主要涵蓋內容：探討基於相關性的指標在資產配對和策略評估中的應用。
  - `HnT_distance_approach.md`: 主要涵蓋內容：闡述距離法在配對交易形成期中篩選資產配對的原理與實施步驟。
  - `HnT_filters.md`: 主要涵蓋內容：討論在交易策略中應用濾波器以改善訊號質量和管理交易執行問題。
  - `HnT_h_strategy.md`: 主要涵蓋內容：介紹一種特定的 H 策略，可能涉及基於某些指標的交易規則。
  - `HnT_half_life.md`: 主要涵蓋內容：定義均值回歸過程的半衰期，並說明其在 Ornstein-Uhlenbeck 過程假設下的計算方法。
  - `HnT_heat_potentials.md`: 主要涵蓋內容：探討熱勢能概念在金融時間序列分析或模型中的潛在應用。
  - `HnT_hedge_ratios.md`: 主要涵蓋內容：討論對沖比率的理論基礎、估計方法及其在風險管理中的重要性。
  - `HnT_information_theory_metrics.md`: 主要涵蓋內容：介紹基於資訊理論的指標，用於衡量金融數據的依賴性和複雜性。
  - `HnT_introduction.md`: 主要涵蓋內容：提供對某個主題或框架的入門介紹。
  - `HnT_minimum_profit.md`: 主要涵蓋內容：探討在配對交易策略中設定最小利潤門檻以確保交易盈利性。
  - `HnT_minimum_profit_simulation.md`: 主要涵蓋內容：模擬最小利潤策略的表現，以評估其在不同市場條件下的有效性。
  - `HnT_mispricing_index_strategy.md`: 主要涵蓋內容：介紹一種基於錯誤定價指數的交易策略，並討論其敏感性和穩定性挑戰。
  - `HnT_ml_based_pairs_selection.md`: 主要涵蓋內容：闡述基於機器學習的配對選擇方法，旨在透過數據驅動的方式識別交易機會。
  - `HnT_multi_coint.md`: 主要涵蓋內容：探討多變量共整合的概念及其在多資產組合中的應用。
  - `HnT_multivariate_cointegration.md`: 主要涵蓋內容：詳細介紹多變量共整合的理論與實踐，包括檢定方法。
  - `HnT_neural_networks.md`: 主要涵蓋內容：介紹神經網路在金融數據建模和預測中的應用。
  - `HnT_optimal_transport.md`: 主要涵蓋內容：深入探討最佳傳輸理論，特別是其與 Copula 結合在衡量金融時間序列依賴性上的應用。
  - `HnT_ou_model.md`: 主要涵蓋內容：詳細介紹 Ornstein-Uhlenbeck (OU) 模型，包括其模擬方法和參數估計。
  - `HnT_ou_optimal_threshold_bertram.md`: 主要涵蓋內容：探討如何為 Ornstein-Uhlenbeck 過程設定最佳交易門檻，以最大化預期收益或 Sharpe Ratio。
  - `HnT_ou_optimal_threshold_zeng.md`: 主要涵蓋內容：研究基於 Ornstein-Uhlenbeck 模型的最佳交易門檻選擇問題，旨在最大化每單位時間的預期收益。
  - `HnT_pearson_approach.md`: 主要涵蓋內容：介紹基於皮爾遜相關性的方法在配對交易中的應用。
  - `HnT_quantile_time_series_strategy.md`: 主要涵蓋內容：探討基於分位數時間序列分析的交易策略。
  - `HnT_regime_switching_arbitrage_rule.md`: 主要涵蓋內容：介紹一種基於狀態轉換模型的套利規則。
  - `HnT_sparse_mr_portfolio.md`: 主要涵蓋內容：討論如何構建稀疏均值回歸投資組合。
  - `HnT_spread_modeling.md`: 主要涵蓋內容：探討金融資產價差的建模技術。
  - `HnT_threshold_ar.md`: 主要涵蓋內容：介紹門檻自迴歸 (Threshold AR) 模型，並引用共整合相關研究。
  - `HnT_xou_model.md`: 主要涵蓋內容：介紹擴展 Ornstein-Uhlenbeck (XOU) 模型。
  - `HnT_z_score.md`: 主要涵蓋內容：解釋 Z-score 的計算與應用，常用於衡量數據點偏離均值的標準差倍數。
  - `QR_Lecture07-Variance.md`: 主要涵蓋內容：介紹統計學中變異數 (Variance) 的概念與計算。
  - `QR_Lecture08-Statistical-Moments.md`: 主要涵蓋內容：探討統計矩 (Statistical Moments) 的定義與應用，如均值、變異數、偏度和峰度。
  - `QR_Lecture09-Linear-Correlation-Analysis.md`: 主要涵蓋內容：介紹線性相關分析的方法與解釋。
  - `QR_Lecture10-Instability-of-Estimates.md`: 主要涵蓋內容：討論統計估計量的不穩定性問題。
  - `QR_Lecture12-Linear-Regression.md`: 主要涵蓋內容：介紹線性迴歸模型的基本原理與應用。
  - `QR_Lecture14-Regression-Model-Instability.md`: 主要涵蓋內容：探討迴歸模型在不同數據集或時間段上的不穩定性。
  - `QR_Lecture18-Residual-Analysis.md`: 主要涵蓋內容：闡述迴歸分析中殘差分析的重要性與方法。
  - `QR_Lecture20-Hypothesis-Testing.md`: 主要涵蓋內容：介紹假設檢定 (Hypothesis Testing) 的基本概念與步驟。
  - `QR_Lecture23-p-Hacking-and-Multiple-Comparisons-Bias.md`: 主要涵蓋內容：深入探討 p-hacking 和多重比較偏誤的風險及其在量化研究中的影響。
  - `QR_Lecture27-Introduction-to-Volume-Slippage-and-Liquidity.md`: 主要涵蓋內容：介紹交易量、滑價和流動性對交易執行的影響。
  - `QR_Lecture28-Market-Impact-Models.md`: 主要涵蓋內容：探討市場衝擊模型，用於評估大額交易對價格的影響。
  - `QR_Lecture37-Long-Short-Equity.md`: 主要涵蓋內容：介紹多空股票策略的原理與實施。
  - `QR_Lecture40-VaR-and-CVaR.md`: 主要涵蓋內容：介紹風險值 (VaR) 和條件風險值 (CVaR) 作為風險度量指標。
  - `QR_Lecture41-Integration-Cointegration-and-Stationarity.md`: 主要涵蓋內容：闡述整合、共整合與平穩性在時間序列分析中的概念與重要性。
  - `QR_Lecture42-Introduction-to-Pairs-Trading.md`: 主要涵蓋內容：提供配對交易策略的入門介紹。
  - `QR_Lecture43-Autocorrelation-and-AR-Models.md`: 主要涵蓋內容：介紹自相關性 (Autocorrelation) 和自迴歸 (AR) 模型。
  - `QR_Lecture44-ARCH-GARCH-and-GMM.md`: 主要涵蓋內容：介紹 ARCH、GARCH 模型和廣義矩量法 (GMM) 在波動率建模中的應用。
  - `QR_Lecture45-Kalman-Filters.md`: 主要涵蓋內容：介紹卡爾曼濾波器 (Kalman Filters) 的原理與應用。

### 個人筆記 (TXT) (4 份)
  - `mynote_GGR_pairs_trading.txt`: 主要涵蓋內容：總結 GGR (Gatev, Goetzmann, Rouwenhorst) 配對交易策略的關鍵點、風險與市場演變。
  - `mynote_parameter_tuning.txt`: 主要涵蓋內容：探討量化策略中參數調優的重要性與相關文獻。
  - `mynote_performance_metrics.txt`: 主要涵蓋內容：介紹量化策略的績效評估指標，包括風險調整後回報和回撤分析。
  - `mynote_risk_management.txt`: 主要涵蓋內容：詳細闡述量化交易策略（特別是統計套利）的風險因子與應對措施。
