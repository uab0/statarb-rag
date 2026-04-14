# 參數調校藝術：Z-score 與移動視窗 (Rolling Window) 的最佳實踐

## Overview
在配對交易中，將兩檔標的的價差 (Spread) 標準化為 Z-score 幾乎是業界標準作法。然而，Z-score 的計算高度依賴「移動視窗 (Rolling Window)」的長度，且進出場的門檻值 (Thresholds) 需要根據不同市場的微結構進行動態調整，切忌將參數寫死。

## Core Concept 1: 移動視窗 (Rolling Window) 的權衡
移動視窗決定了模型計算「歷史均值」與「標準差」的樣本區間。
- **短視窗 (例如 15 - 20 天)**：
  - *優勢*：對市場近期的變化反應極快，交易頻率較高，資金周轉率好。
  - *劣勢*：容易受到短期市場雜訊 (Noise) 干擾，產生大量假訊號 (False Signals)，導致頻繁進出且手續費侵蝕利潤。
- **長視窗 (例如 60 - 90 天)**：
  - *優勢*：均值計算較為穩定，捕捉到的是真正具有統計顯著性的結構性乖離。
  - *劣勢*：反應遲鈍，可能錯過短暫的套利機會；且若市場發生體制轉換 (Regime Shift)，長視窗需要很久才能適應新常態。
- **實務建議（半衰期推導）**：無絕對最佳值。可透過 Ornstein-Uhlenbeck (OU) 過程，在數學上推導出該配對的理論最佳回歸週期作為視窗基準。OU 過程的半衰期公式為：

  $$\tau_{1/2} = \frac{\ln(2)}{\kappa}$$

  其中 $\kappa$ 為 OU 方程式 $dX_t = \kappa(\mu - X_t)dt + \sigma dW_t$ 中的均值回歸速度參數，可透過對價差序列做 OLS 回歸估計得出。

> 參考：Vidyamurthy (2004), *Pairs Trading*, Ch. 4; Ernie Chan (2013), *Algorithmic Trading*, Ch. 2

## Core Concept 2: Z-score 進出場門檻的經驗法則
Z-score 代表目前價差距離歷史均值有幾個標準差。進出場門檻的設定需考量該資產的波動度 (Volatility)。
- **進場訊號 (Entry Threshold)**：
  - 傳統教科書常以 `Z > 2.0` 做空價差、`Z < -2.0` 做多價差。
  - *實務調整*：在低波動市場（如大型公用事業股），`1.5` 可能就已足夠；但在高波動市場（如加密貨幣或科技妖股），可能需要將門檻拉高至 `2.5` 甚至 `3.0` 以避免過早接刀。
  - *台灣市場實例*：0050（元大台灣50）與 006208（富邦台50）為高度共整合的 ETF 配對，因波動度低，入場門檻通常設於 `Z = 1.5` 即可取得足夠的統計優勢。
- **出場訊號 (Exit Threshold)**：
  - 理論上應在 `Z = 0` (回歸均值) 時獲利了結。
  - *實務調整*：為了提早釋放資金與降低持有風險，許多量化機構會在 `Z = 0.5` 或 `Z = -0.5` 時就分批平倉。
- **停損門檻 (Stop-loss Threshold)**：
  - 極度重要。當 `Z-score` 突破 `3.5` 或 `4.0`，通常暗示底層的共整合關係可能已經破裂。此時不應「攤平」，而應果斷停損。

> 參考：Vidyamurthy (2004), *Pairs Trading*, Ch. 6

## Core Concept 3: Walk-forward Optimization（樣本外驗證）
Walk-forward Optimization 是避免參數過度擬合 (Overfitting) 的核心手段，其做法如下：
1. 將歷史資料分為多個「訓練窗口 (In-Sample)」與「驗證窗口 (Out-of-Sample)」。
2. 在訓練窗口中搜尋最佳參數（如視窗長度、入場門檻）。
3. 將最佳參數套用於緊接其後的驗證窗口，記錄真實績效。
4. 滾動重複此過程，統計所有驗證窗口的綜合績效，作為策略真實能力的代理指標。

- *警告*：若直接搜尋全樣本最佳參數，幾乎必然產生回測過擬合，在樣本外表現往往慘不忍睹。

> 參考：Chan (2013), *Algorithmic Trading*, Ch. 3; Prado (2018), *Advances in Financial Machine Learning*, Ch. 11

## Source References
1. Ganapathy Vidyamurthy (2004), *Pairs Trading: Quantitative Methods and Analysis*. John Wiley & Sons.
2. Ernest P. Chan (2013), *Algorithmic Trading: Winning Strategies and Their Rationale*. John Wiley & Sons.
3. Marcos Lopez de Prado (2018), *Advances in Financial Machine Learning*. John Wiley & Sons.