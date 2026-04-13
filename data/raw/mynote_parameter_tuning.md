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
- **實務建議**：無絕對最佳值。可考慮使用「半衰期 (Half-life of Mean Reversion)」模型，透過 Ornstein-Uhlenbeck 過程在數學上推導出該配對的理論最佳回歸週期，作為視窗長度的基準。

## Core Concept 2: Z-score 進出場門檻的經驗法則
Z-score 代表目前價差距離歷史均值有幾個標準差。進出場門檻的設定需考量該資產的波動度 (Volatility)。
- **進場訊號 (Entry Threshold)**：
  - 傳統教科書常以 `Z > 2.0` 做空價差、`Z < -2.0` 做多價差。
  - *實務調整*：在低波動市場（如大型公用事業股），`1.5` 可能就已足夠；但在高波動市場（如加密貨幣或科技妖股），可能需要將門檻拉高至 `2.5` 甚至 `3.0` 以避免過早接刀。
- **出場訊號 (Exit Threshold)**：
  - 理論上應在 `Z = 0` (回歸均值) 時獲利了結。
  - *實務調整*：為了提早釋放資金與降低持有風險，許多量化機構會在 `Z = 0.5` 或 `Z = -0.5` 時就分批平倉。
- **停損門檻 (Stop-loss Threshold)**：
  - 極度重要。當 `Z-score` 突破 `3.5` 或 `4.0`，通常暗示底層的共整合關係可能已經破裂。此時不應「攤平」，而應果斷停損。

## Source References
1. Ganapathy Vidyamurthy (2004), *Pairs Trading: Quantitative Methods and Analysis*. John Wiley & Sons.
2. 實務經驗總結：參數應透過 Walk-forward Optimization 進行樣本外測試，避免過度擬合 (Overfitting)。