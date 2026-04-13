# 實戰避坑：配對交易的四大回測偏誤與風險控制

## Overview
配對交易 (Pairs Trading) 在數學理論上看似完美（透過共整合確保價差均值回歸），但在實務交易中，量化模型往往會遭遇現實市場的嚴酷考驗。本筆記總結了建構統計套利模型時，最常遇到的回測偏誤與執行風險，並提供相應的防禦機制。

## Core Concept 1: 回測環境偏誤 (Backtesting Biases)
在量化回測中，最容易讓策略產生「虛假高報酬」的兩個陷阱：
- **前視偏誤 (Look-ahead Bias)**：在模型中不小心使用了「交易當下尚未發生的數據」。例如，使用當日收盤價來計算交易訊號，並在「當日收盤時」執行交易。實務上，收盤價確定時市場已關閉。
  - *防禦機制*：訊號計算一律平移（Shift）一期，即「用 T-1 日的收盤價計算訊號，於 T 日的開盤價執行交易」。
- **倖存者偏誤 (Survivorship Bias)**：回測數據庫只包含「目前仍在上市」的股票，剔除了中途下市或破產的公司。這會導致模型高估均值回歸的成功率。
  - *防禦機制*：必須購買包含下市股票 (Delisted Data) 的無偏誤歷史資料庫，例如 Compustat 或 CRSP。

> 參考：Chan (2008), *Quantitative Trading*, Ch. 3; Prado (2018), *Advances in Financial Machine Learning*, Ch. 11

## Core Concept 2: 執行摩擦成本 (Friction Costs)
理論模型常忽略交易過程中的損耗，導致實盤績效嚴重偏離回測：
- **滑價 (Slippage)**：下單價格與實際成交價格的落差。在流動性差的標的，或是市場劇烈波動時，滑價會吃掉統計套利的微薄利潤。
  - *量化標準*：對於日成交量 < 10 萬股的低流動性標的，單筆下單超過日均量的 1% 可能造成 > 0.5% 的滑價損耗；對於統計套利 0.3%-0.8% 的預期利潤而言，這是毀滅性的侵蝕。
- **交易成本 (Commission & Borrowing Fees)**：配對交易需要同時「做多」與「放空」。放空需要支付借券費 (Borrow Fee)，且借券費率會隨市場行情波動。
  - *軋空風險 (Short Squeeze)*：2021 年 1 月 GME（GameStop）事件是教科書級案例：大量機構放空 GME，散戶散戶聯合在 Reddit 社群 r/WallStreetBets 發起逼空，使價格在兩週內從 $20 飆升至 $483，放空者承受毀滅性損失，部分對沖基金（如 Melvin Capital）幾近倒閉。

> 參考：Chan (2008), *Quantitative Trading*, Ch. 6

## Core Concept 3: 模型衰退與體制破裂偵測 (Model Decay & Regime Detection)
這是統計套利最致命的風險。兩檔股票的共整合關係並非永恆不變。
- **風險描述**：當其中一家公司發生併購、更換 CEO、或是面臨產業結構轉型時，兩者的價差可能永遠不會回歸均值。如果模型沒有設定停損，將導致無限制的虧損。
- **早期預警：體制偵測 (Regime Detection)**：
  - **Kalman Filter**：以動態貝葉斯方式即時估計價差均值與標準差，當估計值出現結構性漂移時觸發警告。這比固定視窗的 Z-score 更能即時捕捉關係破裂。
  - **Hidden Markov Model (HMM)**：將市場分為「高波動體制」與「低波動體制」等隱藏狀態，訓練 HMM 辨識當前所在體制，僅在對應體制下執行策略，可顯著提升策略的穩健性。

## Core Concept 4: 停損紀律（時間停損 vs. 價格停損）
不可盲目信仰均值回歸，必須設定雙重停損機制：
- **時間停損 (Time-based Stop)**：若價差在開倉後超過 **N 個交易日**（例如 20 天）仍未回歸，無論盈虧一律平倉。長時間不回歸本身就是「共整合關係可能已破裂」的強烈訊號。
- **價格停損 (Price-based Stop)**：當 Z-score 突破 **4.0** 時，代表價差已達歷史極端值，均值回歸的假設在統計上高度存疑，應強制認賠出場，嚴禁攤平加碼。
- *兩者缺一不可*：只設時間停損可能在極端行情中損失過大；只設價格停損可能在震盪市中被反覆小額停損耗盡利潤。

> 參考：Chan (2008), *Quantitative Trading*, Ch. 7; Prado (2018), *Advances in Financial Machine Learning*, Ch. 17

## Source References
1. Ernest P. Chan (2008), *Quantitative Trading: How to Build Your Own Algorithmic Trading Business*. John Wiley & Sons.
2. Marcos Lopez de Prado (2018), *Advances in Financial Machine Learning*. John Wiley & Sons.
3. Rishi K. Narang (2013), *Inside the Black Box: A Simple Guide to Quantitative and High Frequency Trading*. John Wiley & Sons.