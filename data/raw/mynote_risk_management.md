# 實戰避坑：配對交易的四大回測偏誤與風險控制

## Overview
配對交易 (Pairs Trading) 在數學理論上看似完美（透過共整合確保價差均值回歸），但在實務交易中，量化模型往往會遭遇現實市場的嚴酷考驗。本筆記總結了建構統計套利模型時，最常遇到的回測偏誤與執行風險，並提供相應的防禦機制。

## Core Concept 1: 回測環境偏誤 (Backtesting Biases)
在量化回測中，最容易讓策略產生「虛假高報酬」的兩個陷阱：
- **前視偏誤 (Look-ahead Bias)**：在模型中不小心使用了「交易當下尚未發生的數據」。例如，使用當日收盤價來計算交易訊號，並在「當日收盤時」執行交易。實務上，收盤價確定時市場已關閉。
  - *防禦機制*：訊號計算一律平移（Shift）一期，即「用 T-1 日的收盤價計算訊號，於 T 日的開盤價執行交易」。
- **倖存者偏誤 (Survivorship Bias)**：回測數據庫只包含「目前仍在上市」的股票，剔除了中途下市或破產的公司。這會導致模型高估均值回歸的成功率。
  - *防禦機制*：必須購買包含下市股票 (Delisted Data) 的無偏誤歷史資料庫。

## Core Concept 2: 執行摩擦成本 (Friction Costs)
理論模型常忽略交易過程中的損耗，導致實盤績效嚴重偏離回測：
- **滑價 (Slippage)**：下單價格與實際成交價格的落差。在流動性差的標的，或是市場劇烈波動時，滑價會吃掉統計套利的微薄利潤。
- **交易成本 (Commission & Borrowing Fees)**：配對交易需要同時「做多」與「放空」。放空需要支付借券費 (Borrow Fee)，且借券費率會隨市場行情波動（甚至可能遭遇強制回補 Short Squeeze）。

## Core Concept 3: 模型衰退與結構性破裂 (Model Decay & Divergence Risk)
這是統計套利最致命的風險。兩檔股票的共整合關係並非永恆不變。
- **風險描述**：當其中一家公司發生併購、更換 CEO、或是面臨產業結構轉型時，兩者的價差可能永遠不會回歸均值。如果模型沒有設定停損，將導致無限制的虧損。
- **防禦機制**：不可盲目信仰均值回歸。實務上必須設定「時間停損」（例如價差超過 20 天未回歸即平倉）與「價格停損」（例如 Z-score 突破 4.0 即強制認賠）。

## Source References
1. Ernest P. Chan (2008), *Quantitative Trading: How to Build Your Own Algorithmic Trading Business*. John Wiley & Sons.
2. Marcos Lopez de Prado (2018), *Advances in Financial Machine Learning*. John Wiley & Sons.