# 論文精讀：GGR 配對交易經典模型 (Pairs Trading: Performance of a Relative-Value Arbitrage Rule)

## Overview
在量化金融領域，Gatev, Goetzmann, 和 Rouwenhorst (簡稱 GGR) 於 2006 年發表的這篇論文被譽為「配對交易聖經」。該研究透過純統計的「距離法 (Distance Method)」，在不依賴任何經濟學基本面分析的情況下，於美國股市中實證了相對價值套利 (Relative-Value Arbitrage) 策略能產生穩定且具備統計顯著性的超額報酬。

## Core Concept 1: 距離法 (The Distance Method) 與價格標準化
GGR 模型的核心在於尋找歷史價格走勢極度貼合的股票對，而非依賴產業分類。
- **標準化價格 (Normalized Prices)**：為了公平比較不同價位的標的，必須將股價轉換為「累積總報酬指數 (Cumulative Total Return Index)」，通常將起始點設為 1，以消除絕對價格高低的影響。
- **價格平方差總和 (Sum of Squared Deviations, SSD)**：計算潛在配對的歷史差距，公式為 $SSD = \sum (P_{i,t} - P_{j,t})^2$。尋找在一段期間內 SSD 最小的配對，代表兩者的歷史走勢高度重合。

> 參考：Gatev et al. (2006), *Review of Financial Studies*, Sec. 2.1

## Core Concept 2: 兩階段實作流程 (Two-Stage Process)
論文定義了配對交易最標準的實作框架，分為「形成期」與「交易期」：
- **形成期 (Formation Period)**：使用過去 12 個月的歷史每日收盤價，計算所有可能配對的 SSD，並挑選出 SSD 最小的 Top 20 對股票作為交易池。此階段旨在確認長期的統計關聯性。
- **交易期 (Trading Period)**：在接下來的 6 個月內監控這選出的 20 對股票的價差。
- **進出場訊號**：
  - *進場*：當標準化價差擴大超過歷史平均值的 **2 個標準差 (2 Standard Deviations)** 時，做空相對高估的股票，同時做多相對低估的股票。
  - *出場*：當價差重新交叉（歸零）或 6 個月交易期結束時，強制平倉結清。

> 參考：Gatev et al. (2006), *Review of Financial Studies*, Sec. 2.2

## Core Concept 3: 市場中性與流動性補償
- **市場中性 (Market Neutrality)**：實證結果顯示，該策略在 1962 年至 2002 年間產生了約 11% 的年化超額報酬。更重要的是，由於同時持有一長一短的對沖部位，策略的獲利與大盤 (如 S&P 500) 的整體漲跌幾乎沒有相關性，Beta 值趨近於零，這使其成為極佳的避險基金策略。
- **流動性補償 (Liquidity Provision)**：論文進一步指出，配對交易者的獲利本質上是來自於「為市場提供流動性」的補償，特別是在價差極端擴大、市場恐慌或缺乏流動性時進場逆勢操作所賺取的風險溢酬。

> 參考：Gatev et al. (2006), *Review of Financial Studies*, Sec. 4 & 5

## Core Concept 4: 發散風險與模型限制
- **發散風險 (Divergence Risk)**：此策略極度依賴「均值回歸」假設。若兩家公司的相關性因結構性因素（如併購、產業轉型、破產）而永久破裂，價差將不會收斂，此時若沒有嚴格的停損機制，將導致策略產生巨大虧損。
- **交易成本影響**：頻繁的進出場會產生高昂的手續費與滑價 (Slippage)。論文指出，雖然扣除預估交易成本後仍有獲利，但利潤空間會被大幅壓縮。且隨著市場運算效率提高，單純基於距離法的套利空間正在逐年縮減。

> 參考：Gatev et al. (2006), *Review of Financial Studies*, Sec. 3.4 & 6

## Source References
1. Evan Gatev, William N. Goetzmann, K. Geert Rouwenhorst (2006). *Pairs Trading: Performance of a Relative-Value Arbitrage Rule*. The Review of Financial Studies, Volume 19, Issue 3, Pages 797–827.