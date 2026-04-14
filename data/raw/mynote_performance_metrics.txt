# 量化策略績效解讀：除了報酬率，我們還看什麼？(Tearsheet 分析)

## Overview
評估一個量化交易策略（包含配對交易）的優劣，絕對不能只看「年化報酬率 (Annualized Return)」。高報酬往往伴隨著極端的高風險。在機構投資者眼中，一份專業的績效報告 (Tearsheet) 必須全面展示風險調整後的回報 (Risk-adjusted Return) 以及資金回撤的耐受度。

## Core Concept 1: 風險調整後報酬 (Risk-Adjusted Return Metrics)
- **夏普指標 (Sharpe Ratio)**：
  - *定義*：每承受一單位總風險（標準差），能產生多少超額報酬（扣除無風險利率後）。

    $$\text{Sharpe Ratio} = \frac{R_p - R_f}{\sigma_p}$$

    其中 $R_p$ 為策略報酬率，$R_f$ 為無風險利率（如美國短期公債殖利率），$\sigma_p$ 為報酬的標準差。
  - *年化換算*：若以日頻資料計算，年化夏普 = 日頻夏普 × $\sqrt{252}$（252 為美股交易日數；台股約 248 天）。
  - *解讀*：在日頻量化策略中，Sharpe Ratio > 1.0 通常被視為及格，> 2.0 為優秀。但需注意，夏普指標假設報酬呈現常態分配，這在金融市場中經常失真（因市場具有肥尾效應 Fat Tails）。

- **索提諾指標 (Sortino Ratio)**：
  - *定義*：類似夏普指標，但分母的風險只計算「下行標準差 (Downside Deviation)」，即只懲罰負向波動。

    $$\text{Sortino Ratio} = \frac{R_p - R_f}{\sigma_{down}}$$

    其中 $\sigma_{down} = \sqrt{\frac{1}{N}\sum_{t} \min(R_t - R_f, 0)^2}$
  - *解讀*：因為投資人只害怕下跌，不怕上漲。因此在評估具有非對稱報酬特徵的策略時，Sortino Ratio 比 Sharpe Ratio 更具參考價值。

> 參考：Haugen (2001), *Modern Investment Theory*, Ch. 7; QuantStats library documentation

## Core Concept 2: 最大回撤 (Maximum Drawdown, MDD)
- **定義**：在特定歷史期間內，資金曲線從「最高峰」跌落到「最低谷」的最大跌幅百分比。

  $$\text{MDD} = \frac{\text{Trough Value} - \text{Peak Value}}{\text{Peak Value}} \times 100\%$$

- **實務意義**：MDD 是衡量策略「心魔」的關鍵指標。如果一個配對交易策略的歷史 MDD 高達 40%，這意味著在實盤運行中，投資人必須忍受資產近乎腰斬的煎熬而不放棄策略。
- **配對交易的標準**：作為一種市場中性 (Market Neutral) 策略，配對交易的核心訴求是穩定。實務上，通常會期望將 MDD 控制在 10% 到 15% 之間。若 MDD 過大，代表模型可能在單邊暴跌市中失去了中性保護。

> 參考：Prado (2018), *Advances in Financial Machine Learning*, Ch. 14

## Core Concept 3: 勝率 (Win Rate) vs. 盈虧比 (Payoff Ratio)
- **勝率**：獲利交易次數佔總交易次數的比例。配對交易因具備均值回歸特性，勝率通常較高（常在 55% - 65% 之間）。
- **盈虧比**：平均每次獲利的金額 / 平均每次虧損的金額。
- **數學期望值**：策略長期能否獲利，取決於：

  $$E = \text{Win Rate} \times \text{Average Gain} - (1 - \text{Win Rate}) \times \text{Average Loss}$$

- **解讀迷思**：高勝率不代表一定賺錢。如果一個配對策略勝率 70%，但因為沒有嚴格設定停損，導致盈虧比僅有 0.3（賺都是賺芝麻，賠一次賠一棟房），長期下來期望值仍可能為負。優良的策略必須在勝率與盈虧比之間取得數學期望值為正的平衡。

> 參考：Haugen (2001), *Modern Investment Theory*

## Core Concept 4: 卡瑪指標 (Calmar Ratio)
- **定義**：年化報酬率除以最大回撤，衡量單位回撤所能產生的年化收益。

  $$\text{Calmar Ratio} = \frac{\text{Annualized Return}}{\left|\text{MDD}\right|}$$

- **解讀**：Calmar Ratio > 1.0 表示策略每承受 1% 的最大回撤，至少能換來 1% 的年化報酬，是機構評估配對交易策略時最常用的綜合指標之一。
- **與夏普的互補性**：夏普指標衡量的是「波動度」帶來的風險，Calmar 衡量的是「極端虧損」帶來的風險，兩者搭配使用才能對策略風貌有完整認識。

> 參考：Young (1991), *Journal of Futures Markets*; QuantStats library documentation

## Source References
1. Robert A. Haugen (2001), *Modern Investment Theory*. Prentice Hall.
2. Marcos Lopez de Prado (2018), *Advances in Financial Machine Learning*. John Wiley & Sons.
3. QuantStats Library (Python): https://github.com/ranaroussi/quantstats — 取代已停止維護的 Pyfolio，提供完整 Tearsheet 生成功能。
4. Terry W. Young (1991), "Calmar Ratio: A Smoother Tool". *Futures Magazine*.