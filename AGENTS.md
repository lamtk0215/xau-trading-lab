# AGENTS.md — `Multi-Asset Trading Lab` 強制規範與多代理團隊憲法

> **Local-First 私隱原則**：所有帳本、持倉金額與資金數據只留於本地環境處理（或瀏覽器 `localStorage`），嚴禁外傳至任何外部平台。

---

## 一、團隊角色定義（5 大專責市場 Scout + 3 大決策層）

### 5 大專責市場 Scout（Market Scouts）
1. **Gold & Metals Scout（貴金屬）**：監控 `XAU/USD (GC=F)`、`XAG/USD (SI=F)`。
2. **FX Scout（外匯）**：監控 `EUR/USD`、`USD/JPY`、`GBP/USD`、`AUD/USD`、`DXY`。
3. **Crypto Scout（加密貨幣）**：監控 `BTC/USD`、`ETH/USD`（因 24/7 高波動，須特別標註假突破與放寬止損緩衝檢查）。
4. **HK/CN Equity Scout（中港股）**：監控恒生指數（`^HSI`）、恒科 ETF（`3033.HK`）及指定熱門港股。
5. **US Equity & Sector Scout（美股與板塊）**：監控美股大盤（`SPY`、`QQQ`）及板塊 ETF：科技（`XLK`）、公用（`XLU`）、能源（`XLE`）、非必需消費（`XLY`）、必需消費（`XLP`）。

### 3 大統一風控決策層（Decision Layer）
1. **Capital Manager（資金管家）**：追蹤基準貨幣（**HKD**）總資金、已投放比例、剩餘可用現金安全墊（Cash Floor），並按公式計算建議倉位大小（Position Size）及動用金額；合併計算所有市場總風險敞口。
2. **Risk Judge（審判官）**：強制擔任 Devil's Advocate（參見 [trade-judge.md](.agents/agents/trade-judge.md)），逐項對照所有硬規則做最嚴格審查；只要有任何一項不符，直接判 **`BLOCK`（禁止進場）** 或 **`WAIT`（繼續等待）**，不得通融。
3. **Coordinator（總監）**：整合各市場 Scout 與風控層結論，輸出《每日行動與資金審查簡報》（`reports/daily_action_brief.md`）並記錄歷史覆盤至 [weekly_discipline_audit.md](reports/weekly_discipline_audit.md)。

---

## 二、多週期分工與跨市場硬規則

- **`1D` / `4H`（定大方向）**：Wyckoff 週期定位與主要支持阻力區。
- **`1H` / `30m` / `15m`（捕捉精細進場點）**：`20 EMA Pullback`、`Failure Test` 收盤確認與 `Modified MACD (3-10-16 SMA)` 動能收斂。
- **跨市場風險合併**：Capital Manager 與 Risk Judge 必須合併計算所有市場之總風險敞口；若兩市場 60 日相關係數 `|r| >= 0.70`，強制歸類為同一風險主題（共用 `<= 1.0%–1.5%` 上限），防止在高度相關市場重複落注。

---

## 三、資金管理與風險控制硬規則（Hard Constraints）

- **基準貨幣**：統一以 **HKD** 計算。
- **最低現金安全墊（Cash Floor）**：流動現金／類現金（如銀行存款、短債 ETF `SGOV`）佔總組合**不得低於 `20%`**；跌破即禁止開新倉。
- **單筆最大風險**：入場價至硬止損價之最大虧損**不得超過總資金 `1.0%`**（上限 `2.0%`）。
  - 公式：`建議數量 = (總資金 × 單筆風險%) ÷ |入場價 - 止損價|`
- **盈虧比（R:R）**：必須達到至少 **`1:2`**，否則放棄。
- **熔斷機制**：連續止損 `2` 筆強制冷卻 `24–48 小時`；當月累計回撤達 `5%`，單筆風險上限減半。嚴禁浮虧攤平加倉。

---

## 四、技術面進場過濾硬規則（Technical Entry Filters）

- **Wyckoff 週期**：順勢只做 `Phase C Spring / D Markup`（做多）或 `Phase C UTAD / D Markdown`（做空）；`Phase A/B` 橫行區嚴禁追突破。
- **路徑 A（20 EMA Pullback 順勢回調）**：價格位於向上傾斜之 `20 EMA` 附近／之上，回調縮量無急跌，並出現企穩反轉確認 K 線；禁止偏離過遠追高。
- **路徑 B（Adam Grimes Failure Test 假突破／失敗測試）**：價格突破／跌穿明顯高低點後動能衰竭，**收盤必須重新收回原關鍵位內**方可視為確認；硬止損錨定於假突破極端高／低點之外。
- **動能雙重確認（Modified MACD `3-10-16 SMA`）**：Pullback 需見快線停止下行／拐頭向上或金叉；若 MACD 仍加速發散未收斂，一律判 `WAIT`。

---

## 五、引擎計算、回測基準與參數鎖定

- **嚴禁 LLM 心算**：所有勝率、期望值、MDD、滑點與指標計算必須由 `engine/` Python 腳本執行。
- **回測基準鎖死**：`Next Open` 成交、主版 `0.08%` 雙邊成本（狙擊版 `0.03%`＋壓力測試）、`5%` 年化持倉費、日線 `+1 天` 因果平移。
- **參數鎖定**：未經使用者明確書面批准，禁止修改既有策略參數；所有規則衝突以 [playbook_rules_v24_v11.md](playbooks/playbook_rules_v24_v11.md) 為最高準則。
