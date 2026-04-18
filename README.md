# Build Your Personal RAG — 統計套利與配對交易 (Statistical Arbitrage & Pairs Trading)

---

## 1. 專案簡介

### 選題動機

統計套利 (Statistical Arbitrage) 是量化金融中最經典的中性策略之一。本專案選擇此主題，是因為它橫跨**統計理論**（共整合、OU 過程）、**程式實作**（Python 回測框架）與**風險管理**（結構性斷裂、回測偏誤）三大面向，非常適合用來檢驗 RAG 系統對多類型知識的萃取能力。

### 資料規模

| 指標 | 數值 |
|------|------|
| 原始文件數 | 58 份 |
| 支援格式 | `.md` (52)、`.pdf` (2)、`.txt` (4) |
| 資料來源 | Hudson & Thames (ArbitrageLab) 文件、QuantRocket 課程講義、arXiv 學術論文、個人學習筆記 |
| 知識涵蓋 | 共整合、OU 過程、距離法、Copula、ML 配對選擇、風險管理、績效評估 |

> **關於 PDF 數量**：配對交易領域的經典論文（如 GGR 2006）多為早期掃描 PDF，現有 PDF 解析器無法擷取文字（需使用 OCR），因此改為手動閱讀後改寫為個人筆記（`.txt`）。僅較新的 arXiv 論文為原生數位 PDF，可被工具正常解析。

### 技術選型摘要

- **Vector DB**：`pgvector` (PostgreSQL 擴充，Docker 部署)
- **Embedding**：本地 `sentence-transformers` (`paraphrase-multilingual-MiniLM-L12-v2`，384 維)
- **LLM**：透過 `LiteLLM` 統一介面呼叫 (支援 `gemini-2.5-flash`、`gemma4` 等)
- **Retrieval**：Hybrid Search (Dense + BM25 Sparse) 搭配 RRF (Reciprocal Rank Fusion)

---

## 2. 系統架構

```mermaid
flowchart LR
    %% 極簡樣式：僅此一行，全域套用深灰底+白字，解決深淺色模式的對比度問題
    classDef default fill:#334155,stroke:#94A3B8,stroke-width:2px,color:#fff,rx:4px,ry:4px

    subgraph P1 [1. 資料管線]
        A["data/raw/<br/>(.md .pdf)"] --> B["data_update.py<br/>(清理+Chunk)"] --> C["Embedding<br/>Model"]
    end

    subgraph P2 [2. 檢索核心]
        C --> D[("pgvector<br/>(Docker)")] --> E["rag_query.py<br/>(Hybrid Search)"]
    end

    subgraph P3 [3. 應用產出]
        E --> F{"LiteLLM<br/>(統一介面)"} --> G["skill_builder.py<br/>(知識萃取)"] --> H[["skill.md<br/>(技能文件)"]]
    end
```

### 資料流程

1. **Ingestion**：`data_fetcher.py` 從 GitHub 抓取原始檔案（RST/ipynb 轉 Markdown）→ `data_update.py` 讀取 `data/raw/` → 統一轉 Markdown → 二階段 Chunking → Embedding → 寫入 `pgvector`
2. **Query**：`rag_query.py` 接收使用者問題 → Hybrid Search (Dense + Sparse) → RRF 融合排序 → LLM 生成含引用的回答
3. **Skill Build**：`skill_builder.py` 自動提出 5 個全域問題 → RAG 萃取知識精華 → 分 3 段呼叫 LLM → 合併產出 `skill.md`

---

## 3. 設計決策 (Design Decisions)

### 3.1 Chunking 策略：二階段切割 + chunk_size=800

**做法**：採用兩階段 Chunking Pipeline：
1. **Stage 1 — `MarkdownHeaderTextSplitter`**：依 Markdown 標題 (`#`/`##`/`###`) 做語意分割，保留標題作為 metadata
2. **Stage 2 — `RecursiveCharacterTextSplitter`**：對過長的段落做二次切割，設定 `chunk_size=800`、`chunk_overlap=160`

**為何 `chunk_size` 調高至 800（而非課程建議的 300）**：
- 本專案資料含大量**程式碼區塊**（如 QuantRocket 講義中的 Python 回測程式碼）和**數學公式推導**（如 OU 過程的 SDE）。`chunk_size=300` 會將一段完整程式碼截斷為 2-3 個碎片，嚴重破壞語意連貫性
- 800 字元 ≈ 200-250 English tokens。搭配 `top-k=10`，送入 LLM 的總 context 約 2,500 tokens，遠低於任何現代模型的 8K+ context window
- `chunk_overlap=160`（為課程建議的 20%）確保跨 chunk 邊界的上下文不會斷裂

### 3.2 Embedding 模型：sentence-transformers 本地模型

**選用**：`paraphrase-multilingual-MiniLM-L12-v2`（384 維）

**理由**：
- **完全免費、離線執行**：無需 API Key，首次下載模型（~420MB）後可完全離線運作
- **多語言支援（核心考量）**：本專案資料以英文為主，但使用者（我）日常習慣以**中文提問**。若選用僅支援英文的模型，中文 query 的 embedding 將無法正確捕捉語意，導致檢索失敗。此模型支援 50+ 語言，確保中英混合場景下的檢索品質
- **體積與效能的平衡**：384 維向量在 pgvector 中的索引效能優異，且 embedding 速度在 CPU 上也足夠快（58 份文件約 30 秒完成）

### 3.3 Vector DB：pgvector

**理由**：
- **SQL 能力**：支援 `WHERE` 條件過濾 metadata（如依 `category` 或 `source` 篩選），未來可擴展為 metadata-aware retrieval
- **Hybrid Search 原生支援**：PostgreSQL 內建 `tsvector` / `ts_rank_cd`，可直接在同一資料庫內實現 BM25 近似的 Full-Text Search，無需額外部署 Elasticsearch
- **業界標準**：pgvector 是目前生產環境 RAG 系統最常見的選擇之一，學習價值高
- **Docker 一鍵啟動**：透過 `docker-compose.yml` 標準化部署，助教無需手動設定

### 3.4 Retrieval 策略：Hybrid Search + RRF

**做法**：`rag_query.py` 中實作了 Hybrid Search，融合兩種檢索方式：
1. **Dense Search**：將 query embedding 與 chunk embedding 做 cosine similarity，取 top-60
2. **Sparse Search**：利用 PostgreSQL 內建 `tsvector` 做 Full-Text Search (BM25 近似)，取 top-60
3. **RRF Fusion**：以 `score = 1/(60+rank_dense) + 1/(60+rank_sparse)` 融合兩者排名，最終取 top-k

**為何需要 Hybrid Search**：
- 金融專有名詞（如 `ADF Test`、`Engle-Granger`、`2-sigma`）在純語意檢索中可能匹配度不高，但在關鍵字檢索中能精確命中
- RRF 融合能兼顧語意相似度與關鍵字精確度，顯著提升 Retrieval 品質

**Lost in the Middle 緩解**：將 top-k chunks 以「最相關放首尾」的方式重新排序，避免 LLM 忽略中間位置的重要 context。

### 3.5 Query Expansion（查詢展開）

**做法**：在檢索前使用 LLM 將使用者問題展開為 2 個不同角度的子查詢，再對原始問題 + 2 個子查詢各自執行 Hybrid Search，最後用二次 RRF 融合所有結果：

```
使用者問題: "配對交易的風險有哪些？"
  → 子查詢 1: "均值回歸假設失效與結構性斷裂的具體情境"
  → 子查詢 2: "配對交易策略的風險度量指標與防禦機制"
```

**效果**：單一問題可能只匹配到部分相關 chunks，展開後能從多個角度覆蓋更多知識片段，顯著提升 recall。

**成本控制**：
- 展開僅多呼叫 1 次 LLM（~100 tokens output），延遲增加約 2-3 秒
- 可用 `--no-expand` 停用（用於低延遲場景或 API 額度不足時）
- 若展開失敗（如 API 錯誤），自動降級為原始單查詢模式

### 3.6 Prompt Engineering

**System Prompt 設計原則**：
1. **角色鎖定**：「你是一位統計套利與配對交易的領域專家」
2. **強制引用**：要求 LLM 以 `[來源: 檔名 (標題)]` 格式標註每段回答的出處
3. **防幻覺指令**：「若知識庫中沒有相關資訊，必須回答『目前知識庫中無此資訊』，不得捏造」

### 3.7 Metadata Enrichment（財金類別萃取）

**做法**：`data_update.py` 中實作了 `extract_category()` 關鍵字掃描器，為每個 chunk 自動標上領域分類標籤：

| 分類 | 觸發關鍵字範例 | 說明 |
|------|----------------|------|
| `Risk` | risk, drawdown, VaR, volatility | 風險管理相關 |
| `Signal` | signal, threshold, z-score, trade | 交易訊號相關 |
| `Theory` | cointegration, ornstein-uhlenbeck, model | 理論模型相關 |
| `General` | 預設 | 未匹配任何類別 |

此標籤存入 pgvector 並在 `rag_query.py` 的回答中顯示，強化 LLM 對內容屬性的認知，並為未來實作 metadata-aware retrieval 預留擴充點。

### 3.8 特化版文字清理管線

`data_update.py` 中的 `clean_markdown()` 函數針對各類源檔的雜訊進行深度清理：
- **移除超長網址**：避免單一 URL 佔用 100+ 字元稀釋 chunk 語意
- **壓平連續空行**：清理多餘空白，提升 embedding 向量純度
- **PDF 截斷低價值段落**：自動偵測並截斷 References / Bibliography / Appendix 等對 RAG 無意義的尾部內容

**PDF 解析器選用**：使用 `pymupdf4llm` 而非課程建議的解析器。其優勢在於輸出保留 Markdown 標題層級（`#`/`##`/`###`），與 Stage 1 的 `MarkdownHeaderTextSplitter` 完美搭配，實現「解析即保留語意結構」的一條龍流程。

### 3.9 Idempotency（冪等性）與增量更新

**機制**：
- `data_update.py` 對每個原始檔案計算 **MD5 Hash**，並將 hash 存入 pgvector 的 `source_hash` metadata 欄位
- **預設模式（增量更新）**：比對 DB 中的 hash。若未變更則跳過，若已變更則先刪除舊 chunks 再寫入新 chunks
- **`--rebuild` 模式**：清空 `data/processed/` 資料夾 + 清空 pgvector 所有資料，完全重建索引
- 此設計保證：無論執行幾次，DB 中的資料永遠精確反映 `data/raw/` 的最新狀態

### 3.10 skill_builder.py 問題設計邏輯

**5 個全域問題的設計**：

| # | 面向 | 問題摘要 | 設計意圖 |
|---|------|---------|---------|
| Q1 | 理論骨幹 | Cointegration、OU Process、ADF 等核心模型 | 萃取 Core Concepts 素材 |
| Q2 | 實戰流程 | Formation → Spread → Signal → Exit 完整 Pipeline | 萃取 Methodology 素材 |
| Q3 | 前沿演進 | Copula、ML、Neural Network、Optimal Transport | 萃取 Key Trends 素材 |
| Q4 | 風控面向 | 均值回歸失效、結構性斷裂、p-hacking | 萃取 Knowledge Gaps 素材 |
| Q5 | 實體索引 | GGR 2006、ArbitrageLab、QuantRocket | 萃取 Key Entities 素材 |

**Chunked Generation（分段生成）**：
- 將 `skill.md` 的生成拆為 3 次獨立 API Call，每次只產出 2-3 個 section，避免單次 output 過長導致 Timeout
- 各段獨立重試（指數退避），若某段失敗不需從頭來過

**程式化 Source References**：
- Source References 不依賴 LLM retrieval（會漏檔），而是由程式碼掃描 `data/raw/` 目錄動態產生完整檔案清單
- LLM 只負責為每個檔案補上內容描述

### 3.11 Multi-turn 對話記憶

`rag_query.py` 的互動模式支援**多輪對話**，保留最近 5 輪 (10 條 messages) 的對話歷史：
- 歷史只存原始 Q&A（不含 retrieved chunks），避免 token 爆炸
- 超過 5 輪自動截斷最舊的對話，保持 context 精簡
- 支援追問式查詢，如：先問「什麼是共整合？」→ 再問「它跟 OU 過程的區別是什麼？」

---

## 4. 環境設定與執行方式

> **重要**：請依照以下步驟逐行執行。本專案開發環境為 **Python 3.12.6**，建議使用 Python 3.10 以上版本。

### 4-1. 建立虛擬環境

```bash
# 1. 確認 Python 版本（需 >= 3.10）
python3 --version

# 2. 建立虛擬環境
python3 -m venv .venv

# 3. 啟動虛擬環境
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\activate           # Windows

# 4. 安裝套件
pip install -r requirements.txt
```

> `requirements.txt` 已指定 `--extra-index-url https://download.pytorch.org/whl/cpu`，確保 PyTorch 安裝 CPU 版本（~200MB），避免下載到數 GB 的 CUDA 版本。

### 4-2. 設定環境變數

```bash
# 5. 複製環境變數範本
cp .env.example .env

# 6. 編輯 .env，填入助教提供的 LiteLLM API Key 與 Base URL
# LITELLM_API_KEY=your_actual_key
# LITELLM_BASE_URL=https://litellm.netdb.csie.ncku.edu.tw
```

### 4-3. 啟動 Vector DB

```bash
# 7. 啟動 pgvector（需要 Docker）
docker compose up -d

# 8. 確認啟動成功（等待約 10 秒讓 healthcheck 通過）
docker compose ps
# 應顯示 pgvector 狀態為 running (healthy)
```

### 4-4. 執行 RAG 系統

```bash
# 9. 全量重建索引（首次執行必須加 --rebuild）
python data_update.py --rebuild

# 10. 測試 RAG 問答（單次查詢）
python rag_query.py --query "什麼是共整合？它在配對交易中如何使用？"

# 11. 進入互動式對話模式
python rag_query.py

# 12. 生成 Agent Skill 文件
python skill_builder.py --output skill.md --model openai/gemini-2.5-flash
```

---

## 5. 資料來源聲明 (Data Sources Statement)


| 來源名稱 | 類型 | 數量 | 授權 / 合規依據 |
|----------|------|------|----------------|
| [Hudson & Thames — ArbitrageLab 文件](https://github.com/hudson-and-thames/arbitragelab/tree/master) | Markdown | 34 份 | BSD 3-Clause License（開源專案文件） | 
| [QuantRocket — Quant Finance Lectures](https://github.com/quantopian/zipline) | Markdown | 18 份 | Apache License 2.0（改編自 Quantopian 公開教材） |
| [arXiv 學術論文](https://arxiv.org/) | PDF | 2 份 | arXiv.org perpetual non-exclusive license (公開開放獲取論文) |
| 個人學習筆記 | TXT | 4 份 | 個人著作 |

> **關於 `pymupdf4llm`**：本專案使用 `pymupdf4llm`（底層依賴 `PyMuPDF`）進行 PDF 轉 Markdown。`PyMuPDF` 採用 AGPL-3.0 授權，在學術作業場景下使用無合規問題。

---

## 6. 系統限制與未來改進

### 目前已知限制

| 限制 | 說明 |
|------|------|
| **Embedding 模型輸入截斷** | `paraphrase-multilingual-MiniLM-L12-v2` 的 `max_seq_length` 為 128 tokens。而 `chunk_size=800` 字元 ≈ 200-250 tokens，意味著每個 chunk 約有 40-50% 的尾部內容在 embedding 時被截斷，僅影響 Dense Search 的向量精度。但因 Stage 1 Chunking 已將標題前置（主題關鍵字在前 128 tokens 內），且 Hybrid Search 中的 BM25 不受此限制，整體影響有限 |
| **Sparse Search 中文分詞限制** | PostgreSQL `tsvector` 使用 `'simple'` 配置，僅依空白與標點切分。中文無空白分隔，整句會被當成單一「詞」，導致 Full-Text Search 對中文幾乎無效。然而 PostgreSQL 無內建中文分詞，需額外安裝 `pg_jieba` 等擴充。本專案中文資料僅佔 7%（4/58），中文檢索主要依賴 Dense Search（多語言 embedding 已可處理） |
| **知識庫偏學術視角** | 資料以學術論文與教學文件為主，缺乏實盤交易記錄與 live trading 數據，對策略容量 (capacity) 等實務問題的覆蓋不足 |
| **Chunked Generation 架構限制** | `skill.md` 的 3 段生成各自獨立呼叫 LLM，段落之間缺乏交叉參照，可能導致跨 section 的內容重疊或邊界模糊（如 Core Concepts 與 Key Entities 的分界）。此架構最初為解決伺服器 timeout 而設計，但保留因其每段注意力更集中且可單獨重試 |
| **Source References 日期不完整** | 僅 arXiv 論文有明確發表日期；Hudson & Thames 與 QuantRocket 文件為 GitHub 開源專案教學檔，無正式發表日期 |

### 未來改進方向

1. **Cross-Encoder Reranker**：在 RRF 排序之後加入精排層，使用 Cross-Encoder 模型（如 `cross-encoder/ms-marco-MiniLM-L-6-v2`）對 top-20 候選 chunks 做逐一交叉比對打分，再取 top-k。與 bi-encoder（目前的 embedding 模型）相比，Cross-Encoder 能同時看到 query 和 chunk 的完整文字，捕捉更精細的語意匹配，但運算成本較高（每次需推論 20 次）。此改進預期能顯著提升「概念相近但用詞不同」場景下的檢索精確度
2. **Metadata-Aware Retrieval**：利用 pgvector 的 SQL 能力，支援 `WHERE category = 'Theory'` 等條件過濾，實現更精準的檢索
3. **Multi-hop Reasoning**：實作 iterative retrieval，讓 LLM 能根據第一輪回答再發起第二輪檢索，解答需要跨文件推理的問題
4. **中文分詞強化**：在 Docker image 中安裝 `pg_jieba` 擴充，使 PostgreSQL `tsvector` 原生支援中文分詞，提升中文筆記的 Sparse Search 品質
5. **Agentic Workflow**：將 `skill_builder.py` 升級為具有 planning + reflection 能力的 Agent，自動評估產出品質並迭代改進