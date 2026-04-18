"""
skill_builder.py — Agent Skill 文件自動生成器

功能：系統性萃取知識庫核心洞察，產生 Agent 可讀的 skill.md 技能文件
設計決策：
  - Chunked Generation：將 skill.md 拆為 3 段分批生成，避免 LLM Timeout
  - Domain-Specific Questions：5 個針對「統計套利」設計的尖銳問題
  - Retry with Backoff：對 LLM API Call 加入指數退避重試
"""

import os
import sys
import time
import argparse
from pathlib import Path
from datetime import date
from dotenv import load_dotenv
import psycopg2
from sentence_transformers import SentenceTransformer
from litellm import completion

# 共用的檢索函數（直接複用從 rag_query 寫好的高階 RRF 檢索）
from rag_query import retrieve


# ============================================================
# 常數與設定
# ============================================================

MAX_RETRIES = 3          # LLM API 最大重試次數
RETRY_BASE_DELAY = 10    # 重試基底延遲（秒）
TODAY = date.today().isoformat()  # 用於 Metadata 自動填入日期


# ============================================================
# 針對「統計套利與配對交易」設計的 5 個尖銳全域問題
# 設計邏輯：
#   Q1 — 理論骨幹：核心數學模型與統計檢定
#   Q2 — 實戰流程：從選股到進出場的完整 Pipeline
#   Q3 — 前沿演進：ML/DL 如何改造傳統方法
#   Q4 — 風控面向：真實交易中的風險與崩壞模式
#   Q5 — 實體索引：關鍵人物、論文、工具盤點
# ============================================================

GLOBAL_QUESTIONS = [
    # Q1: 理論骨幹 — 聚焦數學基礎與統計檢定方法
    (
        "知識庫中涵蓋了哪些核心的統計模型與檢定方法？"
        "請詳細說明 Cointegration (如 Engle-Granger、Johansen)、"
        "Ornstein-Uhlenbeck (OU) 過程、ADF/KPSS 單根檢定、"
        "Hurst Exponent 與 Half-Life 等概念的定義、數學基礎與適用場景。"
    ),
    # Q2: 實戰 Pipeline — 從配對選取到進出場
    (
        "建構一套完整的配對交易策略，從 Formation Period 的配對篩選"
        "到 Trading Period 的進出場，標準流程有哪些步驟？"
        "請涵蓋：距離法 (Distance Approach)、Spread 建構方式 (價差/對數比率)、"
        "Z-Score 與 Bollinger Bands 等交易訊號門檻設定 (如 2σ 觸發)、"
        "以及 Hedge Ratio 的估計方法 (OLS/TLS/Kalman Filter)。"
    ),
    # Q3: 前沿演進 — ML/DL/Copula 等進階方法
    (
        "相較於傳統的距離法或共整合方法，目前有哪些進階或新興的研究趨勢？"
        "請說明 Copula-based approach、ML-based pairs selection "
        "(如 OPTICS 聚類)、Neural Network spread modeling、"
        "Regime-Switching models、以及 Optimal Transport 等方法的核心思想與優勢。"
    ),
    # Q4: 風險與實務陷阱 — 回撤、流動性、結構性斷裂
    (
        "在實際執行統計套利策略時，有哪些「已知的風險因子」"
        "與常見的「策略崩壞模式 (failure modes)」？"
        "請涵蓋：均值回歸假設失效、結構性斷裂 (structural break)、"
        "流動性風險 (liquidity risk)、最大回撤 (Maximum Drawdown) 控管、"
        "VaR/CVaR 風險度量、以及 p-hacking / 多重比較偏誤 (multiple comparisons bias)。"
    ),
    # Q5: 實體索引 — 關鍵人物、經典論文、框架工具
    (
        "這個知識庫引用了哪些關鍵的作者、經典論文（如 GGR 2006）、"
        "開源工具（如 ArbitrageLab）或教學資源（如 QuantRocket）？"
        "請分類列出：學術論文、教科書/教學平台、Python 套件/框架。"
    ),
]


# ============================================================
# LLM 呼叫（帶重試機制）
# ============================================================

def call_llm(model_name: str, system_prompt: str, user_prompt: str) -> str:
    """
    對 LLM 發送請求，失敗時以指數退避自動重試。
    這是為了應對課程伺服器不穩定或偶發 Timeout 的情境。
    """

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            response = completion(
                model=model_name,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.2,  # 降低隨機性，確保格式穩定
                api_base=os.getenv("LITELLM_BASE_URL"),
                api_key=os.getenv("LITELLM_API_KEY"),
            )
            return response.choices[0].message.content
        except Exception as e:
            delay = RETRY_BASE_DELAY * (2 ** (attempt - 1))
            print(f"    ⚠️  第 {attempt}/{MAX_RETRIES} 次嘗試失敗：{e}")
            if attempt < MAX_RETRIES:
                print(f"    ⏳ 等待 {delay} 秒後重試...")
                time.sleep(delay)
            else:
                print(f"    ❌ 已達最大重試次數，放棄此段生成。")
                return f"[Error: LLM 生成失敗 — {e}]"


# ============================================================
# 步驟一：知識萃取 — 針對每個全域問題執行 RAG 檢索 + 生成
# ============================================================

def get_answer_for_question(
    query: str, model_name: str, conn, embedding_model, top_k: int = 8
) -> str:
    """對單一問題執行 RAG 檢索並產生回答"""
    print(f"  🔍 正在萃取知識：{query[:60]}...")

    # 呼叫 Hybrid Search (RRF) 檢索
    chunks = retrieve(query, embedding_model, conn, top_k=top_k)
    if not chunks:
        return "無法找到相關知識。"

    context_parts = []
    for i, chunk in enumerate(chunks):
        header_path = " > ".join(
            h for h in [chunk["header_1"], chunk["header_2"], chunk["header_3"]] if h
        )
        source_label = f"[來源: {chunk['source']} | 類別: {chunk.get('category', 'General')}"
        if header_path:
            source_label += f" ({header_path})"
        source_label += "]"
        context_parts.append(f"【文件 {i + 1}】{source_label}\n{chunk['content']}")

    context_str = "\n\n".join(context_parts)

    system_prompt = (
        "你是一個專業的知識萃取 AI。請依據以下提供的知識庫文獻，詳細、專業地回答使用者的問題。\n"
        "若知識庫中無相關資訊，請直接回答「查無資訊」，不得捏造。\n"
        "請務必客觀總結，並在適當的地方嚴格標註來源（例如 [來源: paper.pdf]）。\n\n"
        f"【文獻片段】\n{context_str}"
    )

    return call_llm(model_name, system_prompt, query)


# ============================================================
# 步驟二：Chunked Generation — 分段生成 skill.md
# ============================================================

# 設計決策：
# 原本的做法是將所有子回答塞入一個巨大 Prompt，要求 LLM 一次輸出完整 skill.md。
# 這導致 input context + output length 雙重膨脹，常常 Timeout。
#
# 新做法：拆成 3 次 API Call，每次只負責生成 2~3 個 section：
#   Call 1: Header + Metadata + Overview + Core Concepts + Key Trends
#   Call 2: Key Entities + Methodology & Best Practices + Knowledge Gaps
#   Call 3: Example Q&A + Source References
#
# 好處：
#   (1) 每次輸出量大幅降低，幾乎不會 Timeout
#   (2) 若某段失敗可單獨重試，不需從頭來過
#   (3) 各段的生成品質更高（LLM 注意力更集中）


# --- 共用的 Base System Prompt ---
BASE_SYSTEM = """你是一個高階量化金融領域專家與技術顧問。
你將收到一份由 RAG 系統從文獻庫中萃取的「原始問答知識精華」。
你的任務是依照指定格式，將這些內容重新過濾、整理為 `skill.md` 技能文件的「指定章節」。

【撰寫與語氣指引】：
1. 語氣必須專業、客觀、條理分明。像是一份給華爾街高階量化研究員的顧問報告。
2. 盡可能使用「條列式點列（Bullet points）」，提高可讀性。
3. 嚴格保留原始內容中提及的「專有名詞（如 ADF Test, Copula, GGR 2006）」與「數據門檻（如 2-sigma）」。
4. 務必在每個概念或論點旁保留對應的來源參考（例如 `[來源: paper.pdf]`）。
5. 直接輸出 Markdown 內容，不要加任何額外說明或前後綴。"""


def generate_chunk_1(full_context: str, model_name: str, num_sources: int) -> str:
    """
    生成 skill.md 的第一段：Header + Metadata + Overview + Core Concepts + Key Trends
    
    修正 Issue #7: Key Trends — 限定只列「學術研究趨勢或新興方法論」，
    排除 Best Practice 性質的條目（如回測偏誤防範應歸入 Methodology）。
    
    Args:
        num_sources: 由 scan_data_sources() 動態計算的資料來源數量
    """
    print("\n📝 [1/3] 生成 Header + Metadata + Overview + Core Concepts + Key Trends...")

    prompt = f"""請根據以下 RAG 知識精華，生成 skill.md 的前半部。
請「精確地」按照以下 Markdown 格式輸出，不要遺漏任何一個 ## 標題：

# Skill: Statistical Arbitrage and Pairs Trading

## Metadata
- **知識領域**：量化金融 / 統計套利 / 配對交易
- **資料來源數量**：{num_sources} 份文件
- **最後更新時間**：{TODAY}
- **適用 Agent 類型**：量化研究助手 / 交易策略顧問

## Overview
(200字以內的一段話摘要：說明此 Skill 的核心知識範疇與能力邊界)

## Core Concepts
(條列 10-15 個最重要的「理論概念」，每個概念附 1-2 句精準說明，附來源標註。
 此處只列理論與統計概念，不要列工具名稱、人名或機構。)

## Key Trends
(條列 5-8 個目前最重要的「學術研究趨勢或新興方法論」，附來源標註。
 【重要】此處只列「新興研究方向或方法論演進」，例如：
   - Copula-based dependency modeling
   - ML/DL-based pairs selection
   - Neural Network spread modeling
   - Optimal Transport metrics
 不要在此列出「最佳實踐 (Best Practice)」或「風險防範措施」，
 那些屬於 Methodology & Best Practices 章節的內容。)

---
以下是 RAG 系統萃取的知識精華：

{full_context}"""

    return call_llm(model_name, BASE_SYSTEM, prompt)


def generate_chunk_2(full_context: str, model_name: str) -> str:
    """
    生成 skill.md 的第二段：Key Entities + Methodology & Best Practices + Knowledge Gaps
    
    修正 Issue #2: Key Entities — 只列「人/機構/工具/資料集」，禁止列統計模型
    修正 Issue #5: ArbitrageLab — 在提示中明確提及
    修正 Issue #6: Methodology — 不允許 LLM 評論資料有無，專注描述標準流程
    修正 Issue #1: Knowledge Gaps — 改為描述客觀邊界，不基於 retrieval 結果判斷
    """
    print("📝 [2/3] 生成 Key Entities + Methodology & Best Practices + Knowledge Gaps...")

    prompt = f"""請根據以下 RAG 知識精華，生成 skill.md 的中段。
請「精確地」按照以下 Markdown 格式輸出三個章節：

## Key Entities
(分類條列以下四類「實體」，附來源標註：
  1. **學術論文與作者**：如 Gatev, Goetzmann & Rouwenhorst (GGR 2006)、Vidyamurthy、Ernest Chan、Marcos Lopez de Prado 等
  2. **機構與教學平台**：如 QuantRocket、Quantopian 等
  3. **開源工具與 Python 框架**：如 ArbitrageLab (Hudson & Thames)、QuantStats、statsmodels 等
  4. **資料集與資料來源**：如 arXiv 論文、課程講義等

 【禁止事項】此處嚴禁列出任何「統計模型」或「理論概念」（如 OU Process、ADF Test、Copula 等），
 那些已在 Core Concepts 中涵蓋。Key Entities 只放「人名、機構名、工具名、資料集名」。)

## Methodology & Best Practices
(根據知識精華中的內容，描述建構配對交易策略被廣泛接受的標準流程。
 請按以下 6 個步驟組織，每個步驟附 1-2 句說明與來源標註：
  1. Formation Period 配對篩選（距離法、共整合篩選、ML 聚類等）
  2. Spread 建構與 Hedge Ratio 估計（價差/對數比率、OLS/TLS/Kalman Filter）
  3. 統計檢定（Cointegration/ADF/Hurst/Half-Life）
  4. 訊號生成（Z-Score/Bollinger Bands 門檻設定）
  5. Trading Period 進出場規則（觸發條件、平倉條件、最佳門檻優化）
  6. 風險控管（停損、回撤、回測偏誤防範等）

 【重要指引】請專注於「描述方法論本身」，不要評論「知識庫是否涵蓋某主題」。
 你的角色是「方法論整理員」，不是「資料審計員」。)

## Knowledge Gaps & Limitations
(描述這份知識庫的「客觀邊界」與此領域尚未解決的挑戰。
 請從以下角度撰寫，不要基於 retrieval 結果的有無來判斷：

  1. **資料層面的客觀邊界**：
     - 資料截止時間（本知識庫建構於何時）
     - 市場覆蓋範圍（僅涵蓋哪些市場？是否缺乏特定市場如加密貨幣、商品期貨的討論？）
     - 視角侷限（偏學術理論？缺乏實盤交易記錄或 live trading 數據？）

  2. **此領域本身的開放挑戰**：
     - 高頻交易環境下統計套利的適用性
     - 均值回歸假設在極端市場（如 2008 金融海嘯、2020 COVID）下的脆弱性
     - 策略容量 (capacity) 與擁擠效應 (crowding) 的影響
     - 交易成本與滑價對低頻策略報酬的侵蝕

 【禁止事項】不要寫「本知識庫中查無 XXX 的資訊」這種語句。
 應聚焦於知識庫的客觀定位與領域本身的未解難題。)

---
以下是 RAG 系統萃取的知識精華：

{full_context}"""

    return call_llm(model_name, BASE_SYSTEM, prompt)


def generate_chunk_3(full_context: str, model_name: str, source_file_list: str) -> str:
    """
    生成 skill.md 的第三段：Example Q&A + Source References
    
    修正 Issue #3: Example Q&A — Q1 要求說明工具在流程中的分工
    修正 Issue #4: Source References — 由程式碼掃描 data/raw/ 提供完整檔案清單
    
    Args:
        source_file_list: 由 scan_data_sources() 產出的完整檔案清單字串
    """
    print("📝 [3/3] 生成 Example Q&A + Source References...")

    prompt = f"""請根據以下 RAG 知識精華，生成 skill.md 的最後兩個章節。
請「精確地」按照以下 Markdown 格式輸出：

## Example Q&A
(設計 5 組高品質的代表性問答，展示此 Skill 的能力範圍。
 每組包含一個具體的問題 (Q) 與精準的簡短回答 (A)。
 問題應覆蓋以下 5 個不同面向，每個面向各出一題：

  Q1: **流程與分工** — 問兩個以上工具/方法在配對交易 Pipeline 中各自扮演什麼角色、處於哪個階段。
      例如：「共整合檢定與 OU 模型在配對交易流程中分別負責什麼階段？」
      回答必須明確說明「篩選階段 vs. 建模階段」等序列性分工，而非各自功能的重複描述。
  Q2: **理論定義** — 問某個核心概念的定義與數學意義。
  Q3: **實務操作** — 問進出場門檻設定或參數選擇的具體做法。
  Q4: **風險控管** — 問策略崩壞模式或風險度量方法。
  Q5: **策略比較** — 問傳統方法與新興方法的優劣比較。)

## Source References
(以下是本知識庫的完整檔案清單。請根據知識精華中出現的內容，
 為每個檔案補上 1 句話，描述主要涵蓋內容。
 若某檔案在精華中未被直接引用，仍請根據檔名推測其涵蓋主題並簡述。
 所有檔案都必須列出，不可遺漏。
 對於 arXiv 論文（arxiv_ 開頭的 PDF），請從檔名中的數字推導發表日期並標註，
 例如 arxiv_2403_12180.pdf → (2024-03)。)

{source_file_list}

---
以下是 RAG 系統萃取的知識精華：

{full_context}"""

    return call_llm(model_name, BASE_SYSTEM, prompt)


# ============================================================
# 工具函數：掃描 data/raw/ 產生完整檔案清單
# ============================================================

def scan_data_sources(raw_dir: str = "data/raw") -> tuple[str, int]:
    """
    掃描 data/raw/ 目錄，產生格式化的檔案清單字串與檔案總數。
    
    設計決策：Source References 不應依賴 LLM retrieval 結果（會漏檔），
    而應由程式碼直接掃描目錄，確保所有檔案全部列出。
    LLM 只負責為每個檔案補上內容描述。
    
    Returns:
        tuple[str, int]: (格式化的檔案清單字串, 檔案總數)
    """
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        print(f"⚠️  {raw_dir} 目錄不存在")
        return "", 0

    # 依副檔名分類
    file_groups = {"PDF 論文": [], "Markdown 文件": [], "個人筆記 (TXT)": []}
    
    for f in sorted(raw_path.iterdir()):
        if not f.is_file():
            continue
        name = f.name
        size_kb = f.stat().st_size / 1024
        
        if name.endswith(".pdf"):
            file_groups["PDF 論文"].append(f"  - `{name}` ({size_kb:.0f} KB)")
        elif name.endswith(".md"):
            file_groups["Markdown 文件"].append(f"  - `{name}` ({size_kb:.0f} KB)")
        elif name.endswith(".txt"):
            file_groups["個人筆記 (TXT)"].append(f"  - `{name}` ({size_kb:.0f} KB)")

    lines = []
    total = 0
    for category, files in file_groups.items():
        if files:
            lines.append(f"### {category} ({len(files)} 份)")
            lines.extend(files)
            lines.append("")
            total += len(files)
    
    lines.insert(0, f"本知識庫共包含 {total} 份原始文件：\n")
    
    result = "\n".join(lines)
    print(f"📂 掃描 data/raw/：共找到 {total} 個檔案")
    return result, total


# ============================================================
# 主流程
# ============================================================

def main():
    parser = argparse.ArgumentParser(
        description="Skill Builder: 自動萃取知識庫洞察並產生 Agent Skill 文件"
    )
    parser.add_argument(
        "--output", type=str, default="skill.md",
        help="輸出的 Markdown 檔名 (預設: skill.md)"
    )
    parser.add_argument(
        "--model", type=str, default="openai/gemini-2.5-flash",
        help="語言模型名稱 (預設: openai/gemini-2.5-flash)。需加 openai/ 前綴以透過 LiteLLM proxy 路由"
    )
    parser.add_argument(
        "--top-k", type=int, default=10,
        help="每個問題檢索的 chunk 數量 (預設: 10)"
    )
    args = parser.parse_args()

    load_dotenv()

    # --- 驗證環境變數 ---
    api_key = os.getenv("LITELLM_API_KEY")
    base_url = os.getenv("LITELLM_BASE_URL")
    if not api_key or not base_url:
        print("❌ 未設定 LITELLM_API_KEY 或 LITELLM_BASE_URL。")
        print("   請在 .env 檔案中設定（參考 .env.example）。")
        sys.exit(1)

    # --- 連線至 pgvector ---
    conn_str = os.getenv(
        "PGVECTOR_CONNECTION_STRING",
        "postgresql://raguser:ragpassword@localhost:5432/ragdb",
    )
    try:
        conn = psycopg2.connect(conn_str)
    except Exception as e:
        print(f"❌ 無法連線至 Vector DB，請確認 Docker 是否啟動。({e})")
        sys.exit(1)

    # --- 載入 Embedding 模型 ---
    emb_model_name = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
    print(f"📦 載入 Embedding 模型：{emb_model_name} ...")
    embedding_model = SentenceTransformer(emb_model_name)

    # ==========================================================
    # 步驟一：對每個全域問題執行 RAG 檢索 + 知識萃取
    # ==========================================================
    print(f"\n{'='*60}")
    print(f"🧠 Phase 1: 知識萃取 (共 {len(GLOBAL_QUESTIONS)} 題)")
    print(f"{'='*60}")

    aggregated_knowledge = []
    for i, q in enumerate(GLOBAL_QUESTIONS, 1):
        print(f"\n--- 問題 {i}/{len(GLOBAL_QUESTIONS)} ---")
        answer = get_answer_for_question(
            q, args.model, conn, embedding_model, top_k=args.top_k
        )
        aggregated_knowledge.append(f"### 原始問題 {i}：{q}\n{answer}\n")

    full_context = "\n".join(aggregated_knowledge)

    # ==========================================================
    # 步驟二：Chunked Generation — 拆成 3 段分別生成 skill.md
    # ==========================================================
    print(f"\n{'='*60}")
    print("📝 Phase 2: 分段生成 skill.md (Chunked Generation)")
    print(f"{'='*60}")

    # 掃描 data/raw/ 取得完整檔案清單與數量（供 Metadata 與 Source References 使用）
    source_file_list, num_sources = scan_data_sources()

    chunk_1 = generate_chunk_1(full_context, args.model, num_sources)
    chunk_2 = generate_chunk_2(full_context, args.model)
    chunk_3 = generate_chunk_3(full_context, args.model, source_file_list)

    # ==========================================================
    # 步驟三：合併所有段落並寫入檔案
    # ==========================================================
    # 合併時在各段之間加上空行，確保 Markdown 格式正確
    final_skill_md = f"{chunk_1.strip()}\n\n{chunk_2.strip()}\n\n{chunk_3.strip()}\n"

    output_path = Path(args.output)
    output_path.write_text(final_skill_md, encoding="utf-8")

    print(f"\n{'='*60}")
    print(f"✅ 成功！已將技能文件生成至：{output_path.absolute()}")
    print(f"   📊 檔案大小：{output_path.stat().st_size:,} bytes")
    print(f"{'='*60}")

    conn.close()


if __name__ == "__main__":
    main()
