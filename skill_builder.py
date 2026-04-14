import os
import argparse
from pathlib import Path
from dotenv import load_dotenv
import psycopg2
from sentence_transformers import SentenceTransformer
from litellm import completion

# 共用的檢索函數（直接複用從 rag_query 寫好的高階 RRF 檢索）
from rag_query import retrieve

def get_answer_for_question(query: str, model_name: str, conn, embedding_model, top_k: int = 8) -> str:
    """對單一問題執行 RAG 檢索並產生回答"""
    print(f"  🔍 正在萃取知識：{query}")
    
    # 這裡直接呼叫我們之前寫好的 Hybrid Search 工具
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

    actual_model = model_name
    if not actual_model.startswith("openai/"):
        actual_model = f"openai/{actual_model}"

    try:
        response = completion(
            model=actual_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": query}
            ],
            temperature=0.3,
            api_base=os.getenv("LITELLM_BASE_URL"),
            api_key=os.getenv("LITELLM_API_KEY")
        )
        return response.choices[0].message.content
    except Exception as e:
        print(f"    ❌ LLM 產生這題時發生錯誤：{e}")
        return str(e)


def main():
    parser = argparse.ArgumentParser(description="Skill Builder: 自動萃取知識庫洞察並產生 Agent Skill 文件")
    parser.add_argument("--output", type=str, default="skill.md", help="輸出的 Markdown 檔名 (預設: skill.md)")
    parser.add_argument("--model", type=str, default="openai/gemma4", help="語言模型名稱")
    parser.add_argument("--top-k", type=int, default=8, help="每個問題檢索的 chunk 數量")
    args = parser.parse_args()

    load_dotenv()
    
    # ---------------------------------------------------------
    # 初始化連線與 Embedding 模型
    # ---------------------------------------------------------
    conn_str = os.getenv("PGVECTOR_CONNECTION_STRING", "postgresql://raguser:ragpassword@localhost:5432/ragdb")
    try:
        conn = psycopg2.connect(conn_str)
    except Exception as e:
        print(f"❌ 無法連線至 Vector DB，請確認 Docker 是否啟動。({e})")
        return

    emb_model_name = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
    print(f"📦 載入 Embedding 模型：{emb_model_name} ...")
    embedding_model = SentenceTransformer(emb_model_name)

    # ---------------------------------------------------------
    # 步驟一：定義「全域問題」 (Global Questions)
    # 你可以隨時在這裡新增或修改問題，用來從知識庫榨取精華
    # ---------------------------------------------------------
    GLOBAL_QUESTIONS = [
        "這個知識庫涵蓋了哪些主要的理論、核心概念和子主題（例如 Cointegration, OU Process 等）？",
        "在統計套利和配對交易中，目前最重要的研究方向、趨勢或主流策略為何？",
        "主要的作者、經典文獻、機構或資料來源有哪些？",
        "這個領域的核心工具、模型、進出場訊號（Threshold）設定、或是方法論與最佳實踐有哪些？",
        "這套配對交易策略或知識庫目前有哪些知識侷限、潛在風險（Risk, 包含 Drawdown 等）或尚未涵蓋的盲點？"
    ]

    print(f"\n🧠 開始執行 Phase 2 知識萃取 (共 {len(GLOBAL_QUESTIONS)} 題)...")
    aggregated_knowledge = []
    
    # 針對每一題進行 RAG 檢索與回答
    for q in GLOBAL_QUESTIONS:
        answer = get_answer_for_question(q, args.model, conn, embedding_model, top_k=args.top_k)
        aggregated_knowledge.append(f"### 原始問題：{q}\n{answer}\n")
    
    full_context = "\n".join(aggregated_knowledge)
    
    # ---------------------------------------------------------
    # 步驟二：呼叫 LLM 統整為 HW3 規定格式的 skill.md
    # ---------------------------------------------------------
    print("\n📝 正在彙整所有知識並生成最終的 skill.md 文件...")

    # 在此用 System Prompt 嚴格鎖定 HW3 的輸出格式，並給予語氣建議
    system_prompt = """你是一個高階量化金融領域專家與技術顧問。
你現在收到了一份由 RAG 系統從龐大文獻庫中抽取出的大量「原始問答知識精華」。
你的任務是將這些內容，重新過濾、組織並撰寫成一份供 AI Agent 直接讀取的 `skill.md` 技能文件。

【撰寫與語氣指引】：
1. 語氣必須專業、客觀、條理分明。像是一份給華爾街高階量化研究員的顧問報告。
2. 盡可能使用「條列式點列（Bullet points）」，提高可讀性。
3. 嚴格保留原始內容中提及的「專有名詞（如 ADF Test, Copula, GGR 2006）」與「數據門檻（如 2-sigma）」。
4. 務必在每個概念或論點旁保留對應的來源參考（例如 `[來源: paper.pdf]`）。

【必備 Markdown 格式】：
你必須完全按照以下結構輸出（不可以省略任何一個 `##` 標題），括號內說明請替換為實際內容：

# Skill: Statistical Arbitrage and Pairs Trading

## Metadata
- **知識領域**：[量化金融 / 統計套利 / 配對交易]
- **資料來源數量**：58 份文件
- **最後更新時間**：[填寫今天日期 YYYY-MM-DD]
- **適用 Agent 類型**：量化研究助手 / 交易策略顧問

## Overview
[200字以內描述這份 Skill 的核心能力，它為何而建立，可以用來幫忙回答什麼問題]

## Core Concepts
[根據精華內容，條列 5–15 個最重要的概念並逐句解釋]

## Key Trends
[依據問答結果，總結目前配對交易最重要的 3-10 個研究趨勢或發展方向]

## Key Entities
[作者、機構、核心工具（如 ArbitrageLab）、檢定模型等，分類條列]

## Methodology & Best Practices
[羅列建構配對交易的標準流程：例如 Formation Period、Spread 計算、進出場標準設定]

## Knowledge Gaps & Limitations
[這份知識庫的侷限、未提及的黑天鵝事件或潛在的模型風險]

## Example Q&A
[自行設計 3-5 個具有代表性的問題與簡要解答，展示此 Skill 的能力]

## Source References
[將精華中提及的所有引用來源，整理成一個清單]
"""

    actual_model = args.model
    if not actual_model.startswith("openai/"):
        actual_model = f"openai/{actual_model}"

    try:
        response = completion(
            model=actual_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"這是 RAG 系統萃取出的精華內容，請立即為我生成 `skill.md`：\n\n{full_context}"}
            ],
            temperature=0.2,  # 降低隨機性，確保格式不崩壞
            api_base=os.getenv("LITELLM_BASE_URL"),
            api_key=os.getenv("LITELLM_API_KEY")
        )
        final_skill_md = response.choices[0].message.content
        
        # 實體寫入檔案
        output_path = Path(args.output)
        output_path.write_text(final_skill_md, encoding="utf-8")
        print(f"\n✅ 成功！已將技能文件生成至：{output_path.absolute()}")
        
    except Exception as e:
        print(f"❌ 彙整最終文件時發生錯誤：{e}")

if __name__ == "__main__":
    main()
