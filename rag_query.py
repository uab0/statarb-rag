"""
rag_query.py — RAG 問答 CLI 介面

功能：互動式或單次問答，完整執行 RAG 流程（Embed Query → Retrieve Chunks → LLM Generate）
設計決策：
  - Lost in the Middle 緩解：最相關的 chunk 放首尾位置
  - 強制性 Prompt：限制 LLM 只依據知識庫回答，禁止捏造
  - 引用來源：要求 LLM 在回答中標註 [來源: 檔名 (標題)]
  - Multi-turn：在記憶體中保留最近 3 輪對話歷史
"""

import argparse
import os
import sys


# ============================================================
# 系統 Prompt — 定義 LLM 行為規範
# ============================================================

SYSTEM_PROMPT = """你是一位統計套利與配對交易 (Pairs Trading) 的領域專家。

**嚴格規範：**
1. 請**只依據**下方提供的「知識庫」內容回答問題。
2. 若知識庫中沒有相關資訊，必須回答「目前知識庫中無此資訊」，**不得捏造**。
3. 每段回答後，請以 [來源: 檔名 (段落/標題)] 的格式標註引用來源。
4. 回答語言以繁體中文為主，必要時可引用英文專有名詞或公式。"""


# ============================================================
# 向量檢索
# ============================================================

TABLE_NAME = "rag_chunks"


def retrieve(query: str, model, conn, top_k: int = 8) -> list[dict]:
    """
    實作 RAG 業界標準：Hybrid Search (混合檢索) 搭配 RRF (Reciprocal Rank Fusion)。
    - Dense Search：用語意向量找出前 60 名
    - Sparse Search：用 PostgreSQL 內建 Full-Text Search (BM25 近似) 找出前 60 名
    - RRF Fusion：將兩者的排名轉化為分數 (1 / (60 + rank)) 後相加，選出最終 top_k
    """
    query_embedding = model.encode([query])[0].tolist()
    emb_str = str(query_embedding)

    with conn.cursor() as cur:
        # 使用 CTE 把 Dense Search 與 Sparse Search 結果分開抓，然後 Full Outer/Left Join 算分
        sql = f"""
        WITH 
        dense_search AS (
            SELECT id, 
                   ROW_NUMBER() OVER(ORDER BY embedding <=> %s::vector) AS rank
            FROM {TABLE_NAME}
            ORDER BY embedding <=> %s::vector
            LIMIT 60
        ),
        sparse_search AS (
            SELECT id, 
                   ROW_NUMBER() OVER(ORDER BY ts_rank_cd(fts_vector, plainto_tsquery('simple', %s)) DESC) AS rank
            FROM {TABLE_NAME}
            WHERE fts_vector @@ plainto_tsquery('simple', %s)
            ORDER BY ts_rank_cd(fts_vector, plainto_tsquery('simple', %s)) DESC
            LIMIT 60
        )
        SELECT 
            t.content, t.source, t.header_1, t.header_2, t.header_3, t.category,
            COALESCE(1.0 / (60 + d.rank), 0.0) + 
            COALESCE(1.0 / (60 + s.rank), 0.0) AS rrf_score
        FROM {TABLE_NAME} t
        LEFT JOIN dense_search d ON t.id = d.id
        LEFT JOIN sparse_search s ON t.id = s.id
        WHERE d.id IS NOT NULL OR s.id IS NOT NULL
        ORDER BY rrf_score DESC
        LIMIT %s
        """
        # 注意參數對應：
        # dense_search: emb_str, emb_str
        # sparse_search: query, query, query
        # LIMIT: top_k
        cur.execute(sql, (emb_str, emb_str, query, query, query, top_k))
        
        return [
            {
                "content": row[0],
                "source": row[1],
                "header_1": row[2] or "",
                "header_2": row[3] or "",
                "header_3": row[4] or "",
                "category": row[5] or "General",
                "similarity": row[6],  # 這裡的 similarity 實際上已經變成 RRF composite score
            }
            for row in cur.fetchall()
        ]


# ============================================================
# Lost in the Middle 緩解
# ============================================================


def reorder_for_lost_in_middle(chunks: list[dict]) -> list[dict]:
    """
    緩解 Lost in the Middle 問題：
    LLM 對 context 開頭和結尾的注意力最高，中間容易被忽略。
    策略：將最相關的 chunks 放在首尾位置。
    輸入已按相關性排序 [1, 2, 3, 4, 5]（1 最相關）
    輸出 [1, 3, 5, 4, 2]（1 在首，2 在尾）
    """
    if len(chunks) <= 2:
        return chunks
    front = chunks[::2]  # 奇數位：[1, 3, 5]
    back = chunks[1::2]  # 偶數位：[2, 4]
    back.reverse()  # 反轉：[4, 2]
    return front + back


# ============================================================
# Prompt 組裝
# ============================================================


def build_messages(
    query: str,
    chunks: list[dict],
    conversation_history: list[dict] | None = None,
) -> list[dict]:
    """
    組裝完整的 LLM messages：
    1. System Prompt（角色定義 + 行為規範）
    2. 對話歷史（Multi-turn，只包含原始 Q&A）
    3. 當前問題 + 檢索到的 context
    """
    # 建立 context block，標註每個 chunk 的來源
    context_parts = []
    for i, chunk in enumerate(chunks):
        # 組合標題路徑：header_1 > header_2 > header_3
        header_path = " > ".join(
            h for h in [chunk["header_1"], chunk["header_2"], chunk["header_3"]] if h
        )
        source_label = f"[來源: {chunk['source']} | 類別: {chunk.get('category', 'General')}"
        if header_path:
            source_label += f" ({header_path})"
        source_label += "]"
        context_parts.append(f"【文件 {i + 1}】{source_label}\n{chunk['content']}")

    context_block = "\n\n---\n\n".join(context_parts)

    user_prompt = f"""=== 知識庫 ===
{context_block}

=== 使用者問題 ===
{query}

請依據知識庫內容，用繁體中文回答，並標註引用來源："""

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # 加入對話歷史（只存原始 Q&A，不存 context，避免 token 爆炸）
    if conversation_history:
        messages.extend(conversation_history)

    messages.append({"role": "user", "content": user_prompt})
    return messages


# ============================================================
# 主流程
# ============================================================


def main():
    parser = argparse.ArgumentParser(
        description="RAG 問答系統 — 基於統計套利與配對交易知識庫的 LLM 問答介面"
    )
    parser.add_argument(
        "--query", type=str, default=None, help="單次查詢問題（不傳入則進入互動式對話）"
    )
    parser.add_argument(
        "--top-k", type=int, default=8, help="檢索的 chunk 數量（預設 8）"
    )
    parser.add_argument(
        "--model",
        type=str,
        default="gemini-2.5-flash",
        help="LLM 模型名稱（預設 gemini-2.5-flash）。可用選項包含：gemini-2.5-flash, gpt-oss:20b, openai/gemma4 (注意 gemma4 需加上 openai/ 前綴)",
    )
    args = parser.parse_args()

    # --- 載入環境變數 ---
    from dotenv import load_dotenv

    load_dotenv()

    api_key = os.getenv("LITELLM_API_KEY")
    base_url = os.getenv("LITELLM_BASE_URL")
    if not api_key or not base_url:
        print("❌ 未設定 LITELLM_API_KEY 或 LITELLM_BASE_URL。")
        print("   請在 .env 檔案中設定（參考 .env.example）。")
        sys.exit(1)

    # --- 連線至 pgvector ---
    import psycopg2

    conn_str = os.getenv(
        "PGVECTOR_CONNECTION_STRING",
        "postgresql://raguser:ragpassword@localhost:5432/ragdb",
    )
    try:
        conn = psycopg2.connect(conn_str)
    except psycopg2.OperationalError as e:
        print(f"❌ 無法連線至 pgvector：{e}")
        print("   請確認 Docker 已啟動：docker compose up -d")
        sys.exit(1)

    # --- 檢查 Vector DB 是否有資料 ---
    try:
        with conn.cursor() as cur:
            cur.execute(f"SELECT COUNT(*) FROM {TABLE_NAME}")
            count = cur.fetchone()[0]
        if count == 0:
            print("⚠️  向量資料庫為空。請先執行：python data_update.py --rebuild")
            conn.close()
            return
    except psycopg2.errors.UndefinedTable:
        conn.rollback()
        print("❌ 資料庫尚未初始化。請先執行：python data_update.py --rebuild")
        conn.close()
        return

    # --- 載入 Embedding 模型 ---
    from sentence_transformers import SentenceTransformer

    model_name = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
    print(f"📦 載入 Embedding 模型：{model_name} ...")
    embedding_model = SentenceTransformer(model_name)

    from litellm import completion

    def ask(query: str, history: list[dict] | None = None) -> str:
        """執行完整 RAG 流程：Retrieve → Reorder → Prompt → Generate"""
        chunks = retrieve(query, embedding_model, conn, args.top_k)
        if not chunks:
            return "⚠️ 知識庫中沒有找到相關內容。"

        chunks = reorder_for_lost_in_middle(chunks)
        messages = build_messages(query, chunks, history)

        response = completion(
            model=args.model,
            messages=messages,
            api_key=api_key,
            api_base=base_url,
        )
        answer = response.choices[0].message.content

        # 顯示檢索到的來源與內容預覽
        print(f"\n📎 檢索到 {len(chunks)} 個相關片段：")
        for i, c in enumerate(chunks):
            print(f"   {i + 1}. [{c['source']}] (相似度: {c['similarity']:.3f})")
            preview = c['content'].replace("\n", " ")
            # if len(preview) > 200:
            #     preview = preview[:200] + "..."
            print(f"      📌 內容預覽: {preview}")

        return answer

    # --- 單次查詢模式 ---
    if args.query:
        print(f"\n❓ 問題：{args.query}")
        answer = ask(args.query)
        print(f"\n🤖 回答：\n{answer}")
        conn.close()
        return

    # --- 互動式對話模式 ---
    print("\n🤖 進入互動式對話模式（統計套利與配對交易知識庫）")
    print("   輸入問題開始對話，輸入 'exit' 退出。\n")

    conversation_history: list[dict] = []
    MAX_HISTORY_TURNS = 5  # 保留最近 5 輪

    while True:
        try:
            user_input = input("👤 你：").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n👋 再見！")
            break

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "q"):
            print("👋 再見！")
            break

        try:
            answer = ask(user_input, conversation_history)
            print(f"\n🤖 回答：\n{answer}\n")

            # 更新對話歷史（只保留最近 N 輪，避免 token 膨脹）
            conversation_history.append({"role": "user", "content": user_input})
            conversation_history.append({"role": "assistant", "content": answer})
            if len(conversation_history) > MAX_HISTORY_TURNS * 2:
                conversation_history = conversation_history[-MAX_HISTORY_TURNS * 2 :]

        except Exception as e:
            print(f"❌ 呼叫 LLM 失敗：{e}")
            print("   請檢查網路連線與 API Key 設定。\n")

    conn.close()


if __name__ == "__main__":
    main()
