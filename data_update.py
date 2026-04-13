"""
data_update.py — RAG 資料更新工具

功能：讀取 data/raw/ 中的 .md/.pdf/.txt 檔案 → 統一轉 Markdown → Chunking → Embedding → 寫入 pgvector
設計決策：
  - 統一 Markdown Pipeline：PDF/MD/TXT 均先轉為 Markdown 文字，再走同一條 Chunking 管線
  - 二階段 Chunking：先依 Markdown 標題語意切割 (MarkdownHeaderTextSplitter)，
    再以 RecursiveCharacterTextSplitter 做長度上限控制 (chunk_size=300)
  - MD5 增量更新：透過檔案 hash 比對避免重複處理
  - 截斷論文低價值段落：References/Bibliography/Appendix 等段落對 RAG 無意義
"""

import argparse
import hashlib
import os
import re
import shutil
import sys
from pathlib import Path


def compute_md5(filepath: Path) -> str:
    """計算檔案的 MD5 Hash，用於增量更新時比對檔案是否變更"""
    hasher = hashlib.md5()
    with open(filepath, "rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            hasher.update(block)
    return hasher.hexdigest()


# ============================================================
# 檔案讀取：各格式轉為 Markdown 文字
# ============================================================

# 截斷論文尾部低價值段落的 regex（容許標題外包覆 ** 或 __）
_TRUNCATION_RE = re.compile(
    r"^#+\s*(\*\*|__)?\s*(References|Bibliography|Acknowledge?ments?|Appendix)",
    re.IGNORECASE | re.MULTILINE,
)

def read_pdf(filepath: Path) -> str:
    """PDF → Markdown：使用 pymupdf4llm 轉換，移除圖片佔位符，並截斷低價值段落"""
    import pymupdf4llm

    md_text = pymupdf4llm.to_markdown(str(filepath), write_images=False)

    # 移除 pymupdf4llm 產生的圖片空白佔位符，避免成為無意義 chunk
    md_text = re.sub(r"\*\*==> picture.*?intentionally omitted <==\*\*\n*", "", md_text)

    # 截斷 References/Bibliography/Acknowledgement/Appendix 以後的內容
    match = _TRUNCATION_RE.search(md_text)
    if match:
        md_text = md_text[: match.start()].rstrip()

    return md_text


def read_md(filepath: Path) -> str:
    """Markdown → 直接讀取"""
    return filepath.read_text(encoding="utf-8")


def read_txt(filepath: Path) -> str:
    """純文字 → 直接讀取"""
    return filepath.read_text(encoding="utf-8")


# 支援的格式與對應的讀取函式
READERS = {
    ".pdf": read_pdf,
    ".md": read_md,
    ".txt": read_txt,
}


# ============================================================
# 二階段 Chunking
# ============================================================

# Chunking 參數（chunk_size=300 符合 W6 課程建議 150-300 字元的上界，
# 且不超過 paraphrase-multilingual-MiniLM-L12-v2 的 max_seq_length）
CHUNK_SIZE = 300
CHUNK_OVERLAP = 60


def chunk_text(text: str) -> list[dict]:
    """
    二階段 Chunking：
    Stage 1 — MarkdownHeaderTextSplitter：依 #/##/### 標題切割，保留標題做 metadata
    Stage 2 — RecursiveCharacterTextSplitter：限制最大長度，避免超過 embedding 模型上限
    """
    from langchain_text_splitters import (
        MarkdownHeaderTextSplitter,
        RecursiveCharacterTextSplitter,
    )

    # Stage 1：依 Markdown 標題語意切割
    headers_to_split_on = [
        ("#", "header_1"),
        ("##", "header_2"),
        ("###", "header_3"),
    ]
    md_splitter = MarkdownHeaderTextSplitter(
        headers_to_split_on=headers_to_split_on,
        strip_headers=False,  # 保留標題在文本中，增加 embedding 時的語意上下文
    )
    md_chunks = md_splitter.split_text(text)

    # Stage 2：長度限制
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )

    final_chunks = []
    for doc in md_chunks:
        sub_chunks = text_splitter.split_text(doc.page_content)
        for sub_text in sub_chunks:
            if len(sub_text.strip()) < 20:  # 過短的 chunk 無意義
                continue
            final_chunks.append(
                {
                    "content": sub_text.strip(),
                    "header_1": doc.metadata.get("header_1", ""),
                    "header_2": doc.metadata.get("header_2", ""),
                    "header_3": doc.metadata.get("header_3", ""),
                }
            )

    return final_chunks


# ============================================================
# pgvector 操作
# ============================================================

TABLE_NAME = "rag_chunks"
EMBEDDING_DIM = 384  # paraphrase-multilingual-MiniLM-L12-v2 的向量維度


def get_connection(conn_str: str):
    """建立 pgvector 連線，失敗時給出明確錯誤提示"""
    import psycopg2

    try:
        return psycopg2.connect(conn_str)
    except psycopg2.OperationalError as e:
        print(f"❌ 無法連線至 pgvector：{e}")
        print("   請確認 Docker 已啟動：docker compose up -d")
        print("   並等待約 10 秒讓資料庫完成初始化。")
        sys.exit(1)


def init_db(conn):
    """建立 rag_chunks 表格與 HNSW 向量索引"""
    with conn.cursor() as cur:
        cur.execute(
            f"""
            CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
                id SERIAL PRIMARY KEY,
                content TEXT NOT NULL,
                embedding vector({EMBEDDING_DIM}),
                source TEXT,
                source_hash TEXT,
                chunk_index INTEGER,
                header_1 TEXT DEFAULT '',
                header_2 TEXT DEFAULT '',
                header_3 TEXT DEFAULT ''
            );
            """
        )
        # HNSW 索引：使用 cosine 距離，適合 sentence-transformers 模型
        cur.execute(
            f"""
            CREATE INDEX IF NOT EXISTS idx_{TABLE_NAME}_embedding
            ON {TABLE_NAME} USING hnsw (embedding vector_cosine_ops);
            """
        )
    conn.commit()


def get_existing_hashes(conn) -> dict[str, str]:
    """從 DB 取得已存在的 (source → hash) 對應，用於增量更新比對"""
    with conn.cursor() as cur:
        cur.execute(f"SELECT DISTINCT source, source_hash FROM {TABLE_NAME}")
        return {row[0]: row[1] for row in cur.fetchall()}


def delete_by_source(conn, source: str):
    """刪除特定來源檔案的所有 chunks"""
    with conn.cursor() as cur:
        cur.execute(f"DELETE FROM {TABLE_NAME} WHERE source = %s", (source,))
    conn.commit()


def insert_chunks(conn, chunks: list[dict], embeddings: list):
    """批量寫入 chunks 與 embeddings 到 pgvector"""
    from psycopg2.extras import execute_values

    with conn.cursor() as cur:
        values = [
            (
                chunk["content"],
                str(emb.tolist()),  # pgvector 接受 "[0.1, 0.2, ...]" 字串格式
                chunk["source"],
                chunk["source_hash"],
                chunk["chunk_index"],
                chunk["header_1"],
                chunk["header_2"],
                chunk["header_3"],
            )
            for chunk, emb in zip(chunks, embeddings)
        ]
        execute_values(
            cur,
            f"""INSERT INTO {TABLE_NAME}
                (content, embedding, source, source_hash, chunk_index, header_1, header_2, header_3)
                VALUES %s""",
            values,
            template="(%s, %s::vector, %s, %s, %s, %s, %s, %s)",
        )
    conn.commit()


def clear_all(conn):
    """清空 Vector DB 中的所有資料"""
    with conn.cursor() as cur:
        cur.execute(f"DELETE FROM {TABLE_NAME}")
    conn.commit()


# ============================================================
# 主流程
# ============================================================

RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed")


def main():
    parser = argparse.ArgumentParser(
        description="RAG 資料更新工具 — 讀取 data/raw/ 中的檔案，清理、Chunking、Embedding 後存入 pgvector"
    )
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="全量重建：清空 data/processed/ 與 Vector DB 後重新處理所有檔案",
    )
    args = parser.parse_args()

    # --- 確保目錄存在 ---
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # --- 掃描支援的檔案 ---
    raw_files = sorted(
        f for f in RAW_DIR.iterdir() if f.suffix.lower() in READERS
    )
    if not raw_files:
        print("⚠️  data/raw/ 中沒有支援的檔案（.md, .pdf, .txt）。")
        print("   請先放入資料後再執行。")
        return

    print(f"📂 掃描到 {len(raw_files)} 個檔案：{[f.name for f in raw_files]}")

    # --- 連線至 pgvector ---
    from dotenv import load_dotenv

    load_dotenv()
    conn_str = os.getenv(
        "PGVECTOR_CONNECTION_STRING",
        "postgresql://raguser:ragpassword@localhost:5432/ragdb",
    )
    conn = get_connection(conn_str)
    init_db(conn)

    # --- Rebuild 模式：清空一切 ---
    if args.rebuild:
        print("🔄 全量重建模式：清空 data/processed/ 與 Vector DB ...")
        if PROCESSED_DIR.exists():
            shutil.rmtree(PROCESSED_DIR)
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        clear_all(conn)
        existing_hashes: dict[str, str] = {}
    else:
        existing_hashes = get_existing_hashes(conn)

    # --- 載入 Embedding 模型 ---
    from sentence_transformers import SentenceTransformer

    model_name = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
    print(f"📦 載入 Embedding 模型：{model_name} ...")
    model = SentenceTransformer(model_name)

    # --- 逐檔處理 ---
    processed_count = 0
    skipped_count = 0

    for filepath in raw_files:
        filename = filepath.name
        file_hash = compute_md5(filepath)

        # 增量更新：hash 未變更 → 跳過
        if filename in existing_hashes and existing_hashes[filename] == file_hash:
            print(f"  ⏭️  {filename} — hash 未變更，跳過。")
            skipped_count += 1
            continue

        print(f"  🔄 處理 {filename} ...")

        # Step 1: 讀取檔案 → 轉為文字
        ext = filepath.suffix.lower()
        reader = READERS.get(ext)
        if reader is None:
            print(f"    ⚠️ 不支援的格式 {ext}，跳過。")
            continue

        try:
            text = reader(filepath)
        except Exception as e:
            print(f"    ❌ 讀取失敗：{e}")
            continue

        if not text.strip():
            print(f"    ⚠️ {filename} 內容為空，跳過。")
            continue

        # Step 2: 儲存至 data/processed/
        processed_path = PROCESSED_DIR / f"{filepath.stem}.txt"
        processed_path.write_text(text, encoding="utf-8")

        # Step 3: Chunking
        chunks = chunk_text(text)
        if not chunks:
            print(f"    ⚠️ {filename} 切割後無有效 chunk，跳過。")
            continue

        # 加入 metadata
        for i, chunk in enumerate(chunks):
            chunk["source"] = filename
            chunk["source_hash"] = file_hash
            chunk["chunk_index"] = i

        # Step 4: Embedding
        contents = [c["content"] for c in chunks]
        embeddings = model.encode(contents, show_progress_bar=False)

        # Step 5: 若該來源有舊資料，先刪除再寫入
        if filename in existing_hashes:
            delete_by_source(conn, filename)
        insert_chunks(conn, chunks, embeddings)

        print(f"    ✅ {filename} → {len(chunks)} chunks 已寫入 pgvector。")
        processed_count += 1

    conn.close()
    print(
        f"\n📊 完成！新增/更新 {processed_count} 個檔案，"
        f"跳過 {skipped_count} 個未變更檔案。"
    )


if __name__ == "__main__":
    main()
