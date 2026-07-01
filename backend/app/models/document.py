from typing import Optional

from pydantic import BaseModel


class ParsedDocument(BaseModel):
    filename: str
    source_path: str
    content_hash: str
    title: Optional[str] = None
    content: str  # 经 normalize() 处理后的清洗内容
    metadata: dict = {}


class Chunk(BaseModel):
    document_id: int
    chunk_index: int
    content: str
    token_count: int
    heading: Optional[str] = None
    section_path: Optional[str] = None
    start_char: Optional[int] = None
    end_char: Optional[int] = None
    source_type: Optional[str] = None
    metadata: dict = {}
    # --- Parent Document / Small-to-Big ---
    parent_chunk_index: Optional[int] = None  # 父 chunk 的 chunk_index（child 指向 parent）
    chunk_role: str = "leaf"  # "parent" | "leaf" — 父块用于 LLM 上下文，叶块用于检索
    # --- Contextual Retrieval ---
    context_prefix: Optional[str] = None  # LLM 生成的上下文前缀（Anthropic 方案）


class EmbeddedChunk(BaseModel):
    chunk_id: int
    embedding: list[float]
    model_name: str = "text-embedding-v4"
