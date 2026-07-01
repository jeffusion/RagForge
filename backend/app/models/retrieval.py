from datetime import datetime
from typing import Literal, Optional
from uuid import UUID

from pydantic import BaseModel


class RetrievedChunk(BaseModel):
    chunk_id: int
    document_id: Optional[int] = None
    chunk_index: int
    content: str
    source_doc: str
    section_path: Optional[str] = None
    start_char: Optional[int] = None
    end_char: Optional[int] = None
    score: float
    retrieval_method: Literal["dense", "bm25", "rrf"]


class RankedChunk(BaseModel):
    chunk_id: int
    document_id: Optional[int] = None
    chunk_index: int
    content: str
    source_doc: str
    section_path: Optional[str] = None
    start_char: Optional[int] = None
    end_char: Optional[int] = None
    rrf_score: float
    rerank_score: Optional[float] = None


class Citation(BaseModel):
    chunk_id: int
    document_id: Optional[int] = None
    source_doc: str
    section_path: Optional[str] = None
    chunk_index: Optional[int] = None
    display_label: Optional[str] = None
    heading: Optional[str] = None
    content_preview: Optional[str] = None
    score: Optional[float] = None
    start_char: Optional[int] = None
    end_char: Optional[int] = None


class IngestJob(BaseModel):
    job_id: UUID
    source_path: str
    status: Literal["pending", "processing", "completed", "failed"]
    documents_total: int = 0
    documents_imported: int = 0
    chunks_created: int = 0
    errors: list[dict] = []
    created_at: Optional[datetime] = None
    updated_at: Optional[datetime] = None
