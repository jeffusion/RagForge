import asyncio
import json
import tempfile
from dataclasses import dataclass
from email.parser import BytesParser
from email.policy import default
from pathlib import Path
from urllib.parse import parse_qs
from uuid import UUID

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import Settings, get_settings
import logging

from app.ingestion.chunker import recursive_chunk_async

logger = logging.getLogger(__name__)


def _get_context_client(settings: Settings) -> "AsyncOpenAI":
    """Create an OpenAI-compatible async client for contextual retrieval prefix generation."""
    from openai import AsyncOpenAI

    return AsyncOpenAI(api_key=settings.DEEPSEEK_API_KEY, base_url=settings.DEEPSEEK_BASE_URL)
from app.ingestion.db import get_session, get_session_factory
from app.ingestion.embedder import generate_embeddings, EmbeddingError
from app.ingestion.parser import (
    parse_docx,
    parse_file,
    parse_html,
    parse_markdown,
    parse_pdf,
    parse_pptx,
    parse_txt,
)
from app.models.document import Chunk, ParsedDocument
from app.models.retrieval import IngestJob


router = APIRouter(prefix="", tags=["ingestion"])


@dataclass(frozen=True)
class _IngestionInput:
    source_path: str
    uploaded_filename: str | None = None
    uploaded_content: bytes | None = None


@router.post("/ingestion", status_code=status.HTTP_202_ACCEPTED)
async def create_ingestion(
    request: Request,
    session: AsyncSession = Depends(get_session),
) -> dict[str, str]:
    ingestion_input = await _read_ingestion_input(request)
    result = await session.execute(
        text(
            """
            INSERT INTO ingestion_jobs (source_path, status)
            VALUES (:source_path, 'pending')
            RETURNING id
            """
        ),
        {"source_path": ingestion_input.source_path},
    )
    job_id = result.scalar_one()
    await session.commit()

    asyncio.create_task(_run_ingestion_job(job_id, ingestion_input))
    return {"job_id": str(job_id), "status": "pending"}


@router.get("/ingestion/jobs/{job_id}", response_model=IngestJob)
async def get_ingestion_job(
    job_id: UUID,
    session: AsyncSession = Depends(get_session),
) -> IngestJob:
    job = await _fetch_job(session, job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Ingestion job not found")
    return job


async def _run_ingestion_job(job_id: UUID, ingestion_input: _IngestionInput) -> None:
    async with get_session_factory()() as session:
        try:
            await _update_job(session, job_id, status="processing")
            documents = _parse_input(ingestion_input)
            chunks_created = 0
            documents_imported = 0
            embeddings_created = 0

            settings = get_settings()

            for document in documents:
                document_id = await _upsert_document(session, document)
                chunks = await recursive_chunk_async(
                    document,
                    document_id=document_id,
                    chunk_size=settings.CHUNK_SIZE,
                    overlap_ratio=settings.CHUNK_OVERLAP_RATIO,
                    parent_chunk_size=settings.PARENT_CHUNK_SIZE,
                    enable_parent_doc=settings.PARENT_DOC_ENABLED,
                    enable_contextual_retrieval=settings.CONTEXTUAL_RETRIEVAL_ENABLED,
                    context_model_client=_get_context_client(settings) if settings.CONTEXTUAL_RETRIEVAL_ENABLED else None,
                    context_model_name=settings.DEEPSEEK_MODEL,
                )
                chunk_ids = await _replace_chunks(session, document_id, chunks)
                await session.commit()
                chunks_created += len(chunks)
                documents_imported += 1

                embeddings_created += await _embed_new_chunks(session, chunk_ids, chunks, settings)

            await _update_job(
                session,
                job_id,
                status="completed",
                documents_total=len(documents),
                documents_imported=documents_imported,
                chunks_created=chunks_created,
            )
        except Exception as exc:
            await session.rollback()
            await _update_job(
                session,
                job_id,
                status="failed",
                errors=[{"filename": ingestion_input.source_path, "error": type(exc).__name__, "message": str(exc)}],
            )


async def _fetch_job(session: AsyncSession, job_id: UUID) -> IngestJob | None:
    result = await session.execute(
        text(
            """
            SELECT id, source_path, status, documents_total, documents_imported,
                   chunks_created, errors, created_at, updated_at
            FROM ingestion_jobs
            WHERE id = :job_id
            """
        ),
        {"job_id": job_id},
    )
    row = result.mappings().one_or_none()
    if row is None:
        return None
    return IngestJob(
        job_id=row["id"],
        source_path=row["source_path"],
        status=row["status"],
        documents_total=row["documents_total"] or 0,
        documents_imported=row["documents_imported"] or 0,
        chunks_created=row["chunks_created"] or 0,
        errors=row["errors"] or [],
        created_at=row["created_at"],
        updated_at=row["updated_at"],
    )


async def _update_job(
    session: AsyncSession,
    job_id: UUID,
    status: str,
    documents_total: int | None = None,
    documents_imported: int | None = None,
    chunks_created: int | None = None,
    errors: list[dict] | None = None,
) -> None:
    await session.execute(
        text(
            """
            UPDATE ingestion_jobs
            SET status = :status,
                documents_total = COALESCE(:documents_total, documents_total),
                documents_imported = COALESCE(:documents_imported, documents_imported),
                chunks_created = COALESCE(:chunks_created, chunks_created),
                errors = COALESCE(CAST(:errors AS jsonb), errors),
                updated_at = now()
            WHERE id = :job_id
            """
        ),
        {
            "job_id": job_id,
            "status": status,
            "documents_total": documents_total,
            "documents_imported": documents_imported,
            "chunks_created": chunks_created,
            "errors": json.dumps(errors) if errors is not None else None,
        },
    )
    await session.commit()


async def _upsert_document(session: AsyncSession, document: ParsedDocument) -> int:
    content_type = document.metadata.get("content_type") if document.metadata else None
    result = await session.execute(
        text(
            """
            INSERT INTO documents (
                filename, source_path, content_hash, file_size, content_type,
                title, source_type, version, ingestion_status, metadata
            )
            VALUES (
                :filename, :source_path, :content_hash, :file_size, :content_type,
                :title, :source_type, 1, 'processing', CAST(:metadata AS jsonb)
            )
            ON CONFLICT (source_path) DO UPDATE
            SET content_hash = EXCLUDED.content_hash,
                file_size = EXCLUDED.file_size,
                content_type = EXCLUDED.content_type,
                title = EXCLUDED.title,
                source_type = EXCLUDED.source_type,
                version = documents.version + 1,
                ingestion_status = 'processing',
                metadata = EXCLUDED.metadata,
                updated_at = now()
            RETURNING id
            """
        ),
        {
            "filename": document.filename,
            "source_path": document.source_path,
            "content_hash": document.content_hash,
            "file_size": len(document.content.encode("utf-8")),
            "content_type": content_type,
            "title": document.title,
            "source_type": document.metadata.get("source_type") if document.metadata else None,
            "metadata": json.dumps(document.metadata),
        },
    )
    document_id = result.scalar_one()
    await session.execute(
        text("DELETE FROM chunks WHERE document_id = :document_id"),
        {"document_id": document_id},
    )
    return document_id


async def _replace_chunks(session: AsyncSession, document_id: int, chunks: list[Chunk]) -> list[int]:
    """Insert chunks for a document and return their IDs."""
    chunk_ids: list[int] = []
    for chunk in chunks:
        result = await session.execute(
            text(
                """
                INSERT INTO chunks (
                    document_id, chunk_index, content, token_count, heading,
                    section_path, start_char, end_char, source_type, metadata,
                    parent_chunk_index, chunk_role, context_prefix
                )
                VALUES (
                    :document_id, :chunk_index, :content, :token_count, :heading,
                    :section_path, :start_char, :end_char, :source_type, CAST(:metadata AS jsonb),
                    :parent_chunk_index, :chunk_role, :context_prefix
                )
                RETURNING id
                """
            ),
            {
                "document_id": document_id,
                "chunk_index": chunk.chunk_index,
                "content": (chunk.context_prefix or "") + chunk.content,
                "token_count": chunk.token_count,
                "heading": chunk.heading,
                "section_path": chunk.section_path,
                "start_char": chunk.start_char,
                "end_char": chunk.end_char,
                "source_type": chunk.source_type,
                "metadata": json.dumps(chunk.metadata),
                "parent_chunk_index": chunk.parent_chunk_index,
                "chunk_role": chunk.chunk_role,
                "context_prefix": chunk.context_prefix,
            },
        )
        chunk_ids.append(result.scalar_one())
    await session.execute(
        text("UPDATE documents SET ingestion_status = 'completed', updated_at = now() WHERE id = :document_id"),
        {"document_id": document_id},
    )
    return chunk_ids


async def _embed_new_chunks(
    session: AsyncSession,
    chunk_ids: list[int],
    chunks: list[Chunk],
    settings: Settings,
) -> int:
    if not chunk_ids or not chunks:
        return 0
    try:
        embeddings = await generate_embeddings(
            [(c.context_prefix or "") + c.content for c in chunks], settings
        )
    except EmbeddingError:
        logger.warning("ingestion_embedding_failed", exc_info=True)
        return 0

    if len(embeddings) != len(chunk_ids):
        logger.warning(
            "ingestion_embedding_count_mismatch expected=%d got=%d",
            len(chunk_ids), len(embeddings),
        )
        return 0

    written = 0
    for chunk_id, embedding in zip(chunk_ids, embeddings):
        emb_str = "[" + ",".join(f"{v:.8f}" for v in embedding) + "]"
        try:
            await session.execute(
                text(
                    """
                    INSERT INTO chunk_embeddings (chunk_id, embedding, model_name)
                    VALUES (:chunk_id, (:emb)::vector, :model_name)
                    ON CONFLICT (chunk_id) DO UPDATE
                    SET embedding = (:emb)::vector, model_name = :model_name
                    """
                ),
                {
                    "chunk_id": chunk_id,
                    "emb": emb_str,
                    "model_name": settings.EMBEDDING_MODEL,
                },
            )
            written += 1
        except Exception:
            logger.warning("ingestion_embedding_write_failed chunk_id=%s", chunk_id, exc_info=True)

    await session.commit()
    return written


def _parse_input(ingestion_input: _IngestionInput) -> list[ParsedDocument]:
    if ingestion_input.uploaded_content is not None:
        return [_parse_uploaded_file(ingestion_input)]

    source = Path(ingestion_input.source_path)
    if source.is_file():
        return [parse_file(str(source))]
    if source.is_dir():
        return [
            parse_file(str(path))
            for path in sorted(source.rglob("*"))
            if path.suffix.lower() in {".md", ".txt", ".pdf", ".html", ".htm", ".docx", ".pptx"}
        ]
    raise FileNotFoundError(f"Source path does not exist: {ingestion_input.source_path}")


def _parse_uploaded_file(ingestion_input: _IngestionInput) -> ParsedDocument:
    filename = ingestion_input.uploaded_filename or Path(ingestion_input.source_path).name
    suffix = Path(filename).suffix.lower()
    content = ingestion_input.uploaded_content or b""
    if suffix == ".md":
        return parse_markdown(content.decode("utf-8"), ingestion_input.source_path)
    if suffix == ".txt":
        return parse_txt(content.decode("utf-8"), ingestion_input.source_path)
    if suffix == ".pdf":
        return parse_pdf(content, ingestion_input.source_path)
    if suffix in {".html", ".htm"}:
        return parse_html(content, ingestion_input.source_path)
    if suffix == ".docx":
        return parse_docx(content, ingestion_input.source_path)
    if suffix == ".pptx":
        return parse_pptx(content, ingestion_input.source_path)

    upload_dir = Path(tempfile.gettempdir()) / "rag_ingestion_uploads"
    upload_dir.mkdir(parents=True, exist_ok=True)
    upload_path = upload_dir / filename
    upload_path.write_bytes(content)
    return parse_file(str(upload_path))


async def _read_ingestion_input(request: Request) -> _IngestionInput:
    content_type = request.headers.get("content-type", "")
    body = await request.body()

    if content_type.startswith("multipart/form-data"):
        return _parse_multipart_body(content_type, body)
    if content_type.startswith("application/x-www-form-urlencoded"):
        fields = parse_qs(body.decode("utf-8"), keep_blank_values=True)
        path = fields.get("path", fields.get("source_path", [""]))[0]
        return _input_from_path(path)
    if content_type.startswith("application/json"):
        payload = await request.json()
        return _input_from_path(str(payload.get("path") or payload.get("source_path") or ""))

    raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Expected file or path input")


def _parse_multipart_body(content_type: str, body: bytes) -> _IngestionInput:
    message = BytesParser(policy=default).parsebytes(
        f"Content-Type: {content_type}\r\nMIME-Version: 1.0\r\n\r\n".encode("utf-8") + body
    )
    path_value = ""

    for part in message.iter_parts():
        name = part.get_param("name", header="content-disposition")
        if name == "path":
            payload = part.get_payload(decode=True) or b""
            path_value = payload.decode(part.get_content_charset() or "utf-8").strip()
        if name == "file":
            filename = part.get_filename() or "uploaded"
            return _IngestionInput(source_path=filename, uploaded_filename=filename, uploaded_content=part.get_payload(decode=True) or b"")

    return _input_from_path(path_value)


def _input_from_path(path: str) -> _IngestionInput:
    if not path:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Either file or path is required")
    return _IngestionInput(source_path=path)
