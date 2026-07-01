"""Advanced recursive chunker with four enhancement strategies:

1. **Sentence-level overlap** — overlap at sentence boundaries instead of
   arbitrary token cuts; no cross-heading contamination.
2. **Parent Document / Small-to-Big** — each document split into parent
   chunks (large, for LLM context) and leaf chunks (small, for retrieval).
   Leaf chunks reference their parent via parent_chunk_index.
3. **Contextual Retrieval** (Anthropic) — LLM generates a short context
   prefix for each chunk so embeddings and BM25 capture document-level
   semantics, not just local text.
4. **Semantic metadata** — extracts key entities, document type hints, and
   topic labels from chunk content, stored in chunk metadata.
"""

import logging
import re
from dataclasses import dataclass, field
from typing import Optional

import tiktoken

from app.models.document import Chunk, ParsedDocument

logger = logging.getLogger(__name__)

_ENCODING = tiktoken.get_encoding("cl100k_base")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
_SENTENCE_BOUNDARY_RE = re.compile(r"(?<=[.?!。？！\n])\s+")
_CN_SENTENCE_RE = re.compile(r"(?<=[。？！；])")
_KEYWORD_RE = re.compile(
    r"\b(?:OSPF|BGP|IS-IS|MPLS|VPN|VLAN|STP|RSTP|LDP|RSVP|EIGRP|IGP|EGP"
    r"|TCP|UDP|ICMP|ARP|NAT|DHCP|DNS|HTTP|SSH|TLS|IPsec|SNMP|Netconf"
    r"|YANG|REST|gRPC|VXLAN|EVPN|BFD|PIM|IGMP|PBR|QoS|ACL|Route[- ]?Map"
    r"|prefix[- ]?list|community[- ]?list|AS(?:\s|\d)|Route[- ]?Reflector"
    r"|RR|DR|BDR|LSA|LSDB|SPF|area\s*\d|neighbor|peer|import|export"
    r"|RFC\s*\d+)\b",
    re.IGNORECASE,
)
_TOPIC_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"\bOSPF\b", re.I), "ospf"),
    (re.compile(r"\bBGP\b", re.I), "bgp"),
    (re.compile(r"\bIS-IS\b", re.I), "is-is"),
    (re.compile(r"\bMPLS\b", re.I), "mpls"),
    (re.compile(r"\bVXLAN\b", re.I), "vxlan"),
    (re.compile(r"\bEVPN\b", re.I), "evpn"),
    (re.compile(r"\bQoS\b", re.I), "qos"),
    (re.compile(r"\bIPsec\b", re.I), "ipsec"),
    (re.compile(r"\bVLAN\b", re.I), "vlan"),
    (re.compile(r"\bRoute[- ]?Reflector\b|\bRR\b", re.I), "route-reflector"),
    (re.compile(r"\bDR\b|\bBDR\b", re.I), "ospf-dr"),
    (re.compile(r"\bACL\b", re.I), "acl"),
    (re.compile(r"\bSNMP\b", re.I), "snmp"),
    (re.compile(r"\bNetconf\b", re.I), "netconf"),
    (re.compile(r"\bYANG\b", re.I), "yang"),
]


# ---------------------------------------------------------------------------
# Internal data structures
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class _Section:
    content: str
    heading: Optional[str]
    section_path: Optional[str]
    heading_level: Optional[int]
    start_char: int
    end_char: int


@dataclass(frozen=True)
class _TextSpan:
    content: str
    start_char: int
    end_char: int


@dataclass
class _ParentChunk:
    """In-memory parent chunk produced during two-pass splitting."""
    chunk_index: int
    content: str
    heading: Optional[str] = None
    section_path: Optional[str] = None
    start_char: int = 0
    end_char: int = 0
    leaf_indices: list[int] = field(default_factory=list)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def recursive_chunk(
    document: ParsedDocument,
    document_id: int,
    chunk_size: int = 512,
    overlap_ratio: float = 0.2,
    parent_chunk_size: int = 2048,
    enable_parent_doc: bool = True,
    enable_contextual_retrieval: bool = False,
    context_model_client: Optional[object] = None,
    context_model_name: str = "deepseek-chat",
) -> list[Chunk]:
    """Chunk a document with advanced strategies.

    Args:
        document: Parsed document to chunk.
        document_id: FK to documents table.
        chunk_size: Target leaf chunk size in tokens.
        overlap_ratio: Fraction of chunk_size for sentence-level overlap.
        parent_chunk_size: Target parent chunk size in tokens (for
            small-to-big retrieval).
        enable_parent_doc: Enable parent document two-pass splitting.
        enable_contextual_retrieval: Enable Anthropic-style context prefix
            generation for each chunk.
        context_model_client: OpenAI-compatible async client for context
            prefix generation (required if enable_contextual_retrieval).
        context_model_name: Model name for context prefix generation.

    Returns:
        Flat list of Chunks.  Parent chunks come first (chunk_role="parent"),
        then leaf chunks (chunk_role="leaf") with parent_chunk_index set.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if overlap_ratio < 0:
        raise ValueError("overlap_ratio must be non-negative")

    source_type = document.metadata.get("source_type") if document.metadata else None
    overlap_tokens = int(chunk_size * overlap_ratio)

    # --- Pass 1: Split into sections, then into leaf chunks ---
    # Key fix: previous_content resets at each section boundary (no cross-heading contamination)
    all_leaf_chunks: list[Chunk] = []
    previous_content = ""  # resets per section below
    global_chunk_index = 0

    for section in _split_heading_sections(document.content):
        section_leaf_spans = _split_section(section, chunk_size)
        for span in section_leaf_spans:
            # Sentence-level overlap: pull trailing complete sentences from
            # previous chunk instead of arbitrary token suffix
            overlap_text = (
                _sentence_suffix(previous_content, overlap_tokens)
                if all_leaf_chunks
                else ""
            )
            content = _join_overlap(overlap_text, span.content)
            metadata: dict = {
                "heading_level": section.heading_level,
                "overlap": bool(overlap_text),
                "overlap_type": "sentence" if overlap_text else None,
            }
            # Semantic metadata enrichment
            metadata.update(_extract_semantic_metadata(content))

            all_leaf_chunks.append(
                Chunk(
                    document_id=document_id,
                    chunk_index=global_chunk_index,
                    content=content,
                    token_count=_count_tokens(content),
                    heading=section.heading,
                    section_path=section.section_path,
                    start_char=span.start_char,
                    end_char=span.end_char,
                    source_type=source_type,
                    metadata=metadata,
                    parent_chunk_index=None,  # filled in pass 2
                    chunk_role="leaf",
                    context_prefix=None,  # filled in contextual pass
                )
            )
            global_chunk_index += 1
            previous_content = content

        # FIX: reset previous_content at section boundary to prevent
        # cross-heading overlap contamination
        previous_content = ""

    # --- Pass 2: Build parent chunks (small-to-big) ---
    parent_chunks: list[Chunk] = []
    if enable_parent_doc:
        parents = _build_parent_chunks(
            document.content, document_id, global_chunk_index, parent_chunk_size, source_type
        )
        for parent in parents:
            parent_chunks.append(
                Chunk(
                    document_id=document_id,
                    chunk_index=parent.chunk_index,
                    content=parent.content,
                    token_count=_count_tokens(parent.content),
                    heading=parent.heading,
                    section_path=parent.section_path,
                    start_char=parent.start_char,
                    end_char=parent.end_char,
                    source_type=source_type,
                    metadata={
                        "chunk_role": "parent",
                        "leaf_indices": parent.leaf_indices,
                    },
                    parent_chunk_index=None,
                    chunk_role="parent",
                    context_prefix=None,
                )
            )
        # Map each leaf to its parent's chunk_index
        for parent in parents:
            for leaf_idx in parent.leaf_indices:
                if 0 <= leaf_idx < len(all_leaf_chunks):
                    all_leaf_chunks[leaf_idx] = all_leaf_chunks[leaf_idx].model_copy(
                        update={"parent_chunk_index": parent.chunk_index}
                    )

    # Combine: parents first, then leaves
    result = parent_chunks + all_leaf_chunks

    # --- Pass 3 (optional): Contextual Retrieval prefix ---
    if enable_contextual_retrieval and context_model_client is not None:
        import asyncio

        result = asyncio.get_event_loop().run_until_complete(
            _add_context_prefixes(
                result, document, context_model_client, context_model_name
            )
        )

    return result


async def recursive_chunk_async(
    document: ParsedDocument,
    document_id: int,
    chunk_size: int = 512,
    overlap_ratio: float = 0.2,
    parent_chunk_size: int = 2048,
    enable_parent_doc: bool = True,
    enable_contextual_retrieval: bool = False,
    context_model_client: Optional[object] = None,
    context_model_name: str = "deepseek-chat",
) -> list[Chunk]:
    """Async variant — supports awaiting contextual retrieval LLM calls."""
    # Run synchronous chunking first
    chunks = recursive_chunk(
        document, document_id, chunk_size, overlap_ratio,
        parent_chunk_size, enable_parent_doc,
        # Do contextual retrieval separately in async context
        enable_contextual_retrieval=False,
    )

    if enable_contextual_retrieval and context_model_client is not None:
        chunks = await _add_context_prefixes(
            chunks, document, context_model_client, context_model_name
        )

    return chunks


# ---------------------------------------------------------------------------
# Parent Document / Small-to-Big
# ---------------------------------------------------------------------------

def _build_parent_chunks(
    doc_content: str,
    document_id: int,
    start_index: int,
    parent_chunk_size: int,
    source_type: Optional[str],
) -> list[_ParentChunk]:
    """Group consecutive leaf-size spans into parent-sized chunks.

    Strategy: merge adjacent sections until parent_chunk_size is reached,
    then start a new parent.  Each parent tracks which leaf chunk_indices
    belong to it (for retrieval-time expansion).
    """
    sections = _split_heading_sections(doc_content)

    # Re-create leaf spans to get their indices — same logic as the main pass
    # but we just need to track which logical leaf goes in which parent.
    parents: list[_ParentChunk] = []
    current_parts: list[str] = []
    current_heading: Optional[str] = None
    current_section_path: Optional[str] = None
    current_start: int = 0
    current_end: int = 0
    current_leaf_indices: list[int] = []
    leaf_counter = 0

    for section in sections:
        leaf_spans = _split_section(section, parent_chunk_size // 4 or 512)
        for _span in leaf_spans:
            candidate = "\n\n".join(current_parts + [_span.content]) if current_parts else _span.content
            if current_parts and _count_tokens(candidate) > parent_chunk_size:
                # Flush current parent
                parent = _ParentChunk(
                    chunk_index=start_index + len(parents),
                    content="\n\n".join(current_parts),
                    heading=current_heading,
                    section_path=current_section_path,
                    start_char=current_start,
                    end_char=current_end,
                    leaf_indices=list(current_leaf_indices),
                )
                parents.append(parent)
                # Reset
                current_parts = [_span.content]
                current_heading = section.heading
                current_section_path = section.section_path
                current_start = _span.start_char
                current_end = _span.end_char
                current_leaf_indices = [leaf_counter]
            else:
                if not current_parts:
                    current_heading = section.heading
                    current_section_path = section.section_path
                    current_start = _span.start_char
                current_parts.append(_span.content)
                current_end = _span.end_char
                current_leaf_indices.append(leaf_counter)

            leaf_counter += 1

    if current_parts:
        parents.append(
            _ParentChunk(
                chunk_index=start_index + len(parents),
                content="\n\n".join(current_parts),
                heading=current_heading,
                section_path=current_section_path,
                start_char=current_start,
                end_char=current_end,
                leaf_indices=list(current_leaf_indices),
            )
        )

    return parents


# ---------------------------------------------------------------------------
# Contextual Retrieval (Anthropic)
# ---------------------------------------------------------------------------

_CONTEXT_PROMPT = """\
You are an expert at document analysis. Given the full document and a specific chunk extracted from it, provide a brief context (2-3 sentences) that explains what this chunk is about within the broader document. This context will be prepended to the chunk to improve retrieval accuracy.

<Document>
{document}
</Document>

<Chunk>
{chunk}
</Chunk>

Provide ONLY the context text, nothing else. The context should help a reader understand what this chunk refers to without seeing the rest of the document."""

_MAX_CONTEXT_DOC_TOKENS = 8000  # truncate doc to avoid huge prompts


async def _add_context_prefixes(
    chunks: list[Chunk],
    document: ParsedDocument,
    client: object,
    model_name: str,
) -> list[Chunk]:
    """Generate context prefixes for each chunk using LLM (Anthropic method).

    Each chunk gets a short context prefix that situates it within the
    document, improving both dense and BM25 retrieval.
    """
    doc_text = document.content
    if _count_tokens(doc_text) > _MAX_CONTEXT_DOC_TOKENS:
        tokens = _ENCODING.encode(doc_text)[:_MAX_CONTEXT_DOC_TOKENS]
        doc_text = _ENCODING.decode(tokens)

    updated: list[Chunk] = []
    for chunk in chunks:
        if chunk.chunk_role == "parent":
            # Parents are large enough; skip contextual enrichment
            updated.append(chunk)
            continue

        try:
            # client is expected to be an openai AsyncOpenAI instance
            resp = await client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "user", "content": _CONTEXT_PROMPT.format(
                        document=doc_text, chunk=chunk.content[:2000]
                    )}
                ],
                max_tokens=150,
                temperature=0.0,
            )
            prefix = resp.choices[0].message.content.strip()
            context_prefix = f"[Context] {prefix}\n\n"
        except Exception:
            logger.warning("context_prefix_generation_failed", exc_info=True)
            context_prefix = None

        updated.append(
            chunk.model_copy(update={"context_prefix": context_prefix})
        )

    return updated


# ---------------------------------------------------------------------------
# Semantic Metadata
# ---------------------------------------------------------------------------

def _extract_semantic_metadata(content: str) -> dict:
    """Extract entities, topics, and document-type hints from chunk content."""
    metadata: dict = {}

    # --- Named entities (protocol / RFC / technology keywords) ---
    entities = sorted({m.group(0) for m in _KEYWORD_RE.finditer(content)})
    if entities:
        metadata["entities"] = entities[:20]  # cap to avoid bloat

    # --- Topic classification ---
    topics = sorted({
        label
        for pattern, label in _TOPIC_PATTERNS
        if pattern.search(content)
    })
    if topics:
        metadata["topics"] = topics

    # --- Document type hint ---
    metadata["doc_type_hint"] = _infer_doc_type(content)

    return metadata


def _infer_doc_type(content: str) -> str:
    """Heuristic document type classification."""
    # RFC / standard
    if re.search(r"\bRFC\s*\d+", content):
        return "rfc"
    # Configuration snippet
    if re.search(r"^(?:router|interface|vlan|access-list|route-map|prefix-list|class-map|policy-map)\b", content, re.MULTILINE):
        return "config"
    # Command output / log
    if re.search(r"^(?:show|display|debug|ping|traceroute)\b", content, re.MULTILINE):
        return "cli-output"
    # Tutorial / explanation
    if re.search(r"\b(?:步骤|配置|步骤|如何|how\s+to|configure|setup)\b", content, re.I):
        return "tutorial"
    # Default
    if len(content) > 1000:
        return "article"
    return "fragment"


# ---------------------------------------------------------------------------
# Heading section splitting (unchanged logic, preserved for stability)
# ---------------------------------------------------------------------------

def _split_heading_sections(content: str) -> list[_Section]:
    headings = list(_HEADING_RE.finditer(content))
    if not headings:
        return [
            _Section(
                content=content,
                heading=None,
                section_path=None,
                heading_level=None,
                start_char=0,
                end_char=len(content),
            )
        ]

    sections: list[_Section] = []
    heading_stack: list[tuple[int, str]] = []

    if headings[0].start() > 0:
        preface = content[: headings[0].start()].strip()
        if preface:
            sections.append(
                _Section(
                    content=preface,
                    heading=None,
                    section_path=None,
                    heading_level=None,
                    start_char=content.find(preface),
                    end_char=content.find(preface) + len(preface),
                )
            )

    for index, match in enumerate(headings):
        level = len(match.group(1))
        heading = match.group(2).strip()
        section_start = match.start()
        section_end = headings[index + 1].start() if index + 1 < len(headings) else len(content)
        section_text = content[section_start:section_end].strip()
        if not section_text:
            continue

        heading_stack = [
            (item_level, item_heading)
            for item_level, item_heading in heading_stack
            if item_level < level
        ]
        heading_stack.append((level, heading))

        start_char = content.find(section_text, section_start, section_end)
        sections.append(
            _Section(
                content=section_text,
                heading=heading,
                section_path=" > ".join(item_heading for _, item_heading in heading_stack),
                heading_level=level,
                start_char=start_char,
                end_char=start_char + len(section_text),
            )
        )

    return sections


# ---------------------------------------------------------------------------
# Leaf-level splitting helpers
# ---------------------------------------------------------------------------

def _split_section(section: _Section, chunk_size: int) -> list[_TextSpan]:
    if _count_tokens(section.content) <= chunk_size:
        return [_TextSpan(section.content, section.start_char, section.end_char)]
    return _merge_units(_paragraph_spans(section), chunk_size)


def _paragraph_spans(section: _Section) -> list[_TextSpan]:
    spans: list[_TextSpan] = []
    for match in re.finditer(r"\S(?:.*?\S)?(?=\n{2,}|\Z)", section.content, re.DOTALL):
        paragraph = match.group(0).strip()
        if not paragraph:
            continue
        start = section.content.find(paragraph, match.start(), match.end())
        spans.append(
            _TextSpan(
                paragraph,
                section.start_char + start,
                section.start_char + start + len(paragraph),
            )
        )
    return spans


def _merge_units(units: list[_TextSpan], chunk_size: int) -> list[_TextSpan]:
    chunks: list[_TextSpan] = []
    current_parts: list[str] = []
    current_start: int | None = None
    current_end: int | None = None

    for unit in units:
        source_units = _sentence_spans(unit) if _count_tokens(unit.content) > chunk_size else [unit]
        for source_unit in source_units:
            for piece in _token_window_spans(source_unit, chunk_size):
                candidate = _join_parts(current_parts + [piece.content])
                if current_parts and _count_tokens(candidate) > chunk_size:
                    chunks.append(_TextSpan(_join_parts(current_parts), current_start or 0, current_end or 0))
                    current_parts = [piece.content]
                    current_start = piece.start_char
                    current_end = piece.end_char
                else:
                    if current_start is None:
                        current_start = piece.start_char
                    current_parts.append(piece.content)
                    current_end = piece.end_char

    if current_parts:
        chunks.append(_TextSpan(_join_parts(current_parts), current_start or 0, current_end or 0))

    return chunks


def _sentence_spans(span: _TextSpan) -> list[_TextSpan]:
    sentences: list[_TextSpan] = []
    cursor = 0
    for match in _SENTENCE_BOUNDARY_RE.finditer(span.content):
        sentence = span.content[cursor : match.start()].strip()
        if sentence:
            start = span.content.find(sentence, cursor, match.start())
            sentences.append(_TextSpan(sentence, span.start_char + start, span.start_char + start + len(sentence)))
        cursor = match.end()

    sentence = span.content[cursor:].strip()
    if sentence:
        start = span.content.find(sentence, cursor)
        sentences.append(_TextSpan(sentence, span.start_char + start, span.start_char + start + len(sentence)))

    return sentences


def _token_window_spans(span: _TextSpan, chunk_size: int) -> list[_TextSpan]:
    if _count_tokens(span.content) <= chunk_size:
        return [span]

    words = list(re.finditer(r"\S+", span.content))
    if not words:
        return []

    windows: list[_TextSpan] = []
    current_words: list[re.Match[str]] = []
    for word in words:
        candidate = " ".join(item.group(0) for item in current_words + [word])
        if current_words and _count_tokens(candidate) > chunk_size:
            windows.append(_span_from_words(span, current_words))
            current_words = [word]
        else:
            current_words.append(word)

    if current_words:
        windows.append(_span_from_words(span, current_words))

    return windows


def _span_from_words(span: _TextSpan, words: list[re.Match[str]]) -> _TextSpan:
    start = words[0].start()
    end = words[-1].end()
    return _TextSpan(span.content[start:end], span.start_char + start, span.start_char + end)


# ---------------------------------------------------------------------------
# Overlap helpers — sentence-level, not token-level
# ---------------------------------------------------------------------------

def _join_parts(parts: list[str]) -> str:
    return " ".join(part for part in parts if part)


def _join_overlap(overlap_text: str, content: str) -> str:
    if not overlap_text:
        return content
    return f"{overlap_text}\n\n{content}"


def _sentence_suffix(content: str, target_tokens: int) -> str:
    """Extract the trailing N tokens of content, but snapped to sentence
    boundaries to avoid cutting mid-sentence.

    Tries both Chinese and English sentence boundaries.  Falls back to
    token-level suffix only if no sentence boundary is found.
    """
    if target_tokens <= 0 or not content:
        return ""

    tokens = _ENCODING.encode(content)
    if len(tokens) <= target_tokens:
        return content

    # Get the raw token suffix
    raw_suffix = _ENCODING.decode(tokens[-target_tokens:])

    # Try to snap forward to the first sentence boundary in the suffix
    # (English boundaries)
    for pattern in (_SENTENCE_BOUNDARY_RE, _CN_SENTENCE_RE):
        match = pattern.search(raw_suffix)
        if match:
            snapped = raw_suffix[match.end():].strip()
            if snapped:
                return snapped

    # No sentence boundary found — fall back to raw token suffix
    return raw_suffix


def _token_suffix(content: str, token_count: int) -> str:
    """Legacy token-level suffix (kept for backward compat)."""
    if token_count <= 0 or not content:
        return ""
    tokens = _ENCODING.encode(content)
    return _ENCODING.decode(tokens[-token_count:])


def _count_tokens(content: str) -> int:
    return len(_ENCODING.encode(content))
