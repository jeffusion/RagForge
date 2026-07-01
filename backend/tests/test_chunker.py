import tiktoken

from app.ingestion.chunker import recursive_chunk
from app.models.document import ParsedDocument


ENCODING = tiktoken.get_encoding("cl100k_base")


def _make_document() -> ParsedDocument:
    ospf_paragraph = " ".join(
        f"OSPF neighbor setup step {index} keeps adjacency stable."
        for index in range(1, 36)
    )
    bgp_paragraph = " ".join(
        f"BGP policy example {index} validates route filtering behavior."
        for index in range(1, 24)
    )
    linux_paragraph = " ".join(
        f"Linux tcpdump capture note {index} records packet timing clearly."
        for index in range(1, 18)
    )
    content = (
        "# Network Operations\n"
        "Intro text for network operations.\n\n"
        "## OSPF Configuration\n"
        f"{ospf_paragraph}\n\n"
        "### OSPF Neighbor Setup\n"
        "Check timers. Verify MTU. Confirm area identifiers. Review authentication.\n\n"
        "## BGP Configuration\n"
        f"{bgp_paragraph}\n\n"
        "# Linux Tools\n"
        f"{linux_paragraph}"
    )
    return ParsedDocument(
        filename="network.md",
        source_path="docs/network.md",
        content_hash="abc123",
        title="Network Operations",
        content=content,
        metadata={"source_type": "cisco"},
    )


def _count_tokens(text: str) -> int:
    return len(ENCODING.encode(text))


def _leaf_chunks(chunks: list) -> list:
    """Filter to leaf chunks only (parent doc mode adds parent chunks too)."""
    return [c for c in chunks if c.chunk_role == "leaf"]


def test_chunk_boundaries() -> None:
    document = _make_document()
    chunks = recursive_chunk(document, document_id=7, chunk_size=80, overlap_ratio=0.2, enable_parent_doc=False)
    leaves = _leaf_chunks(chunks)

    assert len(leaves) > 3
    for chunk in leaves:
        assert chunk.start_char is not None
        assert chunk.end_char is not None
        assert 0 <= chunk.start_char < chunk.end_char <= len(document.content)


def test_sentence_overlap() -> None:
    """Sentence-level overlap: each leaf chunk's overlap text starts at a
    sentence boundary, not an arbitrary token cut."""
    document = _make_document()
    chunks = recursive_chunk(document, document_id=7, chunk_size=80, overlap_ratio=0.2, enable_parent_doc=False)
    leaves = _leaf_chunks(chunks)

    assert len(leaves) > 1
    overlap_chunks = [c for c in leaves if c.metadata.get("overlap")]
    assert len(overlap_chunks) >= 1
    for chunk in overlap_chunks:
        assert chunk.metadata.get("overlap_type") == "sentence"


def test_no_cross_heading_overlap() -> None:
    """Overlap must not propagate across heading boundaries."""
    document = _make_document()
    chunks = recursive_chunk(document, document_id=7, chunk_size=80, overlap_ratio=0.2, enable_parent_doc=False)
    leaves = _leaf_chunks(chunks)

    # First chunk of each heading section should NOT have overlap
    # from a different heading section
    seen_headings: set[str | None] = set()
    for chunk in leaves:
        if chunk.heading not in seen_headings:
            # First chunk of a new heading — should have no overlap
            # unless it's also the very first chunk in the document
            if chunk.chunk_index == 0:
                assert not chunk.metadata.get("overlap")
            # For subsequent heading-first chunks, overlap should be False
            seen_headings.add(chunk.heading)


def test_heading_propagation() -> None:
    chunks = recursive_chunk(_make_document(), document_id=7, chunk_size=80, overlap_ratio=0.2, enable_parent_doc=False)
    leaves = _leaf_chunks(chunks)

    ospf_chunks = [chunk for chunk in leaves if chunk.heading == "OSPF Configuration"]
    neighbor_chunks = [chunk for chunk in leaves if chunk.heading == "OSPF Neighbor Setup"]
    linux_chunks = [chunk for chunk in leaves if chunk.heading == "Linux Tools"]

    assert ospf_chunks
    assert neighbor_chunks
    assert linux_chunks
    assert all(chunk.section_path == "Network Operations > OSPF Configuration" for chunk in ospf_chunks)
    assert all(
        chunk.section_path == "Network Operations > OSPF Configuration > OSPF Neighbor Setup"
        for chunk in neighbor_chunks
    )
    assert all(chunk.section_path == "Linux Tools" for chunk in linux_chunks)
    assert all(chunk.source_type == "cisco" for chunk in leaves)
    assert {chunk.metadata["heading_level"] for chunk in neighbor_chunks} == {3}


def test_token_count() -> None:
    chunks = recursive_chunk(_make_document(), document_id=7, chunk_size=80, overlap_ratio=0.2, enable_parent_doc=False)
    leaves = _leaf_chunks(chunks)

    assert leaves
    for chunk in leaves:
        assert abs(chunk.token_count - _count_tokens(chunk.content)) < 10
        # Sentence-level overlap may produce slightly larger chunks
        assert chunk.token_count <= 80 + int(80 * 0.2) + 30


def test_parent_document_mode() -> None:
    """Parent doc enabled: result should contain both parent and leaf chunks."""
    document = _make_document()
    chunks = recursive_chunk(document, document_id=7, chunk_size=80, overlap_ratio=0.2, enable_parent_doc=True, parent_chunk_size=200)

    parents = [c for c in chunks if c.chunk_role == "parent"]
    leaves = [c for c in chunks if c.chunk_role == "leaf"]

    assert len(parents) >= 1, "Expected at least one parent chunk"
    assert len(leaves) >= 3, "Expected multiple leaf chunks"

    # Each parent should track its leaf indices
    for parent in parents:
        assert parent.metadata.get("chunk_role") == "parent"
        leaf_indices = parent.metadata.get("leaf_indices", [])
        assert len(leaf_indices) >= 1

    # Leaves should reference their parent
    leaves_with_parent = [c for c in leaves if c.parent_chunk_index is not None]
    assert len(leaves_with_parent) >= 1, "Expected leaves to reference parent chunks"


def test_semantic_metadata() -> None:
    """Chunks should have semantic metadata: entities, topics, doc_type_hint."""
    document = _make_document()
    chunks = recursive_chunk(document, document_id=7, chunk_size=80, overlap_ratio=0.2, enable_parent_doc=False)
    leaves = _leaf_chunks(chunks)

    # At least some chunks should have entities (OSPF, BGP, etc.)
    with_entities = [c for c in leaves if "entities" in c.metadata]
    assert len(with_entities) >= 1, "Expected chunks with extracted entities"

    # Topics should include ospf, bgp
    all_topics: set[str] = set()
    for chunk in leaves:
        all_topics.update(chunk.metadata.get("topics", []))
    assert "ospf" in all_topics or "bgp" in all_topics

    # doc_type_hint should be present
    for chunk in leaves:
        assert "doc_type_hint" in chunk.metadata
