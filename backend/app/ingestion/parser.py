import hashlib
import io
import re
from pathlib import Path

from app.models.document import ParsedDocument


ZERO_WIDTH_CHARS = "\u200b\ufeff\u2028\u2029"


def normalize(content: str) -> str:
    content = content.replace("\r\n", "\n").replace("\r", "\n")
    content = content.translate({ord(char): None for char in ZERO_WIDTH_CHARS})
    content = "\n".join(line.rstrip() for line in content.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", content)


def parse_markdown(content: str, source_path: str) -> ParsedDocument:
    normalized_content = normalize(content)
    path = Path(source_path)
    title = _extract_markdown_title(normalized_content) or path.name
    return _build_parsed_document(
        filename=path.name,
        source_path=source_path,
        title=title,
        content=normalized_content,
        content_type="markdown",
    )


def parse_txt(content: str, source_path: str) -> ParsedDocument:
    normalized_content = normalize(content)
    path = Path(source_path)
    return _build_parsed_document(
        filename=path.name,
        source_path=source_path,
        title=path.name,
        content=normalized_content,
        content_type="txt",
    )


def parse_pdf(content: bytes, source_path: str) -> ParsedDocument:
    import fitz  # type: ignore[import-untyped]

    with fitz.open(stream=content, filetype="pdf") as document:
        extracted_text = "\n".join(page.get_text() for page in document)

    normalized_content = normalize(extracted_text)
    path = Path(source_path)
    title = _first_non_empty_line(normalized_content) or path.name
    return _build_parsed_document(
        filename=path.name,
        source_path=source_path,
        title=title,
        content=normalized_content,
        content_type="pdf",
    )


def parse_html(content: bytes, source_path: str) -> ParsedDocument:
    from bs4 import BeautifulSoup

    decoded_content = content.decode("utf-8")
    soup = BeautifulSoup(decoded_content, "html.parser")
    extracted_text = soup.get_text(separator="\n", strip=True)
    normalized_content = normalize(extracted_text)
    path = Path(source_path)
    title = soup.title.string.strip() if soup.title and soup.title.string else path.name
    return _build_parsed_document(
        filename=path.name,
        source_path=source_path,
        title=title,
        content=normalized_content,
        content_type="html",
    )


def parse_docx(content: bytes, source_path: str) -> ParsedDocument:
    from docx import Document

    document = Document(io.BytesIO(content))
    extracted_text = "\n\n".join(paragraph.text for paragraph in document.paragraphs)
    normalized_content = normalize(extracted_text)
    path = Path(source_path)
    title = _first_non_empty_line(extracted_text) or path.name
    return _build_parsed_document(
        filename=path.name,
        source_path=source_path,
        title=title,
        content=normalized_content,
        content_type="docx",
    )


def parse_pptx(content: bytes, source_path: str) -> ParsedDocument:
    from pptx import Presentation

    presentation = Presentation(io.BytesIO(content))
    slide_texts = [_extract_slide_text(slide) for slide in presentation.slides]
    extracted_text = "\n\n---\n\n".join(slide_texts)
    normalized_content = normalize(extracted_text)
    path = Path(source_path)
    title = _first_non_empty_line(slide_texts[0]) if slide_texts else None
    return _build_parsed_document(
        filename=path.name,
        source_path=source_path,
        title=title or path.name,
        content=normalized_content,
        content_type="pptx",
    )


def parse_file(file_path: str) -> ParsedDocument:
    path = Path(file_path)
    suffix = path.suffix.lower()

    if suffix == ".md":
        return parse_markdown(path.read_text(encoding="utf-8"), file_path)
    if suffix == ".txt":
        return parse_txt(path.read_text(encoding="utf-8"), file_path)
    if suffix == ".pdf":
        return parse_pdf(path.read_bytes(), file_path)
    if suffix in {".html", ".htm"}:
        return parse_html(path.read_bytes(), file_path)
    if suffix == ".docx":
        return parse_docx(path.read_bytes(), file_path)
    if suffix == ".pptx":
        return parse_pptx(path.read_bytes(), file_path)

    raise ValueError(f"Unsupported file type: {suffix}")


def _build_parsed_document(
    filename: str,
    source_path: str,
    title: str,
    content: str,
    content_type: str,
) -> ParsedDocument:
    return ParsedDocument(
        filename=filename,
        source_path=source_path,
        content_hash=hashlib.sha256(content.encode("utf-8")).hexdigest(),
        title=title,
        content=content,
        metadata={"content_type": content_type},
    )


def _extract_markdown_title(content: str) -> str | None:
    for line in content.split("\n"):
        if line.startswith("# "):
            title = line[2:].strip()
            if title:
                return title
    return None


def _first_non_empty_line(content: str) -> str | None:
    for line in content.split("\n"):
        title = line.strip()
        if title:
            return title
    return None


def _extract_slide_text(slide: object) -> str:
    text_fragments: list[str] = []
    for shape in slide.shapes:
        if hasattr(shape, "text") and shape.text.strip():
            text_fragments.append(shape.text.strip())
    return "\n".join(text_fragments)
