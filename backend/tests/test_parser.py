import hashlib
import importlib.util
import io
from pathlib import Path

import pytest

from app.ingestion.parser import normalize, parse_docx, parse_file, parse_html, parse_pdf, parse_pptx


FIXTURES_DIR = Path(__file__).parent / "fixtures"


def test_parse_markdown():
    file_path = FIXTURES_DIR / "sample.md"

    document = parse_file(str(file_path))

    assert document.filename == "sample.md"
    assert document.title == "OSPF Neighbor Troubleshooting"
    assert document.content
    assert document.metadata == {"content_type": "markdown"}
    assert document.content_hash == hashlib.sha256(
        document.content.encode("utf-8")
    ).hexdigest()


def test_parse_txt():
    file_path = FIXTURES_DIR / "sample.txt"

    document = parse_file(str(file_path))

    assert document.filename == "sample.txt"
    assert document.title == "sample.txt"
    assert "GigabitEthernet0/0" in document.content
    assert document.metadata == {"content_type": "txt"}
    assert document.content_hash == hashlib.sha256(
        document.content.encode("utf-8")
    ).hexdigest()


@pytest.mark.skipif(
    importlib.util.find_spec("fitz") is None
    or (FIXTURES_DIR / "sample.pdf").stat().st_size == 0,
    reason="sample PDF fixture is not available",
)
def test_parse_pdf():
    file_path = FIXTURES_DIR / "sample.pdf"

    document = parse_pdf(file_path.read_bytes(), str(file_path))

    assert document.filename == "sample.pdf"
    assert document.content
    assert document.metadata == {"content_type": "pdf"}
    assert document.content_hash == hashlib.sha256(
        document.content.encode("utf-8")
    ).hexdigest()


@pytest.mark.skipif(
    importlib.util.find_spec("bs4") is None,
    reason="beautifulsoup4 is not installed",
)
def test_parse_html():
    content = b"<html><head><title>HTML Title</title></head><body><h1>Heading</h1><p>Line 1</p><p>Line 2</p></body></html>"

    document = parse_html(content, "sample.html")

    assert document.filename == "sample.html"
    assert document.title == "HTML Title"
    assert "Heading" in document.content
    assert "Line 1" in document.content
    assert document.metadata == {"content_type": "html"}
    assert document.content_hash == hashlib.sha256(
        document.content.encode("utf-8")
    ).hexdigest()


@pytest.mark.skipif(
    importlib.util.find_spec("docx") is None,
    reason="python-docx is not installed",
)
def test_parse_docx():
    from docx import Document

    output = io.BytesIO()
    document = Document()
    document.add_paragraph("DOCX Title")
    document.add_paragraph("Paragraph 1")
    document.add_paragraph("Paragraph 2")
    document.save(output)

    parsed_document = parse_docx(output.getvalue(), "sample.docx")

    assert parsed_document.filename == "sample.docx"
    assert parsed_document.title == "DOCX Title"
    assert "Paragraph 1" in parsed_document.content
    assert "Paragraph 2" in parsed_document.content
    assert parsed_document.metadata == {"content_type": "docx"}
    assert parsed_document.content_hash == hashlib.sha256(
        parsed_document.content.encode("utf-8")
    ).hexdigest()


@pytest.mark.skipif(
    importlib.util.find_spec("pptx") is None,
    reason="python-pptx is not installed",
)
def test_parse_pptx():
    from pptx import Presentation

    presentation = Presentation()
    first_slide = presentation.slides.add_slide(presentation.slide_layouts[0])
    first_slide.shapes.title.text = "PPTX Title"
    first_slide.placeholders[1].text = "Slide one body"
    second_slide = presentation.slides.add_slide(presentation.slide_layouts[1])
    second_slide.shapes.title.text = "Second Slide"
    second_slide.placeholders[1].text = "Slide two body"

    output = io.BytesIO()
    presentation.save(output)

    document = parse_pptx(output.getvalue(), "sample.pptx")

    assert document.filename == "sample.pptx"
    assert document.title == "PPTX Title"
    assert "Slide one body" in document.content
    assert "---" in document.content
    assert "Slide two body" in document.content
    assert document.metadata == {"content_type": "pptx"}
    assert document.content_hash == hashlib.sha256(
        document.content.encode("utf-8")
    ).hexdigest()


@pytest.mark.skipif(
    importlib.util.find_spec("bs4") is None,
    reason="beautifulsoup4 is not installed",
)
def test_parse_file_html(tmp_path):
    file_path = tmp_path / "sample.htm"
    file_path.write_text("<html><head><title>Page Title</title></head><body><p>Body text</p></body></html>", encoding="utf-8")

    document = parse_file(str(file_path))

    assert document.title == "Page Title"
    assert document.metadata == {"content_type": "html"}


def test_source_path_preserved():
    file_path = FIXTURES_DIR / "sample.md"

    document = parse_file(str(file_path))

    assert document.source_path == str(file_path)


def test_normalize_blanklines():
    assert normalize("line1\n\n\n\nline2") == "line1\n\nline2"


def test_normalize_zerowidth():
    assert normalize("Hello\u200b\ufeff\u2028\u2029World") == "HelloWorld"


def test_normalize_trailing_ws():
    assert normalize("interface Gi0/0   \n ip address 10.0.0.1\t\n") == (
        "interface Gi0/0\n ip address 10.0.0.1\n"
    )


def test_normalize_crlf():
    assert normalize("line1\r\nline2\r\n") == "line1\nline2\n"
