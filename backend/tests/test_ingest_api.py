import asyncio
import importlib.util
import io
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient

from app.api import ingest
from app.main import app


client = TestClient(app)


class _ScalarResult:
    def __init__(self, value):
        self.value = value

    def scalar_one(self):
        return self.value


class _MappingResult:
    def __init__(self, value):
        self.value = value

    def mappings(self):
        return self

    def one_or_none(self):
        return self.value


class _FakeStore:
    def __init__(self):
        self.jobs = {}
        self.documents = {}
        self.next_document_id = 1


class _FakeSession:
    def __init__(self, store):
        self.store = store

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        return None

    async def execute(self, statement, params=None):
        sql = str(statement).lower()
        params = params or {}
        if "insert into ingestion_jobs" in sql:
            job_id = uuid4()
            now = datetime.now(timezone.utc)
            self.store.jobs[job_id] = {
                "id": job_id,
                "source_path": params["source_path"],
                "status": "pending",
                "documents_total": 0,
                "documents_imported": 0,
                "chunks_created": 0,
                "errors": [],
                "created_at": now,
                "updated_at": now,
            }
            return _ScalarResult(job_id)
        if "from ingestion_jobs" in sql:
            return _MappingResult(self.store.jobs.get(params["job_id"]))
        if "update ingestion_jobs" in sql:
            job = self.store.jobs[params["job_id"]]
            for key in ("status", "documents_total", "documents_imported", "chunks_created", "errors"):
                if params.get(key) is not None:
                    job[key] = params[key]
            job["updated_at"] = datetime.now(timezone.utc)
            return _ScalarResult(None)
        if "insert into documents" in sql:
            source_path = params["source_path"]
            document = self.store.documents.get(source_path)
            if document is None:
                document = {"id": self.store.next_document_id, "version": 1}
                self.store.next_document_id += 1
            else:
                document["version"] += 1
            document.update(params)
            self.store.documents[source_path] = document
            return _ScalarResult(document["id"])
        return _ScalarResult(None)

    async def commit(self):
        return None

    async def rollback(self):
        return None


class _FakeSessionFactory:
    def __init__(self, store):
        self.store = store

    def __call__(self):
        return _FakeSession(self.store)


def _install_fake_db(monkeypatch):
    store = _FakeStore()

    async def override_get_session():
        yield _FakeSession(store)

    app.dependency_overrides[ingest.get_session] = override_get_session
    monkeypatch.setattr(ingest, "get_session_factory", lambda: _FakeSessionFactory(store))
    return store


def _capture_background_tasks(monkeypatch):
    tasks = []

    def fake_create_task(coroutine):
        tasks.append(coroutine)
        return SimpleNamespace(done=lambda: False)

    monkeypatch.setattr(ingest.asyncio, "create_task", fake_create_task)
    return tasks


def teardown_function():
    app.dependency_overrides.clear()


def test_post_ingestion_returns_job_id(monkeypatch):
    _install_fake_db(monkeypatch)
    tasks = _capture_background_tasks(monkeypatch)

    response = client.post(
        "/ingestion",
        files={"file": ("sample.md", b"# Sample\n\nInterface status is up.", "text/markdown")},
    )

    assert response.status_code == 202
    body = response.json()
    assert UUID(body["job_id"])
    assert body["status"] == "pending"
    assert len(tasks) == 1
    tasks.pop().close()


def test_get_job_status(monkeypatch):
    _install_fake_db(monkeypatch)
    tasks = _capture_background_tasks(monkeypatch)
    create_response = client.post(
        "/ingestion",
        files={"file": ("status.md", b"# Status\n\nOSPF neighbor is full.", "text/markdown")},
    )

    response = client.get(f"/ingestion/jobs/{create_response.json()['job_id']}")

    assert response.status_code == 200
    body = response.json()
    assert body["job_id"] == create_response.json()["job_id"]
    assert body["source_path"] == "status.md"
    assert body["status"] == "pending"
    assert body["documents_total"] == 0
    tasks.pop().close()


def test_get_job_not_found(monkeypatch):
    _install_fake_db(monkeypatch)
    _capture_background_tasks(monkeypatch)

    response = client.get(f"/ingestion/jobs/{uuid4()}")

    assert response.status_code == 404


def test_re_ingest_updates_version(monkeypatch):
    store = _install_fake_db(monkeypatch)
    tasks = _capture_background_tasks(monkeypatch)

    first_response = client.post(
        "/ingestion",
        files={"file": ("version.md", b"# Version\n\nFirst import.", "text/markdown")},
    )
    asyncio.run(tasks.pop())
    second_response = client.post(
        "/ingestion",
        files={"file": ("version.md", b"# Version\n\nSecond import.", "text/markdown")},
    )
    asyncio.run(tasks.pop())

    assert first_response.status_code == 202
    assert second_response.status_code == 202
    assert store.documents["version.md"]["version"] == 2


@pytest.mark.skipif(
    importlib.util.find_spec("bs4") is None,
    reason="beautifulsoup4 is not installed",
)
def test_parse_uploaded_html(monkeypatch):
    _install_fake_db(monkeypatch)

    document = ingest._parse_uploaded_file(
        ingest._IngestionInput(
            source_path="uploaded.html",
            uploaded_filename="uploaded.html",
            uploaded_content=b"<html><head><title>Uploaded Title</title></head><body><p>Uploaded body</p></body></html>",
        )
    )

    assert document.title == "Uploaded Title"
    assert document.metadata == {"content_type": "html"}


@pytest.mark.skipif(
    importlib.util.find_spec("docx") is None,
    reason="python-docx is not installed",
)
def test_parse_uploaded_docx(monkeypatch):
    from docx import Document

    _install_fake_db(monkeypatch)
    docx_document = Document()
    docx_document.add_paragraph("Uploaded DOCX Title")
    docx_document.add_paragraph("Uploaded DOCX body")
    output = io.BytesIO()
    docx_document.save(output)

    document = ingest._parse_uploaded_file(
        ingest._IngestionInput(
            source_path="uploaded.docx",
            uploaded_filename="uploaded.docx",
            uploaded_content=output.getvalue(),
        )
    )

    assert document.title == "Uploaded DOCX Title"
    assert document.metadata == {"content_type": "docx"}


@pytest.mark.skipif(
    importlib.util.find_spec("pptx") is None,
    reason="python-pptx is not installed",
)
def test_parse_uploaded_pptx(monkeypatch):
    from pptx import Presentation

    _install_fake_db(monkeypatch)
    presentation = Presentation()
    slide = presentation.slides.add_slide(presentation.slide_layouts[0])
    slide.shapes.title.text = "Uploaded PPTX Title"
    slide.placeholders[1].text = "Uploaded PPTX body"
    output = io.BytesIO()
    presentation.save(output)

    document = ingest._parse_uploaded_file(
        ingest._IngestionInput(
            source_path="uploaded.pptx",
            uploaded_filename="uploaded.pptx",
            uploaded_content=output.getvalue(),
        )
    )

    assert document.title == "Uploaded PPTX Title"
    assert document.metadata == {"content_type": "pptx"}


def test_parse_input_directory_includes_new_extensions(tmp_path):
    captured_paths = []

    def fake_parse_file(file_path):
        captured_paths.append(Path(file_path).name)
        return SimpleNamespace(filename=Path(file_path).name)

    original_parse_file = ingest.parse_file
    ingest.parse_file = fake_parse_file

    (tmp_path / "a.md").write_text("# A", encoding="utf-8")
    (tmp_path / "b.html").write_text("<html><head><title>B</title></head><body><p>body</p></body></html>", encoding="utf-8")
    (tmp_path / "c.htm").write_text("<html><head><title>C</title></head><body><p>body</p></body></html>", encoding="utf-8")
    (tmp_path / "d.docx").write_bytes(b"docx")
    (tmp_path / "e.pptx").write_bytes(b"pptx")
    (tmp_path / "ignored.bin").write_bytes(b"ignored")

    try:
        documents = ingest._parse_input(ingest._IngestionInput(source_path=str(tmp_path)))
    finally:
        ingest.parse_file = original_parse_file

    assert [document.filename for document in documents] == ["a.md", "b.html", "c.htm", "d.docx", "e.pptx"]
    assert captured_paths == ["a.md", "b.html", "c.htm", "d.docx", "e.pptx"]
