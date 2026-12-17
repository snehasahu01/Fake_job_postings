"""Automated unit and API tests for the Perplexity-inspired backend."""

from pathlib import Path
from docx import Document as DocxDocument
from fastapi.testclient import TestClient
import pymupdf

from app.main import app
from app.services.doc_parser import parse_and_chunk_file, sanitize_filename
from app.services.pdf_exporter import build_answer_pdf
from app.services.scraper import is_safe_public_url


def test_ssrf_url_guard():
    assert is_safe_public_url("http://127.0.0.1:8000/secret") is False
    assert is_safe_public_url("http://localhost:5173") is False
    assert is_safe_public_url("http://192.168.1.10/admin") is False
    assert is_safe_public_url("file:///etc/passwd") is False
    assert is_safe_public_url("https://en.wikipedia.org/wiki/Vilnius") is True


def test_sanitize_filename():
    assert sanitize_filename("../../evil/my report (1).pdf") == "my_report_1_.pdf"


def test_parse_pdf_and_docx(tmp_path: Path):
    # Create a tiny PDF
    pdf_path = tmp_path / "sample.pdf"
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "Retrieval-Augmented Generation uses ChromaDB and FAISS.")
    doc.save(pdf_path)
    doc.close()

    pdf_chunks, pdf_pages = parse_and_chunk_file(pdf_path, "doc_pdf", "sample.pdf")
    assert pdf_pages == 1
    assert len(pdf_chunks) >= 1
    assert "ChromaDB" in pdf_chunks[0].page_content

    # Create a tiny DOCX
    docx_path = tmp_path / "notes.docx"
    docx_obj = DocxDocument()
    docx_obj.add_paragraph("FastAPI streams Server-Sent Events to React.")
    docx_obj.save(docx_path)

    docx_chunks, docx_pages = parse_and_chunk_file(docx_path, "doc_docx", "notes.docx")
    assert docx_pages == 1
    assert len(docx_chunks) >= 1
    assert "FastAPI" in docx_chunks[0].page_content


def test_pdf_exporter():
    pdf_bytes = build_answer_pdf(
        question="What is Vilnius?",
        answer="Vilnius is the capital of Lithuania [1].",
        sources=[{"citation_index": 1, "title": "Wikipedia", "url": "https://en.wikipedia.org/wiki/Vilnius"}],
    )
    assert pdf_bytes.startswith(b"%PDF")
    assert len(pdf_bytes) > 400


def test_api_health_and_threads_and_export():
    with TestClient(app) as client:
        health = client.get("/api/health")
        assert health.status_code == 200
        body = health.json()
        assert body["status"] == "ok"
        assert "providers" in body

        threads = client.get("/api/threads")
        assert threads.status_code == 200
        assert isinstance(threads.json(), list)

        docs = client.get("/api/documents")
        assert docs.status_code == 200
        assert isinstance(docs.json(), list)

        pdf_resp = client.post(
            "/api/export/pdf",
            json={
                "question": "Test Question",
                "answer": "Test Answer [1].",
                "sources": [{"citation_index": 1, "title": "Example", "url": "https://example.com"}],
            },
        )
        assert pdf_resp.status_code == 200
        assert pdf_resp.headers["content-type"] == "application/pdf"
        assert pdf_resp.content.startswith(b"%PDF")


def test_document_upload_list_delete():
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), "LangGraph orchestrates multi-step Deep Research workflows.")
    pdf_bytes = doc.tobytes()
    doc.close()

    with TestClient(app) as client:
        upload = client.post(
            "/api/documents/upload",
            files={"file": ("test_guide.pdf", pdf_bytes, "application/pdf")},
        )
        assert upload.status_code == 200
        doc_id = upload.json()["document"]["id"]
        assert upload.json()["document"]["chunk_count"] >= 1

        listed = client.get("/api/documents")
        assert any(d["id"] == doc_id for d in listed.json())

        deleted = client.delete(f"/api/documents/{doc_id}")
        assert deleted.status_code == 200
        assert deleted.json()["deleted"] is True
