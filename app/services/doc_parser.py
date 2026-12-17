"""Extract text and page/section metadata from uploaded PDF and DOCX files."""

from pathlib import Path
import re
from docx import Document as DocxDocument
import pymupdf
from langchain_core.documents import Document as LCDocument
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.config import settings

ALLOWED_EXTENSIONS = {".pdf", ".docx"}


def sanitize_filename(filename: str) -> str:
    """Strip directory paths and unsafe characters from uploaded filenames."""
    base = Path(filename).name
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return cleaned or "document"


def parse_and_chunk_file(
    file_path: Path, doc_id: str, original_filename: str
) -> tuple[list[LCDocument], int]:
    """Parse a PDF or DOCX into overlapping LangChain chunks with page metadata."""
    ext = file_path.suffix.lower()
    raw_docs: list[LCDocument] = []
    page_count = 0

    if ext == ".pdf":
        with pymupdf.open(file_path) as pdf:
            page_count = len(pdf)
            for idx, page in enumerate(pdf, start=1):
                text = page.get_text("text").strip()
                if text:
                    raw_docs.append(
                        LCDocument(
                            page_content=text,
                            metadata={
                                "doc_id": doc_id,
                                "filename": original_filename,
                                "page": idx,
                                "source_type": "document",
                            },
                        )
                    )
    elif ext == ".docx":
        docx_file = DocxDocument(str(file_path))
        paragraphs = [p.text.strip() for p in docx_file.paragraphs if p.text.strip()]
        # Also collect table text so structured DOCX reports are searchable
        for table in docx_file.tables:
            for row in table.rows:
                row_text = " | ".join(c.text.strip() for c in row.cells if c.text.strip())
                if row_text:
                    paragraphs.append(row_text)

        page_count = max(1, (len(paragraphs) + 14) // 15)
        for idx in range(0, len(paragraphs), 15):
            section_num = (idx // 15) + 1
            block = "\n".join(paragraphs[idx : idx + 15])
            if block.strip():
                raw_docs.append(
                    LCDocument(
                        page_content=block,
                        metadata={
                            "doc_id": doc_id,
                            "filename": original_filename,
                            "page": section_num,
                            "source_type": "document",
                        },
                    )
                )
    else:
        raise ValueError(f"Unsupported file type: {ext}")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = splitter.split_documents(raw_docs)
    return chunks, page_count
