"""Export a question, AI answer, and numbered citations to a clean PDF."""

from io import BytesIO
import re
from fpdf import FPDF


def _latin1_safe(text: str) -> str:
    """Replace unsupported Unicode characters so built-in FPDF fonts never fail."""
    replacements = {
        "\u2014": "-",
        "\u2013": "-",
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2022": "*",
        "\u00a0": " ",
    }
    for k, v in replacements.items():
        text = text.replace(k, v)
    return text.encode("latin-1", "replace").decode("latin-1")


def _strip_markdown(md_text: str) -> str:
    cleaned = re.sub(r"^#{1,6}\s*", "", md_text, flags=re.MULTILINE)
    cleaned = re.sub(r"\*\*(.*?)\*\*", r"\1", cleaned)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    return cleaned


def build_answer_pdf(question: str, answer: str, sources: list[dict]) -> bytes:
    """Generate a formatted PDF brief and return raw bytes."""
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)
    pdf.add_page()

    # Header
    pdf.set_font("Helvetica", "B", 16)
    pdf.multi_cell(0, 8, _latin1_safe(question))
    pdf.ln(3)

    # Answer Body
    pdf.set_font("Helvetica", "", 11)
    clean_answer = _strip_markdown(answer)
    pdf.multi_cell(0, 6, _latin1_safe(clean_answer))
    pdf.ln(6)

    # References Section
    if sources:
        pdf.set_font("Helvetica", "B", 13)
        pdf.cell(0, 8, "References", new_x="LMARGIN", new_y="NEXT")
        pdf.set_font("Helvetica", "", 10)
        for src in sources:
            idx = src.get("citation_index", "")
            title = src.get("title", "Source")
            url = src.get("url", "")
            line = f"[{idx}] {title} - {url}"
            pdf.multi_cell(0, 5.5, _latin1_safe(line))
            pdf.ln(1)

    buf = BytesIO()
    pdf.output(buf)
    return buf.getvalue()
