"""Read resumes and job descriptions from PDF or text files."""
from pathlib import Path

MAX_BYTES = 10 * 1024 * 1024
MIN_WORDS = 20


class InputError(ValueError):
    """The input cannot be used. The message is safe to show to an end user."""


def read_pdf(source) -> str:
    """`source` is a path or a binary file object (for example a Streamlit upload)."""
    import pdfplumber
    try:
        with pdfplumber.open(source) as pdf:
            text = "\n".join(page.extract_text() or "" for page in pdf.pages)
    except Exception as exc:  # pdfplumber raises many different types for broken files
        raise InputError("Could not read this PDF. It may be corrupt or password protected.") from exc
    if len(text.split()) < MIN_WORDS:
        raise InputError("Almost no text found in this PDF. It is probably a scanned image; "
                         "this system does not do OCR. Please paste the text instead.")
    return text


def read_document(path) -> str:
    path = Path(path)
    if not path.is_file():
        raise InputError(f"File not found: {path}")
    if path.stat().st_size > MAX_BYTES:
        raise InputError("File is larger than 10 MB.")
    if path.suffix.lower() == ".pdf":
        return read_pdf(path)
    if path.suffix.lower() in (".txt", ".md", ""):
        return path.read_text(encoding="utf-8", errors="replace")
    raise InputError(f"Unsupported file type '{path.suffix}'. Use PDF or TXT.")
