from typing import IO
import pdfplumber


def extract_text_from_pdf(file_obj: IO[bytes]) -> str:
    """Extract text from a PDF file-like object.

    Args:
        file_obj: A file-like object opened in binary mode.

    Returns:
        The concatenated text of all pages.
    """
    pages_text: list[str] = []
    with pdfplumber.open(file_obj) as pdf:
        for page in pdf.pages:
            text = page.extract_text(x_tolerance=1, y_tolerance=1) or ""
            pages_text.append(text)
    return "\n\n".join(pages_text)
