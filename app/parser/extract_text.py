import re
import fitz

from typing import IO


def extract_text(pdf_file: IO) -> str:
    try:
        with fitz.open(stream=pdf_file.read(), filetype="pdf") as doc:
            pages = [page.get_text("text") for page in doc]
        texts = "\n\n".join(pages)
    except Exception as e:
        raise ValueError("Invalid file format: Expected PDF, got different format.") from e

    # Connect sentences broken by hyphens
    texts = re.sub(r"-\n", "", texts)
    # Connect sentences with unintentional line breaks
    texts = re.sub(r"(?<![.!?:;])\n(?!\n)", " ", texts)
    # Consecutive line breaks into two line breaks
    texts = re.sub(r"\n{2,}", "\n\n", texts)

    return texts.strip()
