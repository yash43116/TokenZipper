import pymupdf
import pytesseract

from pathlib import Path
from PIL import Image
from io import BytesIO


# Tesseract installation path
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


def extract_pdf(file_path):

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if file_path.suffix.lower() != ".pdf":
        raise ValueError("Only PDF files are supported.")

    pages = []

    with pymupdf.open(file_path) as pdf:

        for page_number, page in enumerate(pdf, start=1):

            # 1. Extract normal PDF text
            text = page.get_text("text")

            # 2. Apply OCR if no extractable text exists
            if not text.strip():

                pixmap = page.get_pixmap(dpi=300)

                image = Image.open(
                    BytesIO(pixmap.tobytes("png"))
                )

                text = pytesseract.image_to_string(
                    image,
                    lang="eng"
                )

            # 3. Store page content
            pages.append({
                "page": page_number,
                "text": text
            })

    return pages