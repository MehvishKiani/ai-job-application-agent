
import fitz


def extract_cv_text(pdf_file):

    pdf_file.seek(0)

    document = fitz.open(
        stream=pdf_file.read(),
        filetype="pdf"
    )

    pages = []

    try:
        for page in document:
            pages.append(page.get_text("text"))
    finally:
        document.close()

    extracted_text = "\n".join(pages).strip()

    if not extracted_text:
        raise ValueError(
            "No readable text found. "
            "Your PDF may be scanned."
        )

    return extracted_text
