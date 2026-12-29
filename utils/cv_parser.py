
import fitz


def extract_cv_text(pdf_file):

    """
    Extract text from an uploaded PDF CV.
    """

    document = fitz.open(stream=pdf_file.read(), filetype="pdf")

    extracted_text = ""

    for page in document:
        extracted_text += page.get_text() + "\n"

    document.close()

    if not extracted_text.strip():
        raise ValueError(
            "No readable text found. The PDF may be scanned."
        )

    return extracted_text
