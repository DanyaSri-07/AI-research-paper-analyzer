
from pypdf import PdfReader


def extract_pages(uploaded_file):
    """
    Extract text from every readable PDF page.
    Preserve page numbers for source references.
    """

    try:
        reader = PdfReader(uploaded_file)

        if reader.is_encrypted:
            raise ValueError("The PDF is password protected.")

        pages = []

        for page_number, page in enumerate(reader.pages, start=1):

            text = page.extract_text() or ""

            if text.strip():
                pages.append({
                    "page": page_number,
                    "text": text
                })

        if not pages:
            raise ValueError(
                "No readable text found. "
                "The PDF may be scanned or image-based."
            )

        return pages

    except Exception as error:
        raise ValueError(f"PDF extraction failed: {error}")


def extract_text(uploaded_file):
    """
    Return complete extracted text.
    """

    pages = extract_pages(uploaded_file)

    return "\n\n".join(
        f"[PAGE {page['page']}]\n{page['text']}"
        for page in pages
    )


def create_chunks(pages, chunk_size=14000):
    """
    Group pages into manageable sections.
    Page numbers are retained.
    """

    chunks = []
    current_pages = []
    current_length = 0

    for page in pages:

        page_content = (
            f"\n[PAGE {page['page']}]\n{page['text']}"
        )

        if current_pages and current_length + len(page_content) > chunk_size:

            chunks.append("\n".join(current_pages))

            current_pages = []
            current_length = 0

        current_pages.append(page_content)
        current_length += len(page_content)

    if current_pages:
        chunks.append("\n".join(current_pages))

    return chunks
