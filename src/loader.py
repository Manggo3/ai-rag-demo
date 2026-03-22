from pypdf import PdfReader


def load_text_from_file(uploaded_file) -> str:
    file_name = uploaded_file.name.lower()

    if file_name.endswith(".txt") or file_name.endswith(".md"):
        return uploaded_file.read().decode("utf-8", errors="ignore")

    if file_name.endswith(".pdf"):
        pdf = PdfReader(uploaded_file)
        texts = []
        for page in pdf.pages:
            text = page.extract_text()
            if text:
                texts.append(text)
        return "\n".join(texts)

    raise ValueError("Unsupported file type. Please upload pdf, txt, or md.")
