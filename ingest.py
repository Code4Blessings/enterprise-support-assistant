import os
from pypdf import PdfReader
from docx import Document


def load_documents(folder="data/docs"):

    docs = []

    for file in os.listdir(folder):

        path = os.path.join(folder, file)

        if file.endswith(".pdf"):
            reader = PdfReader(path)
            for page in reader.pages:
                docs.append(page.extract_text())

        elif file.endswith(".docx"):
            doc = Document(path)
            for para in doc.paragraphs:
                docs.append(para.text)

        elif file.endswith(".txt"):
            with open(path) as f:
                docs.append(f.read())

    return docs


def chunk_text(texts, chunk_size=500):

    chunks = []

    for text in texts:

        for i in range(0, len(text), chunk_size):

            chunks.append(text[i:i+chunk_size])

    return chunks