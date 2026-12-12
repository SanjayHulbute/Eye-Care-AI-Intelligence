
from pathlib import Path

from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader
)
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Project folders
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DOCUMENTS_FOLDER = PROJECT_ROOT / "documents"

def load_all_documents():
    documents = []

    # Load text and PDF files
    for file_path in DOCUMENTS_FOLDER.iterdir():

        if file_path.suffix.lower() == ".txt":
            loader = TextLoader(
                str(file_path),
                encoding="utf-8"
            )
            documents.extend(loader.load())

        elif file_path.suffix.lower() == ".pdf":
            loader = PyPDFLoader(str(file_path))
            documents.extend(loader.load())

    return documents


def split_documents(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)
    return chunks


if __name__ == "__main__":

    print("Loading eye-care documents...")

    documents = load_all_documents()

    print("Documents loaded:", len(documents))

    chunks = split_documents(documents)

    print("Total text chunks:", len(chunks))

    for index, chunk in enumerate(chunks[:5]):
        print(f"\nChunk {index + 1}")
        print("Source:", chunk.metadata.get("source"))
        print("Content:", chunk.page_content[:200])
