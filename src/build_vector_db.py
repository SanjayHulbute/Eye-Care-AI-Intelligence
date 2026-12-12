
from pathlib import Path
import shutil

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

from load_documents import load_all_documents, split_documents

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VECTOR_DB_PATH = PROJECT_ROOT / "vector_db"

# Step 1: Load documents and split into chunks
print("Loading documents...")

documents = load_all_documents()
chunks = split_documents(documents)

print("Total chunks:", len(chunks))

# Step 2: Load the HuggingFace embedding model
print("\nLoading embedding model...")

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={
        "normalize_embeddings": True,
        "batch_size": 8
    }
)

print("Embedding model loaded successfully!")

# Step 3: Remove old database when rebuilding
if VECTOR_DB_PATH.exists():
    shutil.rmtree(VECTOR_DB_PATH)

VECTOR_DB_PATH.mkdir(parents=True, exist_ok=True)

# Step 4: Create and save the ChromaDB vector database
print("\nCreating ChromaDB...")

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embedding_model,
    collection_name="eye_care_knowledge",
    persist_directory=str(VECTOR_DB_PATH)
)

print("ChromaDB created successfully!")
print("Vectors stored:", vector_store._collection.count())

# Step 5: Test a similarity search
print("\nTesting similarity search...")

results = vector_store.similarity_search(
    "What is Optical Coherence Tomography?",
    k=2
)

for index, result in enumerate(results, start=1):
    print(f"\nResult {index}")
    print("Source:", result.metadata.get("source"))
    print("Content:", result.page_content[:300])

print("\nRAG vector database setup completed!")
