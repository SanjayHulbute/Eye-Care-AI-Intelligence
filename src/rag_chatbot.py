
from pathlib import Path
import requests

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

# Project configuration
PROJECT_ROOT = Path(__file__).resolve().parent.parent
VECTOR_DB_PATH = PROJECT_ROOT / "vector_db"

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:3b"

# Load the same embedding model used to build ChromaDB
print("Loading embedding model...")

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2",
    model_kwargs={"device": "cpu"},
    encode_kwargs={"normalize_embeddings": True}
)

# Connect to the existing local ChromaDB
print("Connecting to ChromaDB...")

vector_store = Chroma(
    collection_name="eye_care_knowledge",
    persist_directory=str(VECTOR_DB_PATH),
    embedding_function=embedding_model
)

print("RAG chatbot is ready!")


def ask_question(question):

    # Retrieve relevant document chunks
    results = vector_store.similarity_search(
        question,
        k=3
    )

    if not results:
        return "I could not find relevant information in the knowledge base."

    # Build context and collect source filenames
    context = "\n\n".join(
        document.page_content for document in results
    )

    sources = sorted({
        Path(document.metadata.get("source", "Unknown")).name
        for document in results
    })

    # Create a grounded prompt
    prompt = f"""
You are an educational eye-care knowledge assistant.

Answer the user's question using ONLY the context below.

If the answer is not available in the context, clearly say:
"I could not find this information in the available documents."

Do not invent medical facts.
Do not provide a medical diagnosis or treatment recommendation.
Use simple language.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

    # Send prompt to local Ollama model
    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL_NAME,
            "prompt": prompt,
            "stream": False
        },
        timeout=180
    )

    response.raise_for_status()

    answer = response.json()["response"]

    return answer, sources


if __name__ == "__main__":

    print("\n===== LOCAL EYE CARE RAG CHATBOT =====")
    print("Type 'exit' to stop.\n")

    while True:

        question = input("You: ").strip()

        if question.lower() == "exit":
            print("Chatbot closed.")
            break

        if not question:
            continue

        try:
            answer, sources = ask_question(question)

            print("\nAssistant:")
            print(answer)

            print("\nSources:")
            for source in sources:
                print("-", source)

        except requests.exceptions.ConnectionError:
            print("\nCannot connect to Ollama.")
            print("Please make sure the Ollama application is running.")

        except requests.exceptions.RequestException as error:
            print("\nOllama request failed:", error)

        except Exception as error:
            print("\nAn error occurred:", error)
