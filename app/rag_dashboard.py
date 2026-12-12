
import sys
from pathlib import Path

import streamlit as st
import requests

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# --------------------------------------------------
# PROJECT CONFIGURATION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
VECTOR_DB_PATH = PROJECT_ROOT / "vector_db"

OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL_NAME = "qwen2.5:3b"


# --------------------------------------------------
# STREAMLIT PAGE SETTINGS
# --------------------------------------------------

st.set_page_config(
    page_title="Eye Care AI Assistant",
    page_icon="👁️",
    layout="wide"
)

st.title("👁️ Eye Care AI Assistant")
st.caption(
    "Local RAG chatbot powered by LangChain, "
    "HuggingFace, ChromaDB and Ollama"
)

st.info(
    "Educational information only. "
    "This application is not a medical diagnostic tool."
)


# --------------------------------------------------
# LOAD EMBEDDINGS AND VECTOR DATABASE
# --------------------------------------------------

@st.cache_resource
def load_vector_database():

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    vector_store = Chroma(
        collection_name="eye_care_knowledge",
        persist_directory=str(VECTOR_DB_PATH),
        embedding_function=embedding_model
    )

    return vector_store


try:
    vector_store = load_vector_database()

except Exception as error:
    st.error(f"Could not load ChromaDB: {error}")
    st.stop()


# --------------------------------------------------
# CHAT FUNCTION
# --------------------------------------------------

def generate_answer(question):

    documents = vector_store.similarity_search(
        question,
        k=3
    )

    if not documents:
        return (
            "I could not find relevant information "
            "in the available documents."
        ), []

    context = "\n\n".join(
        doc.page_content for doc in documents
    )

    sources = sorted({
        Path(doc.metadata.get("source", "Unknown")).name
        for doc in documents
    })

    prompt = f"""
You are an educational eye-care knowledge assistant.

Answer the question using ONLY the context provided.

If the answer is unavailable, say:
"I could not find this information in the available documents."

Do not invent medical facts.
Do not diagnose diseases or recommend treatment.
Use simple, clear language.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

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


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

with st.sidebar:

    st.header("About the Project")

    st.write("**Project:** Eye Care AI Intelligence")

    st.write("**LLM:** Qwen2.5:3b")

    st.write("**Embeddings:** all-MiniLM-L6-v2")

    st.write("**Vector Database:** ChromaDB")

    st.write("**Framework:** LangChain")

    if st.button("Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()

    st.caption("All document retrieval and LLM inference are designed to run locally.")


# --------------------------------------------------
# CHAT HISTORY
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# Display previous messages
for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(message["content"])

        if message.get("sources"):
            with st.expander("View source documents"):
                for source in message["sources"]:
                    st.write(f"📄 {source}")


# --------------------------------------------------
# USER INPUT
# --------------------------------------------------

question = st.chat_input(
    "Ask a question about OCT, eye-care concepts or device maintenance..."
)

if question:

    st.session_state.messages.append({
        "role": "user",
        "content": question
    })

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Searching documents and generating answer..."):

            try:

                answer, sources = generate_answer(question)

                st.markdown(answer)

                if sources:
                    with st.expander("View source documents"):
                        for source in sources:
                            st.write(f"📄 {source}")

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": answer,
                    "sources": sources
                })

            except requests.exceptions.ConnectionError:

                error_message = (
                    "Cannot connect to Ollama. "
                    "Please make sure Ollama is running."
                )

                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": []
                })

            except requests.exceptions.RequestException as error:

                error_message = f"Ollama request failed: {error}"

                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": []
                })

            except Exception as error:

                error_message = f"Unexpected error: {error}"

                st.error(error_message)

                st.session_state.messages.append({
                    "role": "assistant",
                    "content": error_message,
                    "sources": []
                })
