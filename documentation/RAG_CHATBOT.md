
# RAG Healthcare Chatbot
## Eye Care AI Intelligence

### 1. Introduction

The Eye Care AI Intelligence project includes a
Retrieval-Augmented Generation (RAG) chatbot.

The chatbot is designed to answer questions using
information retrieved from project healthcare documents.

RAG combines document retrieval with language model
response generation.

### 2. What is RAG?

Retrieval-Augmented Generation is an approach that
provides relevant external information to a language
model before it generates a response.

This helps ground responses in the available
knowledge documents.

### 3. Project Knowledge Sources

The repository includes the following documents:

- documents/oct_diseases.txt
- documents/oct_fundamentals.txt
- documents/medical_device_maintenance.txt

These documents provide source material for the
healthcare information retrieval component.

### 4. RAG Workflow

The intended workflow consists of:

1. Document loading.
2. Text extraction and preprocessing.
3. Text chunking.
4. Embedding generation.
5. Vector database storage.
6. User query processing.
7. Similarity-based retrieval.
8. Context construction.
9. Language model response generation.
10. Displaying the response.

### 5. RAG Architecture

```mermaid
flowchart TD
    A[Healthcare Documents] --> B[Document Loader]
    B --> C[Text Processing]
    C --> D[Text Chunking]
    D --> E[Embedding Model]
    E --> F[Vector Database]

    G[User Question] --> H[Query Processing]
    H --> I[Query Embedding]
    I --> J[Relevant Document Retrieval]

    F --> J
    J --> K[Retrieved Context]
    K --> L[Language Model]
    L --> M[Generated Answer]
    M --> N[Streamlit Chat Interface]
```

### 6. Main Implementation Files

#### Document Loading

src/load_documents.py

Responsible for loading the available source documents,
according to its implementation.

#### Vector Database Creation

src/build_vector_db.py

Responsible for constructing the document retrieval
index and associated vector storage.

#### RAG Chatbot

src/rag_chatbot.py

Contains the chatbot functionality and retrieval-based
question-answering implementation.

#### Dashboard

app/rag_dashboard.py

Provides the chatbot dashboard interface.

### 7. Knowledge Base

The current repository includes information relating to:

- OCT diseases.
- OCT fundamentals.
- Medical device maintenance.

Additional documents can be introduced after checking
their accuracy, relevance, and usage permissions.

### 8. Benefits of RAG

- Uses project-specific knowledge sources.
- Retrieves relevant document content.
- Provides context-grounded responses.
- Supports healthcare education.
- Allows the knowledge base to be extended.

### 9. Limitations

- Responses depend on document quality.
- Retrieval may miss relevant information.
- Language models can produce incorrect answers.
- Retrieved information may be incomplete or outdated.
- Medical responses require professional verification.

### 10. Future Enhancements

- Improve retrieval quality.
- Add document source references.
- Improve document chunking.
- Evaluate answer relevance.
- Add additional verified healthcare documents.
- Improve response traceability.

### 11. Medical Disclaimer

The chatbot is intended for educational and research
purposes.

It must not replace professional medical advice,
diagnosis, or treatment.
