
# System Architecture
## Eye Care AI Intelligence

### 1. Architecture Overview

The application is organized into modular components:

1. Streamlit presentation layer.
2. OCT image processing and classification layer.
3. Explainable AI layer.
4. RAG-based document retrieval layer.
5. Data and model storage layer.

### 2. High-Level Architecture

```mermaid
flowchart TD
    A[User] --> B[Streamlit Dashboard]

    B --> C[OCT Image Analysis]
    B --> D[RAG Healthcare Chatbot]

    C --> E[Image Preprocessing]
    E --> F[CNN Model]
    E --> G[MobileNet Model]
    E --> H[MobileNetV2 Model]

    F --> I[Prediction Results]
    G --> I
    H --> I

    I --> J[Grad-CAM Visualization]
    J --> K[Analysis Interface]

    D --> L[Document Loader]
    L --> M[Text Processing]
    M --> N[Embedding Generation]
    N --> O[Vector Database]
    O --> P[Relevant Context Retrieval]
    P --> Q[LLM Response Generation]

    Q --> R[Chatbot Interface]
```

### 3. Application Layer

#### Streamlit Dashboard

The dashboard provides the user interface.

Relevant project files:

- app/dashboard.py
- app/oct_prediction.py
- app/rag_dashboard.py

The dashboard connects users to the project's AI capabilities.

### 4. OCT Processing Layer

The OCT processing workflow includes:

1. Image upload.
2. Image preprocessing.
3. Model loading.
4. Model inference.
5. Prediction generation.
6. Result presentation.

The actual preprocessing configuration must match
the training configuration of each model.

### 5. Deep Learning Layer

The system contains implementations for:

- CNN
- MobileNet
- MobileNetV2

Relevant scripts:

- src/train_oct_cnn.py
- src/train_oct_mobilenet.py
- src/train_oct_mobilenet_v2.py
- src/evaluate_oct_model.py
- src/evaluate_oct_mobilenet.py
- src/evaluate_oct_mobilenet_v2.py

### 6. Explainable AI Layer

Grad-CAM provides visual explanations by highlighting
image regions that influence a model's prediction.

Relevant script:

- src/gradcam_oct.py

### 7. RAG Layer

The RAG component includes:

- Document loading.
- Document processing.
- Embedding generation.
- Vector database creation.
- Context retrieval.
- Response generation.

Relevant scripts:

- src/load_documents.py
- src/build_vector_db.py
- src/rag_chatbot.py

### 8. Storage Layer

The project uses local project documents, trained model
artifacts, and vector storage as configured by the implementation.

### 9. Design Principles

- Modular Python implementation.
- Reusable AI components.
- Separation of interface and processing logic.
- Maintainable project structure.
- Reproducible model evaluation.
- Responsible handling of medical information.

### 10. Architecture Limitations

The actual model-serving process, vector database,
embedding model, and LLM provider should be verified
against the corresponding Python implementation.
