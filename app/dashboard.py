
from pathlib import Path
import json

import streamlit as st
import pandas as pd
import numpy as np
import joblib
import requests

import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import cv2

from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


# ==================================================
# 1. PROJECT CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent
OUTPUTS = ROOT / "outputs"
DATA = ROOT / "data"
VECTOR_DB = ROOT / "vector_db"

PATIENT_MODEL_PATH = OUTPUTS / "patient_risk_model.joblib"
DEVICE_MODEL_PATH = OUTPUTS / "device_maintenance_model.joblib"
OCT_MODEL_PATH = OUTPUTS / "oct_mobilenet_model.pth"

PATIENT_DATA_PATH = DATA / "synthetic" / "patient_risk.csv"
DEVICE_DATA_PATH = DATA / "synthetic" / "device_maintenance.csv"

OCT_TRAIN_PATH = DATA / "oct" / "train"

OLLAMA_URL = "http://localhost:11434/api/generate"
OLLAMA_MODEL = "qwen2.5:3b"

DEVICE = torch.device("cpu")
IMAGE_SIZE = 160

OCT_CLASSES = sorted([
    folder.name for folder in OCT_TRAIN_PATH.iterdir()
    if folder.is_dir()
]) if OCT_TRAIN_PATH.exists() else []


# ==================================================
# 2. STREAMLIT CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="Eye Care AI Intelligence",
    page_icon="👁️",
    layout="wide"
)

st.sidebar.title("👁️ Eye Care AI")
st.sidebar.caption("AI-powered ophthalmology analytics")

page = st.sidebar.radio(
    "Navigation",
    [
        "Overview",
        "OCT Image Prediction",
        "Patient Risk Analytics",
        "Device Maintenance",
        "RAG Knowledge Assistant"
    ]
)

st.sidebar.divider()
st.sidebar.markdown("### Technology Stack")
st.sidebar.write("Python")
st.sidebar.write("PyTorch / MobileNetV3")
st.sidebar.write("Scikit-learn")
st.sidebar.write("LangChain")
st.sidebar.write("ChromaDB")
st.sidebar.write("Ollama")
st.sidebar.write("Streamlit")


# ==================================================
# 3. LOAD TRAINED MODELS
# ==================================================

@st.cache_resource
def load_patient_model():
    return joblib.load(PATIENT_MODEL_PATH)


@st.cache_resource
def load_device_model():
    return joblib.load(DEVICE_MODEL_PATH)


@st.cache_resource
def load_oct_model():

    if len(OCT_CLASSES) != 4:
        raise ValueError("Expected four OCT training classes.")

    model = models.mobilenet_v3_small(weights=None)

    input_features = model.classifier[3].in_features

    model.classifier[3] = nn.Linear(
        input_features,
        len(OCT_CLASSES)
    )

    state_dict = torch.load(
        OCT_MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)
    model.to(DEVICE)
    model.eval()

    return model


@st.cache_resource
def load_rag_database():

    embedding_model = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True}
    )

    return Chroma(
        collection_name="eye_care_knowledge",
        persist_directory=str(VECTOR_DB),
        embedding_function=embedding_model
    )


# ==================================================
# 4. COMMON UTILITIES
# ==================================================

def show_safety_notice():

    st.info(
        "Educational research prototype only. "
        "Not intended for medical diagnosis, treatment "
        "decisions or real-world equipment safety decisions."
    )


def load_metrics(filename):

    path = OUTPUTS / filename

    if path.exists():
        with open(path, "r") as file:
            return json.load(file)

    return {}


# ==================================================
# 5. OVERVIEW PAGE
# ==================================================

if page == "Overview":

    st.title("Eye Care AI Intelligence Platform")

    st.write(
        "An integrated educational AI platform combining "
        "retinal image classification, synthetic patient "
        "risk analytics, device predictive maintenance "
        "and a local RAG knowledge assistant."
    )

    show_safety_notice()

    col1, col2, col3, col4 = st.columns(4)

    if PATIENT_DATA_PATH.exists():
        patient_count = len(pd.read_csv(PATIENT_DATA_PATH))
    else:
        patient_count = 0

    if DEVICE_DATA_PATH.exists():
        device_count = len(pd.read_csv(DEVICE_DATA_PATH))
    else:
        device_count = 0

    if OCT_TRAIN_PATH.exists():
        oct_count = sum(
            len(list(folder.glob("*")))
            for folder in OCT_TRAIN_PATH.iterdir()
            if folder.is_dir()
        )
    else:
        oct_count = 0

    with col1:
        st.metric("Patient Records", patient_count)

    with col2:
        st.metric("Device Records", device_count)

    with col3:
        st.metric("OCT Training Images", oct_count)

    with col4:
        st.metric("AI Modules", 4)

    st.divider()

    st.subheader("Project Modules")

    module_data = pd.DataFrame({
        "Module": [
            "OCT Image Classification",
            "Patient Risk Analytics",
            "Device Maintenance",
            "RAG Knowledge Assistant"
        ],
        "Technology": [
            "MobileNetV3 + PyTorch",
            "Logistic Regression",
            "Random Forest",
            "LangChain + ChromaDB + Ollama"
        ],
        "Data": [
            "Public OCT2017 subset",
            "Synthetic patient data",
            "Synthetic device data",
            "Local knowledge documents"
        ]
    })

    st.dataframe(
        module_data,
        use_container_width=True,
        hide_index=True
    )

    st.subheader("Model Performance Reference")

    patient_metrics = load_metrics(
        "patient_model_metrics.json"
    )

    device_metrics = load_metrics(
        "device_model_metrics.json"
    )

    oct_metrics = load_metrics(
        "oct_mobilenet_metrics.json"
    )

    metric_col1, metric_col2, metric_col3 = st.columns(3)

    with metric_col1:
        st.markdown("**Patient Model**")
        if "roc_auc" in patient_metrics:
            st.metric(
                "ROC AUC",
                f"{patient_metrics['roc_auc']:.3f}"
            )
        else:
            st.write("See patient metrics JSON.")

    with metric_col2:
        st.markdown("**Device Model**")
        if "roc_auc" in device_metrics:
            st.metric(
                "ROC AUC",
                f"{device_metrics['roc_auc']:.3f}"
            )
        else:
            st.write("See device metrics JSON.")

    with metric_col3:
        st.markdown("**OCT Model**")
        if "test_accuracy" in oct_metrics:
            st.metric(
                "Test accuracy",
                f"{oct_metrics['test_accuracy'] * 100:.1f}%"
            )
        else:
            st.write("See OCT metrics JSON.")

    st.caption(
        "Performance values come from previous experiments. "
        "Patient and device models use synthetic data. "
        "OCT results apply only to the limited experimental dataset."
    )


# ==================================================
# 6. OCT IMAGE PREDICTION
# ==================================================

elif page == "OCT Image Prediction":

    st.title("OCT Retinal Image Classification")

    st.write(
        "Upload an OCT image to obtain a model prediction "
        "and Grad-CAM visualization."
    )

    show_safety_notice()

    if not OCT_MODEL_PATH.exists():
        st.error("OCT model file not found.")

    elif not OCT_TRAIN_PATH.exists():
        st.error("OCT training folder not found.")

    elif len(OCT_CLASSES) != 4:
        st.error("Expected four OCT image classes.")

    else:

        uploaded_file = st.file_uploader(
            "Upload OCT image",
            type=["jpg", "jpeg", "png"]
        )

        if uploaded_file is not None:

            try:

                image = Image.open(
                    uploaded_file
                ).convert("RGB")

                transform = transforms.Compose([
                    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
                    transforms.ToTensor(),
                    transforms.Normalize(
                        mean=[0.485, 0.456, 0.406],
                        std=[0.229, 0.224, 0.225]
                    )
                ])

                image_tensor = transform(
                    image
                ).unsqueeze(0).to(DEVICE)

                with st.spinner("Loading OCT model..."):
                    model = load_oct_model()

                with torch.no_grad():
                    outputs = model(image_tensor)
                    probabilities = torch.softmax(
                        outputs, dim=1
                    )[0]

                predicted_index = probabilities.argmax().item()
                predicted_class = OCT_CLASSES[predicted_index]
                score = probabilities[predicted_index].item() * 100

                col1, col2 = st.columns(2)

                with col1:
                    st.subheader("Uploaded Image")
                    st.image(image, use_container_width=True)

                with col2:
                    st.subheader("Prediction")

                    st.metric(
                        "Predicted category",
                        predicted_class
                    )

                    st.metric(
                        "Model score",
                        f"{score:.2f}%"
                    )

                    st.caption(
                        "Softmax score, not a calibrated "
                        "clinical probability."
                    )

                st.divider()

                st.subheader("Scores for All Categories")

                score_df = pd.DataFrame({
                    "Category": OCT_CLASSES,
                    "Score (%)": [
                        round(value.item() * 100, 2)
                        for value in probabilities
                    ]
                }).set_index("Category")

                st.bar_chart(score_df)

                # Grad-CAM
                st.divider()
                st.subheader("Explainable AI - Grad-CAM")

                activations = []
                gradients = []

                target_layer = model.features[-1]

                def forward_hook(module, inputs, output):
                    activations.append(output)

                def backward_hook(module, grad_input, grad_output):
                    gradients.append(grad_output[0])

                forward_handle = target_layer.register_forward_hook(
                    forward_hook
                )

                backward_handle = target_layer.register_full_backward_hook(
                    backward_hook
                )

                try:

                    model.zero_grad(set_to_none=True)

                    output = model(image_tensor)
                    output[0, predicted_index].backward()

                    feature_maps = activations[0]
                    grads = gradients[0]

                    weights = grads.mean(
                        dim=(2, 3),
                        keepdim=True
                    )

                    cam = (weights * feature_maps).sum(dim=1)
                    cam = torch.relu(cam)[0].detach().cpu().numpy()

                    cam = cv2.resize(
                        cam,
                        (IMAGE_SIZE, IMAGE_SIZE)
                    )

                    cam = cam - cam.min()
                    cam = cam / (cam.max() + 1e-8)

                    heatmap = np.uint8(255 * cam)

                    heatmap = cv2.applyColorMap(
                        heatmap,
                        cv2.COLORMAP_JET
                    )

                    heatmap = cv2.cvtColor(
                        heatmap,
                        cv2.COLOR_BGR2RGB
                    )

                    original = np.array(
                        image.resize((IMAGE_SIZE, IMAGE_SIZE))
                    )

                    overlay = cv2.addWeighted(
                        original,
                        0.6,
                        heatmap,
                        0.4,
                        0
                    )

                finally:
                    forward_handle.remove()
                    backward_handle.remove()

                cam_col1, cam_col2 = st.columns(2)

                with cam_col1:
                    st.write("Grad-CAM Heatmap")
                    st.image(heatmap, use_container_width=True)

                with cam_col2:
                    st.write("Grad-CAM Overlay")
                    st.image(overlay, use_container_width=True)

                st.caption(
                    "Grad-CAM highlights image regions that influenced "
                    "the model output. It does not establish clinical "
                    "correctness."
                )

            except Exception as error:
                st.error(f"OCT prediction error: {error}")


# ==================================================
# 7. PATIENT RISK ANALYTICS
# ==================================================

elif page == "Patient Risk Analytics":

    st.title("Patient Risk Analytics")

    st.write(
        "Experimental risk-flag prediction using a "
        "Logistic Regression model trained on synthetic records."
    )

    show_safety_notice()

    if not PATIENT_MODEL_PATH.exists():
        st.error("Patient model file not found.")

    else:

        with st.form("patient_prediction_form"):

            st.subheader("Patient Input Features")

            col1, col2 = st.columns(2)

            with col1:

                age = st.number_input(
                    "Age",
                    min_value=18,
                    max_value=100,
                    value=45
                )

                diabetes_duration = st.number_input(
                    "Diabetes duration (years)",
                    min_value=0.0,
                    max_value=60.0,
                    value=5.0
                )

                hba1c = st.number_input(
                    "HbA1c (%)",
                    min_value=3.0,
                    max_value=20.0,
                    value=7.0
                )

            with col2:

                hypertension = st.selectbox(
                    "Hypertension",
                    ["No", "Yes"]
                )

                smoking = st.selectbox(
                    "Smoking status",
                    ["No", "Yes"]
                )

                bmi = st.number_input(
                    "BMI",
                    min_value=10.0,
                    max_value=80.0,
                    value=25.0
                )

            submitted = st.form_submit_button(
                "Predict Patient Risk Flag",
                use_container_width=True
            )

        if submitted:

            try:

                model = load_patient_model()

                patient_input = pd.DataFrame([{
                    "age": age,
                    "diabetes_duration_years": diabetes_duration,
                    "hba1c_percent": hba1c,
                    "hypertension": 1 if hypertension == "Yes" else 0,
                    "smoking_status": 1 if smoking == "Yes" else 0,
                    "bmi": bmi
                }])

                prediction = int(model.predict(patient_input)[0])

                probability = model.predict_proba(
                    patient_input
                )[0]

                class_index = list(model.classes_).index(1)
                risk_score = probability[class_index] * 100

                st.divider()
                st.subheader("Prediction Result")

                st.metric(
                    "Predicted synthetic risk flag",
                    "Flagged (1)" if prediction == 1 else "Not flagged (0)"
                )

                st.metric(
                    "Model score for flag 1",
                    f"{risk_score:.2f}%"
                )

                st.caption(
                    "This score is model output on synthetic data. "
                    "It is not a clinical risk estimate."
                )

            except Exception as error:
                st.error(f"Patient prediction error: {error}")


# ==================================================
# 8. DEVICE MAINTENANCE
# ==================================================

elif page == "Device Maintenance":

    st.title("Medical Device Predictive Maintenance")

    st.write(
        "Experimental maintenance prediction using a "
        "Random Forest model trained on synthetic telemetry."
    )

    show_safety_notice()

    if not DEVICE_MODEL_PATH.exists():
        st.error("Device model file not found.")

    else:

        with st.form("device_prediction_form"):

            st.subheader("Device Input Features")

            device_category = st.selectbox(
                "Device category",
                [
                    "Diagnostic instrument",
                    "Ophthalmic imaging",
                    "Surgical system"
                ]
            )

            col1, col2 = st.columns(2)

            with col1:

                device_age = st.number_input(
                    "Device age (years)",
                    min_value=0.0,
                    max_value=40.0,
                    value=5.0
                )

                operating_hours = st.number_input(
                    "Operating hours",
                    min_value=0.0,
                    max_value=200000.0,
                    value=5000.0
                )

                temperature = st.number_input(
                    "Temperature (°C)",
                    min_value=0.0,
                    max_value=150.0,
                    value=40.0
                )

                vibration = st.number_input(
                    "Vibration index",
                    min_value=0.0,
                    max_value=20.0,
                    value=1.0
                )

            with col2:

                error_events = st.number_input(
                    "Error events in last 90 days",
                    min_value=0,
                    max_value=10000,
                    value=2
                )

                maintenance_count = st.number_input(
                    "Maintenance count",
                    min_value=0,
                    max_value=1000,
                    value=2
                )

                downtime = st.number_input(
                    "Downtime hours in last 90 days",
                    min_value=0.0,
                    max_value=10000.0,
                    value=5.0
                )

            submitted = st.form_submit_button(
                "Predict Maintenance Flag",
                use_container_width=True
            )

        if submitted:

            try:

                model = load_device_model()

                device_input = pd.DataFrame([{
                    "device_category": device_category,
                    "device_age_years": device_age,
                    "operating_hours": operating_hours,
                    "temperature_c": temperature,
                    "vibration_index": vibration,
                    "error_events_90d": error_events,
                    "maintenance_count": maintenance_count,
                    "downtime_hours_90d": downtime
                }])

                prediction = int(model.predict(device_input)[0])

                probability = model.predict_proba(
                    device_input
                )[0]

                class_index = list(model.classes_).index(1)
                maintenance_score = probability[class_index] * 100

                st.divider()
                st.subheader("Prediction Result")

                st.metric(
                    "Predicted maintenance flag",
                    "Required (1)" if prediction == 1 else "Not flagged (0)"
                )

                st.metric(
                    "Model score for flag 1",
                    f"{maintenance_score:.2f}%"
                )

                st.caption(
                    "This is an experimental prediction from synthetic "
                    "telemetry, not an equipment safety assessment."
                )

            except Exception as error:
                st.error(f"Device prediction error: {error}")


# ==================================================
# 9. RAG KNOWLEDGE ASSISTANT
# ==================================================

elif page == "RAG Knowledge Assistant":

    st.title("Eye Care RAG Knowledge Assistant")

    st.write(
        "Ask questions using your local eye-care knowledge documents."
    )

    show_safety_notice()

    if not VECTOR_DB.exists():
        st.error("ChromaDB folder not found. Build the vector database first.")

    else:

        try:
            vector_store = load_rag_database()

            if "rag_messages" not in st.session_state:
                st.session_state.rag_messages = []

            if st.button("Clear RAG Chat"):
                st.session_state.rag_messages = []
                st.rerun()

            # Display conversation
            for message in st.session_state.rag_messages:

                with st.chat_message(message["role"]):
                    st.markdown(message["content"])

                    if message.get("sources"):
                        with st.expander("Source documents"):
                            for source in message["sources"]:
                                st.write("📄", source)

            question = st.chat_input(
                "Ask an eye-care or device maintenance question..."
            )

            if question:

                st.session_state.rag_messages.append({
                    "role": "user",
                    "content": question
                })

                with st.chat_message("user"):
                    st.markdown(question)

                with st.chat_message("assistant"):

                    with st.spinner(
                        "Searching documents and generating answer..."
                    ):

                        try:

                            results = vector_store.similarity_search(
                                question,
                                k=3
                            )

                            context = "\n\n".join(
                                doc.page_content for doc in results
                            )

                            sources = sorted({
                                Path(
                                    doc.metadata.get("source", "Unknown")
                                ).name
                                for doc in results
                            })

                            if not results:
                                answer = (
                                    "I could not find relevant information "
                                    "in the available documents."
                                )
                            else:

                                prompt = f"""
You are an educational eye-care knowledge assistant.

Answer using ONLY the supplied context.

If the information is unavailable, say:
"I could not find this information in the available documents."

Do not invent medical facts.
Do not diagnose diseases or recommend treatment.

CONTEXT:
{context}

QUESTION:
{question}

ANSWER:
"""

                                response = requests.post(
                                    OLLAMA_URL,
                                    json={
                                        "model": OLLAMA_MODEL,
                                        "prompt": prompt,
                                        "stream": False
                                    },
                                    timeout=180
                                )

                                response.raise_for_status()

                                answer = response.json()["response"]

                            st.markdown(answer)

                            if sources:
                                with st.expander("Source documents"):
                                    for source in sources:
                                        st.write("📄", source)

                            st.session_state.rag_messages.append({
                                "role": "assistant",
                                "content": answer,
                                "sources": sources
                            })

                        except requests.exceptions.ConnectionError:
                            st.error(
                                "Cannot connect to Ollama. "
                                "Please start the Ollama application."
                            )

                        except requests.exceptions.RequestException as error:
                            st.error(f"Ollama request failed: {error}")

        except Exception as error:
            st.error(f"RAG database error: {error}")


# ==================================================
# 10. FOOTER
# ==================================================

st.sidebar.divider()

st.sidebar.caption(
    "Eye Care AI Intelligence Platform | Educational Prototype"
)

st.sidebar.caption(
    "Synthetic patient and device data. "
    "Not clinically validated."
)
