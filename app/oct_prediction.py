
import streamlit as st
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
from pathlib import Path
import pandas as pd
import numpy as np
import cv2

# --------------------------------------------------
# 1. Streamlit configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Eye Care AI Intelligence",
    page_icon="👁️",
    layout="wide"
)

st.title("Eye Care AI Intelligence Platform")
st.subheader("OCT Retinal Image Classification with Explainable AI")

st.write(
    "Educational AI prototype using MobileNetV3-Small "
    "and Grad-CAM visualization."
)

# --------------------------------------------------
# 2. Configuration
# --------------------------------------------------

MODEL_PATH = Path("outputs/oct_mobilenet_model.pth")
DATA_DIR = Path("data/oct/train")

DEVICE = torch.device("cpu")
IMAGE_SIZE = 160

if DATA_DIR.exists():
    classes = sorted([
        folder.name for folder in DATA_DIR.iterdir()
        if folder.is_dir()
    ])
else:
    classes = ["CNV", "DME", "DRUSEN", "NORMAL"]

# --------------------------------------------------
# 3. Load trained model
# --------------------------------------------------

@st.cache_resource
def load_model():

    model = models.mobilenet_v3_small(weights=None)

    input_features = model.classifier[3].in_features

    model.classifier[3] = nn.Linear(
        input_features,
        len(classes)
    )

    state_dict = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    return model


# --------------------------------------------------
# 4. Image preprocessing
# --------------------------------------------------

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


# --------------------------------------------------
# 5. Grad-CAM function
# --------------------------------------------------

def generate_gradcam(model, image_tensor, original_image, target_class):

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

        score = output[0, target_class]
        score.backward()

        feature_maps = activations[0]
        grads = gradients[0]

        weights = grads.mean(
            dim=(2, 3),
            keepdim=True
        )

        cam = (weights * feature_maps).sum(dim=1)
        cam = torch.relu(cam)

        cam = cam[0].detach().cpu().numpy()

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
            original_image.resize(
                (IMAGE_SIZE, IMAGE_SIZE)
            )
        )

        overlay = cv2.addWeighted(
            original,
            0.6,
            heatmap,
            0.4,
            0
        )

        return heatmap, overlay

    finally:
        forward_handle.remove()
        backward_handle.remove()


# --------------------------------------------------
# 6. Sidebar information
# --------------------------------------------------

st.sidebar.header("About this project")

st.sidebar.write("Model: MobileNetV3-Small")
st.sidebar.write("Image size: 160 × 160")
st.sidebar.write("Execution: CPU")
st.sidebar.write("Explainability: Grad-CAM")

st.sidebar.divider()

st.sidebar.write(
    "Dataset: OCT2017 public dataset subset"
)

# --------------------------------------------------
# 7. Safety notice
# --------------------------------------------------

st.warning(
    "Educational research prototype only. "
    "Not intended for medical diagnosis or treatment decisions."
)

# --------------------------------------------------
# 8. Upload image
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload an OCT retinal image",
    type=["jpg", "jpeg", "png"]
)

if not MODEL_PATH.exists():

    st.error(
        "Model file not found: outputs/oct_mobilenet_model.pth"
    )

elif not DATA_DIR.exists():

    st.error("OCT training folder not found.")

elif len(classes) != 4:

    st.error(
        "Expected four training classes. "
        "Please check your OCT training folder."
    )

elif uploaded_file is not None:

    try:

        image = Image.open(uploaded_file).convert("RGB")

        image_tensor = transform(image).unsqueeze(0).to(DEVICE)

        model = load_model()

        # ------------------------------------------
        # 9. Model prediction
        # ------------------------------------------

        with torch.no_grad():

            outputs = model(image_tensor)

            probabilities = torch.softmax(
                outputs,
                dim=1
            )[0]

        predicted_index = probabilities.argmax().item()

        predicted_class = classes[predicted_index]

        score = probabilities[predicted_index].item() * 100

        # ------------------------------------------
        # 10. Display prediction
        # ------------------------------------------

        st.divider()

        st.header("1. OCT Image Prediction")

        col1, col2 = st.columns(2)

        with col1:

            st.subheader("Uploaded OCT Image")

            st.image(
                image,
                use_container_width=True
            )

        with col2:

            st.subheader("Model Prediction")

            st.metric(
                "Predicted category",
                predicted_class
            )

            st.metric(
                "Model score",
                f"{score:.2f}%"
            )

            st.caption(
                "This score is the model's softmax output, "
                "not a calibrated clinical probability."
            )

        # ------------------------------------------
        # 11. Display all class scores
        # ------------------------------------------

        st.divider()

        st.header("2. Scores for All Categories")

        results = pd.DataFrame({

            "Category": classes,

            "Model score (%)": [
                round(value.item() * 100, 2)
                for value in probabilities
            ]

        }).set_index("Category")

        st.bar_chart(results)

        # ------------------------------------------
        # 12. Generate Grad-CAM
        # ------------------------------------------

        st.divider()

        st.header("3. Explainable AI - Grad-CAM")

        with st.spinner("Generating Grad-CAM visualization..."):

            heatmap, overlay = generate_gradcam(
                model,
                image_tensor,
                image,
                predicted_index
            )

        cam_col1, cam_col2 = st.columns(2)

        with cam_col1:

            st.subheader("Grad-CAM Heatmap")

            st.image(
                heatmap,
                use_container_width=True
            )

        with cam_col2:

            st.subheader("Grad-CAM Overlay")

            st.image(
                overlay,
                use_container_width=True
            )

        st.caption(
            "Highlighted areas indicate image regions that "
            "influenced this model prediction. They do not "
            "confirm disease or establish clinical correctness."
        )

        # ------------------------------------------
        # 13. Final safety information
        # ------------------------------------------

        st.info(
            "This AI application is an educational prototype. "
            "A qualified eye-care professional must assess "
            "medical images and make clinical decisions."
        )

    except Exception as error:

        st.error(f"An error occurred: {error}")

