
import torch
import torch.nn as nn
import torchvision.models as models
from torchvision import transforms
from PIL import Image
import numpy as np
import cv2
import matplotlib.pyplot as plt
import os

# -----------------------------
# 1. Configuration
# -----------------------------

MODEL_PATH = "outputs/oct_mobilenet_model.pth"

# Change this to an image that exists in your test folder
IMAGE_PATH = "data/oct/test/CNV"

CLASS_NAMES = ["CNV", "DME", "DRUSEN", "NORMAL"]

DEVICE = torch.device("cpu")
IMAGE_SIZE = 160

# -----------------------------
# 2. Load MobileNetV3 model
# -----------------------------

model = models.mobilenet_v3_small(weights=None)

model.classifier[3] = nn.Linear(
    model.classifier[3].in_features,
    len(CLASS_NAMES)
)

checkpoint = torch.load(
    MODEL_PATH,
    map_location=DEVICE,
    weights_only=True
)

if isinstance(checkpoint, dict) and "state_dict" in checkpoint:
    checkpoint = checkpoint["state_dict"]

model.load_state_dict(checkpoint)
model.to(DEVICE)
model.eval()

# -----------------------------
# 3. Select target layer
# -----------------------------

target_layer = model.features[-1]

activations = None
gradients = None

def forward_hook(module, inputs, output):
    global activations
    activations = output

def backward_hook(module, grad_input, grad_output):
    global gradients
    gradients = grad_output[0]

target_layer.register_forward_hook(forward_hook)
target_layer.register_full_backward_hook(backward_hook)

# -----------------------------
# 4. Image preprocessing
# -----------------------------

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Select the first image from the chosen class folder
if os.path.isdir(IMAGE_PATH):
    image_files = [
        f for f in os.listdir(IMAGE_PATH)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    ]

    if not image_files:
        raise FileNotFoundError("No images found in the selected folder.")

    IMAGE_PATH = os.path.join(IMAGE_PATH, sorted(image_files)[0])

image = Image.open(IMAGE_PATH).convert("RGB")
input_tensor = transform(image).unsqueeze(0).to(DEVICE)

# -----------------------------
# 5. Generate model prediction
# -----------------------------

model.zero_grad()

output = model(input_tensor)
predicted_class = output.argmax(dim=1).item()

score = output[0, predicted_class]
score.backward()

print("Image:", IMAGE_PATH)
print("Predicted class:", CLASS_NAMES[predicted_class])

# -----------------------------
# 6. Generate Grad-CAM heatmap
# -----------------------------

weights = gradients.mean(dim=(2, 3), keepdim=True)

cam = (weights * activations).sum(dim=1).squeeze()
cam = torch.relu(cam)

cam = cam.detach().cpu().numpy()
cam = cv2.resize(cam, (IMAGE_SIZE, IMAGE_SIZE))

cam = cam - cam.min()
cam = cam / (cam.max() + 1e-8)

heatmap = np.uint8(255 * cam)
heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

# -----------------------------
# 7. Overlay heatmap on image
# -----------------------------

original = np.array(
    image.resize((IMAGE_SIZE, IMAGE_SIZE))
)

overlay = cv2.addWeighted(
    original, 0.6,
    heatmap, 0.4,
    0
)

# -----------------------------
# 8. Display and save results
# -----------------------------

os.makedirs("outputs/gradcam", exist_ok=True)

plt.figure(figsize=(12, 4))

plt.subplot(1, 3, 1)
plt.imshow(original)
plt.title("Original OCT")
plt.axis("off")

plt.subplot(1, 3, 2)
plt.imshow(heatmap)
plt.title("Grad-CAM Heatmap")
plt.axis("off")

plt.subplot(1, 3, 3)
plt.imshow(overlay)
plt.title("Grad-CAM Overlay")
plt.axis("off")

plt.tight_layout()

output_path = "outputs/gradcam/oct_gradcam_result.png"
plt.savefig(output_path, dpi=150)
plt.show()

print("Grad-CAM image saved:", output_path)
