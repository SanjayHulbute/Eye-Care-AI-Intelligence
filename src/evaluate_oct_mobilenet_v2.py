
from pathlib import Path
import torch
import torch.nn as nn
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report, confusion_matrix

DATA_DIR = Path("data/oct/val")
MODEL_PATH = Path("outputs/oct_mobilenet_v2.pth")
OUTPUT_DIR = Path("outputs")

IMAGE_SIZE = 160
DEVICE = torch.device("cpu")

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

dataset = datasets.ImageFolder(
    DATA_DIR,
    transform=transform
)

loader = DataLoader(
    dataset,
    batch_size=8,
    shuffle=False,
    num_workers=0
)

classes = dataset.classes

model = models.mobilenet_v3_small(weights=None)

input_features = model.classifier[3].in_features
model.classifier[3] = nn.Linear(
    input_features,
    len(classes)
)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location=DEVICE)
)

model.eval()

y_true = []
y_pred = []

with torch.no_grad():
    for images, labels in loader:
        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        y_true.extend(labels.numpy())
        y_pred.extend(predictions.numpy())

print("\nMobileNetV3 V2 Classification Report:\n")

print(classification_report(
    y_true,
    y_pred,
    target_names=classes,
    zero_division=0
))

cm = confusion_matrix(y_true, y_pred)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=classes,
    yticklabels=classes
)

plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("MobileNetV3 V2 Validation Confusion Matrix")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "oct_mobilenet_v2_confusion_matrix.png"
)

plt.show()

print("\nConfusion matrix saved successfully!")
