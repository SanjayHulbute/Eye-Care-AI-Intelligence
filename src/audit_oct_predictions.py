
from pathlib import Path
import torch
import pandas as pd
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
from torch import nn

# Paths
DATA_DIR = Path("data/oct/val")
MODEL_PATH = Path("outputs/oct_mobilenet_model.pth")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cpu")
IMAGE_SIZE = 160
BATCH_SIZE = 8

# Same preprocessing used during training
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Load validation dataset
dataset = datasets.ImageFolder(
    DATA_DIR,
    transform=transform
)

loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

classes = dataset.classes

# Load trained model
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

# Generate predictions
rows = []

with torch.no_grad():
    for images, labels in loader:

        outputs = model(images)
        probabilities = torch.softmax(outputs, dim=1)

        scores, predictions = probabilities.max(dim=1)

        for i in range(len(labels)):
            actual = classes[labels[i].item()]
            predicted = classes[predictions[i].item()]

            rows.append({
                "image_path": dataset.samples[
                    len(rows)
                ][0],
                "actual_class": actual,
                "predicted_class": predicted,
                "model_score_percent": round(
                    scores[i].item() * 100, 2
                ),
                "correct_prediction": actual == predicted
            })

# Save audit report
report = pd.DataFrame(rows)

output_path = OUTPUT_DIR / "oct_prediction_audit.csv"
report.to_csv(output_path, index=False)

print("\nOCT Prediction Audit Completed!")
print("Total images:", len(report))
print("Correct predictions:", report["correct_prediction"].sum())
print("Incorrect predictions:", (~report["correct_prediction"]).sum())

print("\nClass-wise results:")
print(
    report.groupby("actual_class")[
        "correct_prediction"
    ].agg(["sum", "count"])
)

print("\nAudit saved to:", output_path)
