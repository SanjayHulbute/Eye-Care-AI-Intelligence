
from pathlib import Path
import json
import torch
import torch.nn as nn

from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader

# Paths
DATA_DIR = Path("data/oct")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

DEVICE = torch.device("cpu")

IMAGE_SIZE = 160
BATCH_SIZE = 8
EPOCHS = 6

# Training augmentation
train_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(5),
    transforms.ColorJitter(
        brightness=0.10,
        contrast=0.10
    ),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Validation preprocessing: no random augmentation
val_transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

train_dataset = datasets.ImageFolder(
    DATA_DIR / "train",
    transform=train_transform
)

val_dataset = datasets.ImageFolder(
    DATA_DIR / "val",
    transform=val_transform
)

classes = train_dataset.classes

assert val_dataset.classes == classes

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Classes:", classes)
print("Device:", DEVICE)

# Load pretrained MobileNetV3
weights = models.MobileNet_V3_Small_Weights.DEFAULT
model = models.mobilenet_v3_small(weights=weights)

# Initially freeze all feature layers
for parameter in model.features.parameters():
    parameter.requires_grad = False

# Unfreeze last two feature blocks
for parameter in model.features[-2:].parameters():
    parameter.requires_grad = True

# Replace classifier
input_features = model.classifier[3].in_features

model.classifier[3] = nn.Linear(
    input_features,
    len(classes)
)

model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()

# Different learning rates for feature extractor and classifier
optimizer = torch.optim.Adam([
    {
        "params": model.features[-2:].parameters(),
        "lr": 0.0001
    },
    {
        "params": model.classifier.parameters(),
        "lr": 0.0005
    }
])

def evaluate(loader):
    model.eval()

    correct = 0
    total = 0
    total_loss = 0.0

    with torch.no_grad():
        for images, labels in loader:
            images = images.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(images)
            loss = criterion(outputs, labels)

            predictions = outputs.argmax(dim=1)

            correct += (
                predictions == labels
            ).sum().item()

            total += labels.size(0)
            total_loss += loss.item() * labels.size(0)

    return total_loss / total, correct / total


best_val_accuracy = 0.0

for epoch in range(EPOCHS):

    model.train()
    running_loss = 0.0

    for images, labels in train_loader:

        images = images.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)

    train_loss = running_loss / len(train_dataset)

    val_loss, val_accuracy = evaluate(val_loader)

    print(
        f"Epoch {epoch + 1}/{EPOCHS} | "
        f"Train Loss: {train_loss:.4f} | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Accuracy: {val_accuracy:.4f}"
    )

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            model.state_dict(),
            OUTPUT_DIR / "oct_mobilenet_v2.pth"
        )

# Save training metrics
metrics = {
    "model": "MobileNetV3-Small V2",
    "classes": classes,
    "best_validation_accuracy": best_val_accuracy,
    "epochs": EPOCHS,
    "image_size": IMAGE_SIZE
}

with open(
    OUTPUT_DIR / "oct_mobilenet_v2_metrics.json",
    "w"
) as file:
    json.dump(metrics, file, indent=4)

print("\nMobileNetV3 V2 training completed!")
print("Best validation accuracy:", best_val_accuracy)
print("Model saved: outputs/oct_mobilenet_v2.pth")
