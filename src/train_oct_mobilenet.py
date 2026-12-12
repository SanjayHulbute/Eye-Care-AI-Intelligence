
from pathlib import Path
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

DATA_DIR = Path("data/oct")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

IMAGE_SIZE = 160
BATCH_SIZE = 8
EPOCHS = 8

DEVICE = torch.device("cpu")

print("Device:", DEVICE)

# Pretrained MobileNet expects 3-channel RGB images
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

train_dataset = datasets.ImageFolder(
    DATA_DIR / "train", transform=transform
)

val_dataset = datasets.ImageFolder(
    DATA_DIR / "val", transform=transform
)

test_dataset = datasets.ImageFolder(
    DATA_DIR / "test", transform=transform
)

classes = train_dataset.classes

assert val_dataset.classes == classes
assert test_dataset.classes == classes

print("Classes:", classes)
print("Training:", len(train_dataset))
print("Validation:", len(val_dataset))
print("Testing:", len(test_dataset))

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

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# Load pretrained MobileNetV3-Small
weights = models.MobileNet_V3_Small_Weights.DEFAULT
model = models.mobilenet_v3_small(weights=weights)

# Freeze feature extraction layers
for parameter in model.features.parameters():
    parameter.requires_grad = False

# Replace final classification layer
input_features = model.classifier[3].in_features
model.classifier[3] = nn.Linear(
    input_features,
    len(classes)
)

model = model.to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.classifier.parameters(),
    lr=0.001
)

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

            total_loss += loss.item() * labels.size(0)
            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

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
            OUTPUT_DIR / "oct_mobilenet_model.pth"
        )

# Evaluate best model on the held-out test set
model.load_state_dict(
    torch.load(
        OUTPUT_DIR / "oct_mobilenet_model.pth",
        map_location=DEVICE
    )
)

test_loss, test_accuracy = evaluate(test_loader)

metrics = {
    "model": "MobileNetV3-Small",
    "classes": classes,
    "best_validation_accuracy": best_val_accuracy,
    "test_accuracy": test_accuracy,
    "test_loss": test_loss,
    "epochs": EPOCHS,
    "image_size": IMAGE_SIZE
}

with open(
    OUTPUT_DIR / "oct_mobilenet_metrics.json", "w"
) as file:
    json.dump(metrics, file, indent=4)

print("\nMobileNetV3 training completed!")
print("Best validation accuracy:", round(best_val_accuracy, 4))
print("Test accuracy:", round(test_accuracy, 4))
print("Model saved: outputs/oct_mobilenet_model.pth")
