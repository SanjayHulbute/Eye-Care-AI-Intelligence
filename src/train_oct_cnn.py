
from pathlib import Path
import json
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

# Project paths
DATA_DIR = Path("data/oct")
OUTPUT_DIR = Path("outputs")
OUTPUT_DIR.mkdir(exist_ok=True)

# CPU-friendly settings
IMAGE_SIZE = 128
BATCH_SIZE = 8
EPOCHS = 5

DEVICE = torch.device("cpu")
print("Training device:", DEVICE)

# Image preprocessing
transform = transforms.Compose([
    transforms.Grayscale(num_output_channels=1),
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])

# Load datasets
train_dataset = datasets.ImageFolder(
    DATA_DIR / "train", transform=transform
)
val_dataset = datasets.ImageFolder(
    DATA_DIR / "val", transform=transform
)
test_dataset = datasets.ImageFolder(
    DATA_DIR / "test", transform=transform
)

class_names = train_dataset.classes
print("Classes:", class_names)
print("Training images:", len(train_dataset))
print("Validation images:", len(val_dataset))
print("Testing images:", len(test_dataset))

# Check class consistency
assert val_dataset.classes == class_names
assert test_dataset.classes == class_names

train_loader = DataLoader(
    train_dataset, batch_size=BATCH_SIZE, shuffle=True,
    num_workers=0
)
val_loader = DataLoader(
    val_dataset, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=0
)
test_loader = DataLoader(
    test_dataset, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=0
)

# Lightweight CNN
class OCTCNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 16 * 16, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

model = OCTCNN(num_classes=len(class_names)).to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# Training and validation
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
        torch.save(model.state_dict(), OUTPUT_DIR / "oct_cnn_model.pth")

# Load best validation checkpoint and evaluate test set
model.load_state_dict(
    torch.load(OUTPUT_DIR / "oct_cnn_model.pth", map_location=DEVICE)
)

test_loss, test_accuracy = evaluate(test_loader)

metrics = {
    "classes": class_names,
    "best_validation_accuracy": best_val_accuracy,
    "test_accuracy": test_accuracy,
    "test_loss": test_loss,
    "epochs": EPOCHS,
    "image_size": IMAGE_SIZE
}

with open(OUTPUT_DIR / "oct_cnn_metrics.json", "w") as file:
    json.dump(metrics, file, indent=4)

print("\nOCT CNN training completed!")
print("Test accuracy:", round(test_accuracy, 4))
print("Model saved to outputs/oct_cnn_model.pth")
print("Metrics saved to outputs/oct_cnn_metrics.json")
