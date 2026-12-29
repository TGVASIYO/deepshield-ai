
from pathlib import Path
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from image_detector import DeepfakeImageDetector


# Paths
BASE_DIR = Path(__file__).resolve().parents[1]
TEST_DIR = BASE_DIR / "dataset_storage" / "face_dataset" / "test"
CHECKPOINT_PATH = BASE_DIR / "models" / "checkpoints" / "best_image_model.pth"

DEVICE = torch.device("cpu")
BATCH_SIZE = 8

# Preprocessing must match training, without random augmentation
test_transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

# Load test dataset
print("Loading test dataset...")

test_dataset = datasets.ImageFolder(
    TEST_DIR,
    transform=test_transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("Class mapping:", test_dataset.class_to_idx)
print("Test images:", len(test_dataset))

# Load trained model
print("\nLoading trained DeepShield model...")

model = DeepfakeImageDetector(pretrained=False).to(DEVICE)

checkpoint = torch.load(
    CHECKPOINT_PATH,
    map_location=DEVICE,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

print("Checkpoint epoch:", checkpoint["epoch"])
print("Best validation accuracy:",
      checkpoint["validation_accuracy"])

# Evaluate
all_predictions = []
all_labels = []

print("\nEvaluating test images...")

with torch.no_grad():
    for images, labels in test_loader:
        images = images.to(DEVICE)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.numpy())

# Metrics
accuracy = accuracy_score(all_labels, all_predictions)

precision = precision_score(
    all_labels, all_predictions,
    pos_label=test_dataset.class_to_idx["fake"],
    zero_division=0
)

recall = recall_score(
    all_labels, all_predictions,
    pos_label=test_dataset.class_to_idx["fake"],
    zero_division=0
)

f1 = f1_score(
    all_labels, all_predictions,
    pos_label=test_dataset.class_to_idx["fake"],
    zero_division=0
)

print("\n========== DEEPSHIELD TEST RESULTS ==========")
print(f"Accuracy:  {accuracy * 100:.2f}%")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")

print("\nConfusion Matrix:")
print(confusion_matrix(all_labels, all_predictions))

print("\nClassification Report:")
print(classification_report(
    all_labels,
    all_predictions,
    labels=[
        test_dataset.class_to_idx["real"],
        test_dataset.class_to_idx["fake"]
    ],
    target_names=["REAL", "FAKE"],
    zero_division=0
))
