
from pathlib import Path
import cv2
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

from utils.face_detector import FaceDetector
from models.pretrained_detector import DeepfakeGuard

BASE_DIR = Path(__file__).resolve().parent
TEST_DIR = BASE_DIR / "dataset_storage" / "face_dataset" / "test"

# Dataset labels:
# real = 0
# fake = 1

detector = FaceDetector()
model = DeepfakeGuard()

y_true = []
y_pred = []

failed = 0
no_face = 0

for label_name, actual_label in [("real", 0), ("fake", 1)]:

    folder = TEST_DIR / label_name
    image_paths = list(folder.glob("*"))

    print(f"\nEvaluating {label_name}: {len(image_paths)} images")

    for image_path in tqdm(image_paths):

        try:
            image, faces = detector.detect_faces(image_path)

            if len(faces) == 0:
                no_face += 1
                continue

            # Select largest face
            face = max(faces, key=lambda f: f[2] * f[3])

            x, y, w, h = face[:4]
            margin = 0.15

            x1 = max(0, int(x - w * margin))
            y1 = max(0, int(y - h * margin))
            x2 = min(image.shape[1], int(x + w * (1 + margin)))
            y2 = min(image.shape[0], int(y + h * (1 + margin)))

            face_crop = image[y1:y2, x1:x2]

            if face_crop.size == 0:
                failed += 1
                continue

            face_crop = cv2.resize(face_crop, (224, 224))

            # Temporary file is not needed:
            # use a temporary image in memory through the model session
            face_rgb = cv2.cvtColor(face_crop, cv2.COLOR_BGR2RGB)
            face_rgb = face_rgb.astype("float32")
            face_rgb = face_rgb.reshape(1, 224, 224, 3)

            output = model.session.run(
                [model.output_name],
                {model.input_name: face_rgb}
            )[0]

            probability_real = float(output.reshape(-1)[0])

            # DeepfakeGuard: 0 = fake, 1 = real
            predicted_label = 0 if probability_real >= 0.5 else 1

            y_true.append(actual_label)
            y_pred.append(predicted_label)

        except Exception as error:
            failed += 1
            print(f"\nError with {image_path.name}: {error}")

print("\n========== EVALUATION RESULTS ==========")

print("Successfully evaluated:", len(y_true))
print("No face detected:", no_face)
print("Failed images:", failed)

if len(y_true) == 0:
    print("No images could be evaluated.")
    raise SystemExit

print("\nAccuracy:", round(accuracy_score(y_true, y_pred) * 100, 2), "%")
print("Precision:", round(precision_score(y_true, y_pred, zero_division=0), 4))
print("Recall:", round(recall_score(y_true, y_pred, zero_division=0), 4))
print("F1 Score:", round(f1_score(y_true, y_pred, zero_division=0), 4))

print("\nConfusion Matrix:")
print(confusion_matrix(y_true, y_pred, labels=[0, 1]))

print("\nClassification Report:")
print(
    classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["REAL", "FAKE"],
        zero_division=0
    )
)

print("========================================")
