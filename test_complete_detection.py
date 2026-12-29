
from pathlib import Path

from utils.face_detector import FaceDetector
from models.pretrained_detector import DeepfakeGuard

BASE_DIR = Path(__file__).resolve().parent

# Step 1: Detect face
face_detector = FaceDetector()

image, faces = face_detector.detect_faces(
    BASE_DIR / "test_image.jpg"
)

if len(faces) == 0:
    print("No face detected. Cannot continue.")
    raise SystemExit

# Step 2: Crop largest face
face = max(faces, key=lambda f: f[2] * f[3])

x, y, w, h = face[:4]

margin = 0.15

x1 = max(0, int(x - w * margin))
y1 = max(0, int(y - h * margin))
x2 = min(image.shape[1], int(x + w * (1 + margin)))
y2 = min(image.shape[0], int(y + h * (1 + margin)))

import cv2

face_crop = image[y1:y2, x1:x2]
face_crop = cv2.resize(face_crop, (224, 224))

crop_path = BASE_DIR / "face_crop.jpg"
cv2.imwrite(str(crop_path), face_crop)

# Step 3: Deepfake classification
model = DeepfakeGuard()
result = model.predict(crop_path)

print("\n========== DEEPSHIELD RESULT ==========")
print("Faces detected:", len(faces))
print("Prediction:", result["prediction"])
print("Confidence:", result["confidence"], "%")
print("Real probability:", result["real_probability"], "%")
print("Fake probability:", result["fake_probability"], "%")
print("=======================================")

