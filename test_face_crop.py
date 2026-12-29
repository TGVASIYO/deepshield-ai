
import cv2
from pathlib import Path
from utils.face_detector import FaceDetector

BASE_DIR = Path(__file__).resolve().parent

detector = FaceDetector()

image, faces = detector.detect_faces(
    BASE_DIR / "test_image.jpg"
)

if len(faces) == 0:
    print("No face detected!")
    raise SystemExit

# Select the largest detected face
face = max(faces, key=lambda f: f[2] * f[3])

x, y, w, h = face[:4]

# Add 15% margin around the face
margin = 0.15

x1 = max(0, int(x - w * margin))
y1 = max(0, int(y - h * margin))
x2 = min(image.shape[1], int(x + w * (1 + margin)))
y2 = min(image.shape[0], int(y + h * (1 + margin)))

# Crop and resize
face_crop = image[y1:y2, x1:x2]
face_crop = cv2.resize(face_crop, (224, 224))

output_path = BASE_DIR / "face_crop.jpg"

cv2.imwrite(str(output_path), face_crop)

print("Face crop saved successfully!")
print("Crop dimensions:", face_crop.shape)
print("Saved at:", output_path)
