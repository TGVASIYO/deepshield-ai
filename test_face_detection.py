
from pathlib import Path
from utils.face_detector import FaceDetector
import cv2

BASE_DIR = Path(__file__).resolve().parent
IMAGE_PATH = BASE_DIR / "test_image.jpg"

detector = FaceDetector()

faces = detector.detect_faces(IMAGE_PATH)

print("\n========== FACE DETECTION ==========")
print("Faces detected:", len(faces))

for i, face in enumerate(faces):
    output_path = BASE_DIR / f"detected_face_{i+1}.jpg"

    # Convert RGB back to BGR for OpenCV saving
    cv2.imwrite(
        str(output_path),
        cv2.cvtColor(face, cv2.COLOR_RGB2BGR)
    )

    print("Saved:", output_path)

print("====================================")
