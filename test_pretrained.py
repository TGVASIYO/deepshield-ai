
from pathlib import Path
from models.pretrained_detector import DeepfakeGuard

BASE_DIR = Path(__file__).resolve().parent

# Replace this with an actual image path
IMAGE_PATH = BASE_DIR / "test_image.jpg"

detector = DeepfakeGuard()

result = detector.predict(IMAGE_PATH)

print("\n========== DEEPSHIELD RESULT ==========")
print("Prediction:", result["prediction"])
print("Confidence:", result["confidence"], "%")
print("Real probability:", result["real_probability"], "%")
print("Fake probability:", result["fake_probability"], "%")
print("=======================================")
