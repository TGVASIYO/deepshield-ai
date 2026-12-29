
from pathlib import Path
import requests

MODEL_URL = (
    "https://media.githubusercontent.com/media/"
    "opencv/opencv_zoo/47534e27c9851bb1128ccc0102f1145e27f23f98/"
    "models/face_detection_yunet/face_detection_yunet_2026may.onnx"
)

OUTPUT_DIR = Path("models/pretrained")
MODEL_PATH = OUTPUT_DIR / "face_detection_yunet_2026may.onnx"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

print("Downloading YuNet model...")

response = requests.get(MODEL_URL, timeout=120)
response.raise_for_status()

MODEL_PATH.write_bytes(response.content)

print("\nDownload completed!")
print("File:", MODEL_PATH.resolve())
print("Size:", round(MODEL_PATH.stat().st_size / 1024, 2), "KB")
