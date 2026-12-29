
import json
from pathlib import Path
import onnxruntime as ort

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "models" / "pretrained" / "deepfakeguard_v2.onnx"
LABEL_PATH = BASE_DIR / "models" / "pretrained" / "labels_v2.json"

print("Loading DeepfakeGuard V2...")

session = ort.InferenceSession(
    str(MODEL_PATH),
    providers=["CPUExecutionProvider"]
)

print("\nMODEL INPUT DETAILS")
for item in session.get_inputs():
    print("Name:", item.name)
    print("Shape:", item.shape)
    print("Type:", item.type)

print("\nMODEL OUTPUT DETAILS")
for item in session.get_outputs():
    print("Name:", item.name)
    print("Shape:", item.shape)
    print("Type:", item.type)

print("\nMODEL LABELS")
with open(LABEL_PATH, "r", encoding="utf-8") as file:
    labels = json.load(file)

print(json.dumps(labels, indent=4))

print("\nModel inspection completed!")
