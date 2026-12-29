
from pathlib import Path
from huggingface_hub import hf_hub_download

REPO_ID = "Samson5827/deepfakeguard-v2"

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models" / "pretrained"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

FILES = [
    "deepfakeguard_v2.onnx",
    "labels_v2.json"
]

print("Downloading DeepfakeGuard V2...")

for filename in FILES:
    print(f"\nDownloading {filename}...")

    path = hf_hub_download(
        repo_id=REPO_ID,
        filename=filename,
        local_dir=MODEL_DIR
    )

    print("Saved:", path)

print("\nPretrained model download completed!")
print("Model directory:", MODEL_DIR)
