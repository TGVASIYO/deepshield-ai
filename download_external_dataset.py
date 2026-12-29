
import csv
from pathlib import Path

import cv2
import numpy as np
from datasets import load_dataset
from PIL import Image

# Project paths
BASE_DIR = Path(__file__).resolve().parent

OUTPUT_DIR = BASE_DIR / "dataset_storage" / "external_test"

REAL_DIR = OUTPUT_DIR / "real"
FAKE_DIR = OUTPUT_DIR / "fake"

YUNET_PATH = (
    BASE_DIR / "models" / "pretrained" /
    "face_detection_yunet_2026may.onnx"
)

# Download target per class
TARGET_PER_CLASS = 50

# Maximum number of dataset rows to inspect
MAX_ROWS_TO_SCAN = 25000

REAL_DIR.mkdir(parents=True, exist_ok=True)
FAKE_DIR.mkdir(parents=True, exist_ok=True)

if not YUNET_PATH.exists():
    raise FileNotFoundError(
        f"YuNet model not found: {YUNET_PATH}"
    )

# Initialize YuNet face detector
detector = cv2.FaceDetectorYN.create(
    str(YUNET_PATH),
    "",
    (320, 320),
    0.7,
    0.3,
    5000
)

counts = {"real": 0, "fake": 0}
seen_hashes = set()

csv_path = OUTPUT_DIR / "external_test_sources.csv"

with open(csv_path, "w", newline="", encoding="utf-8") as csv_file:

    writer = csv.DictWriter(
        csv_file,
        fieldnames=["filename", "label", "generator", "source"]
    )

    writer.writeheader()

    print("Connecting to OpenFake dataset...")

    dataset = load_dataset(
        "ComplexDataLab/OpenFake",
        "core",
        split="test",
        streaming=True
    )

    print("Dataset connected!")
    print("Searching for images containing faces...")

    for row_number, row in enumerate(dataset):

        if row_number >= MAX_ROWS_TO_SCAN:
            break

        if counts["real"] >= TARGET_PER_CLASS and \
           counts["fake"] >= TARGET_PER_CLASS:
            break

        label = str(row.get("label", "")).lower()
        generator = str(row.get("model", "unknown"))

        if label not in ("real", "fake"):
            continue

        if counts[label] >= TARGET_PER_CLASS:
            continue

        try:
            image = row["image"]

            if image is None:
                continue

            if not isinstance(image, Image.Image):
                continue

            image = image.convert("RGB")

            # Avoid duplicate images when hashes are available
            image_hash = row.get("image_sha256")

            if image_hash:
                if image_hash in seen_hashes:
                    continue

            rgb = np.array(image)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

            height, width = bgr.shape[:2]
            detector.setInputSize((width, height))

            _, faces = detector.detect(bgr)

            # Keep only images with a detected face
            if faces is None or len(faces) == 0:
                continue

            number = counts[label] + 1
            filename = f"{label}_{number:03d}.jpg"

            output_dir = REAL_DIR if label == "real" else FAKE_DIR

            image.save(output_dir / filename, quality=95)

            if image_hash:
                seen_hashes.add(image_hash)

            writer.writerow({
                "filename": filename,
                "label": label,
                "generator": generator,
                "source": "ComplexDataLab/OpenFake"
            })

            counts[label] += 1

            print(
                f"{label.upper()}: "
                f"{counts[label]}/{TARGET_PER_CLASS} "
                f"| Generator: {generator}"
            )

        except Exception as error:
            print(f"Skipping row {row_number}: {error}")

print("\n========== DOWNLOAD SUMMARY ==========")
print("Real images:", counts["real"])
print("Fake images:", counts["fake"])
print("Total:", sum(counts.values()))
print("Source metadata:", csv_path)
print("======================================")

if sum(counts.values()) < TARGET_PER_CLASS * 2:
    print(
        "NOTE: Target not reached. "
        "We can resume or adjust the scan limit."
    )
