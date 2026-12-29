
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATASET_DIR = BASE_DIR / "dataset_storage" / "face_dataset"

SPLITS = ["train", "validation", "test"]
CLASSES = ["real", "fake"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

total_images = 0

print("=" * 45)
print("       DEEPSHIELD AI DATASET VERIFICATION")
print("=" * 45)

for split in SPLITS:
    print(f"\n{split.upper()} DATASET")

    for class_name in CLASSES:
        folder = DATASET_DIR / split / class_name

        if not folder.exists():
            print(f"{class_name.upper()}: FOLDER NOT FOUND")
            continue

        count = sum(
            1 for file in folder.iterdir()
            if file.is_file()
            and file.suffix.lower() in IMAGE_EXTENSIONS
        )

        total_images += count
        print(f"{class_name.upper()}: {count} images")

print("\nTOTAL IMAGES:", total_images)

if total_images == 5600:
    print("SUCCESS: Dataset verification completed!")
else:
    print("WARNING: Expected 5600 images.")
