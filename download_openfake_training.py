
import csv
from pathlib import Path
from datasets import load_dataset

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "dataset_storage" / "openfake_training"

TARGETS = {
    "train": {"fake": 800, "real": 800},
    "validation": {"fake": 200, "real": 200}
}


def download_split(split_name, targets):
    print(f"\n========== {split_name.upper()} DOWNLOAD ==========")

    split_dir = OUTPUT_DIR / split_name

    for label in ["fake", "real"]:
        (split_dir / label).mkdir(parents=True, exist_ok=True)

    counts = {"fake": 0, "real": 0}
    metadata = []

    print(f"Loading OpenFake {split_name}...")

    dataset = load_dataset(
        "ComplexDataLab/OpenFake",
        "core",
        split=split_name,
        streaming=True
    )

    for row in dataset:
        label = str(row.get("label", "")).lower().strip()

        if label not in counts:
            continue

        if counts[label] >= targets[label]:
            continue

        image = row.get("image")

        if image is None:
            continue

        try:
            image = image.convert("RGB")

            next_number = counts[label] + 1
            filename = f"{label}_{next_number:04d}.jpg"
            save_path = split_dir / label / filename

            image.save(save_path, format="JPEG", quality=95)
            counts[label] += 1

            metadata.append({
                "filename": filename,
                "label": label,
                "model": row.get("model", "unknown"),
                "type": row.get("type", "unknown"),
                "row_id": row.get("row_id", "unknown")
            })

            if counts[label] % 100 == 0:
                print(f"{label.upper()}: {counts[label]}")

        except Exception as error:
            print("Image processing error:", error)

        if all(counts[k] >= targets[k] for k in targets):
            break

    metadata_path = split_dir / "metadata.csv"

    with open(metadata_path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["filename", "label", "model", "type", "row_id"]
        )
        writer.writeheader()
        writer.writerows(metadata)

    print(f"\n{split_name.upper()} SUMMARY")
    print("REAL:", counts["real"])
    print("FAKE:", counts["fake"])
    print("TOTAL:", sum(counts.values()))

    return counts


if __name__ == "__main__":
    print("=" * 55)
    print("       DEEPSHIELD OPENFAKE TRAINING DATASET")
    print("=" * 55)

    train_counts = download_split("train", TARGETS["train"])
    val_counts = download_split("validation", TARGETS["validation"])

    print("\n========== FINAL SUMMARY ==========")
    print("Training images:", sum(train_counts.values()))
    print("Validation images:", sum(val_counts.values()))
    print("\nDataset location:", OUTPUT_DIR)
