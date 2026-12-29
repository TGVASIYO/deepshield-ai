

from pathlib import Path
from io import BytesIO
from collections import Counter
import time
import requests
from PIL import Image
from tqdm import tqdm

# Dataset information
DATASET_ID = "RajuFace/140k-Real-and-Fake-Faces"
API_URL = "https://datasets-server.huggingface.co/rows"

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "dataset_storage" / "face_dataset"

# Required images per split
SPLITS = {
    "train": 2000,
    "validation": 400,
    "test": 400
}

LABELS = {
    0: "real",
    1: "fake"
}

session = requests.Session()


def create_folders():
    for split in SPLITS:
        for category in LABELS.values():
            folder = OUTPUT_DIR / split / category
            folder.mkdir(parents=True, exist_ok=True)

    print("Dataset folders ready!")


def get_existing_counts(split):
    counts = Counter()

    for category in LABELS.values():
        folder = OUTPUT_DIR / split / category
        counts[category] = len(list(folder.glob("*.jpg")))

    return counts


def request_with_retry(url, params=None):
    for attempt in range(5):
        try:
            response = session.get(
                url,
                params=params,
                timeout=90
            )
            response.raise_for_status()
            return response

        except requests.RequestException as error:
            print(f"\nRequest failed ({attempt + 1}/5): {error}")
            time.sleep(2 * (attempt + 1))

    return None


def download_image(image_url, save_path):
    for attempt in range(5):
        try:
            response = session.get(
                image_url,
                timeout=60
            )
            response.raise_for_status()

            image = Image.open(BytesIO(response.content))
            image = image.convert("RGB")

            # Save to a temporary file first
            temp_path = save_path.with_suffix(".tmp.jpg")
            image.save(temp_path, format="JPEG", quality=95)
            temp_path.replace(save_path)

            return True

        except Exception as error:
            print(f"\nImage download failed ({attempt + 1}/5): {error}")
            time.sleep(2 * (attempt + 1))

    return False


def download_split(split, per_class):
    print(f"\nProcessing {split.upper()} split...")

    counts = get_existing_counts(split)

    print(
        f"Already downloaded: "
        f"Real={counts['real']}, Fake={counts['fake']}"
    )

    total = per_class * 2

    with tqdm(
        total=total,
        initial=min(sum(counts.values()), total),
        desc=split
    ) as progress:

        offset = 0
        page_size = 100

        while (
            counts["real"] < per_class
            or counts["fake"] < per_class
        ):

            params = {
                "dataset": DATASET_ID,
                "config": "default",
                "split": split,
                "offset": offset,
                "length": page_size
            }

            response = request_with_retry(API_URL, params)

            if response is None:
                raise RuntimeError(
                    f"Could not retrieve {split} records."
                )

            data = response.json()
            rows = data.get("rows", [])

            if not rows:
                break

            for item in rows:
                row = item["row"]

                label = int(row["label"])

                if label not in LABELS:
                    continue

                category = LABELS[label]

                if counts[category] >= per_class:
                    continue

                image_url = row["image"]["src"]

                folder = OUTPUT_DIR / split / category

                number = counts[category] + 1

                save_path = folder / (
                    f"{category}_{number:05d}.jpg"
                )

                # Avoid overwriting an existing file
                while save_path.exists():
                    number += 1
                    save_path = folder / (
                        f"{category}_{number:05d}.jpg"
                    )

                success = download_image(
                    image_url,
                    save_path
                )

                if success:
                    counts[category] += 1
                    progress.update(1)

            offset += len(rows)

            if offset >= data.get("num_rows_total", 0):
                break

    print(f"\n{split.upper()} completed!")
    print(f"Real images: {counts['real']}")
    print(f"Fake images: {counts['fake']}")

    if (
        counts["real"] < per_class
        or counts["fake"] < per_class
    ):
        raise RuntimeError(
            f"Incomplete {split} split. "
            f"Please rerun the script to resume."
        )


def main():
    print("=" * 50)
    print("       DEEPSHIELD AI DATASET PREPARATION")
    print("=" * 50)

    create_folders()

    for split, per_class in SPLITS.items():
        download_split(split, per_class)

    print("\n" + "=" * 50)
    print("DATASET DOWNLOAD COMPLETED!")
    print("=" * 50)

    print("\nFinal dataset location:")
    print(OUTPUT_DIR)


if __name__ == "__main__":
    main()
