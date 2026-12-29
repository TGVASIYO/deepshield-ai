
import sys
import gc
import av
from pathlib import Path

from PIL import Image

PROJECT_DIR = Path(__file__).resolve().parent
SMAUG_DIR = PROJECT_DIR / "models" / "pretrained" / "smaug"

sys.path.insert(0, str(SMAUG_DIR))

from smaug_image_detect import SmaugImageDetect

video_path = input("Enter video path: ").strip().strip('"')

print("\nExtracting a frame from video...")

with av.open(video_path) as container:
    if not container.streams.video:
        raise ValueError("No video stream found.")

    video_frame = next(container.decode(video=0), None)

    if video_frame is None:
        raise ValueError("Could not extract video frame.")

    image = Image.fromarray(
        video_frame.to_ndarray(format="rgb24")
    )

print("Frame extracted:", image.size)

print("\nLoading Smaug model on CPU...")

detector = SmaugImageDetect.from_pretrained(
    str(SMAUG_DIR),
    device="cpu"
)

print("Smaug loaded successfully.")

print("\nAnalysing frame...")

score = detector(image, crops=1)

print("\n===== SMAUG VIDEO FRAME RESULT =====")
print("AI probability:", round(float(score), 4))
print("Real probability:", round(1.0 - float(score), 4))
print("Prediction:", "AI_GENERATED" if score >= 0.5 else "REAL")

del detector
gc.collect()
