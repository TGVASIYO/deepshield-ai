
import sys
import gc
import av
from pathlib import Path
from PIL import Image
from statistics import mean, median

PROJECT_DIR = Path(__file__).resolve().parent
SMAUG_DIR = PROJECT_DIR / "models" / "pretrained" / "smaug"

sys.path.insert(0, str(SMAUG_DIR))

from smaug_image_detect import SmaugImageDetect

video_path = input("Enter video path: ").strip().strip('"')

print("\nExtracting up to 8 evenly spaced frames...")

images = []

with av.open(video_path) as container:
    if not container.streams.video:
        raise ValueError("No video stream found.")

    stream = container.streams.video[0]

    if container.duration:
        duration = float(container.duration / av.time_base)
    elif stream.duration and stream.time_base:
        duration = float(stream.duration * stream.time_base)
    else:
        duration = 0

    if duration > 0:
        targets = [
            duration * i / 8 for i in range(8)
        ]
        target_index = 0

        for frame in container.decode(video=0):
            if target_index >= len(targets):
                break

            if frame.time is not None and frame.time >= targets[target_index]:
                images.append(
                    Image.fromarray(
                        frame.to_ndarray(format="rgb24")
                    )
                )
                target_index += 1
    else:
        # Fallback if video duration is unavailable.
        for index, frame in enumerate(container.decode(video=0)):
            if index % 15 == 0:
                images.append(
                    Image.fromarray(
                        frame.to_ndarray(format="rgb24")
                    )
                )
            if len(images) >= 8:
                break

if not images:
    raise ValueError("No frames could be extracted.")

print("Frames extracted:", len(images))

print("\nLoading Smaug on CPU...")

detector = SmaugImageDetect.from_pretrained(
    str(SMAUG_DIR),
    device="cpu"
)

scores = []

print("\nAnalysing frames individually...")

for index, image in enumerate(images, start=1):
    score = float(detector(image, crops=1))
    scores.append(score)

    print(
        f"Frame {index}: "
        f"AI probability = {score:.4f} "
        f"({score * 100:.2f}%)"
    )

print("\n===== SMAUG VIDEO FRAME ANALYSIS =====")
print("Frames analysed:", len(scores))
print("Average AI probability:", round(mean(scores), 4))
print("Median AI probability:", round(median(scores), 4))
print("Minimum AI probability:", round(min(scores), 4))
print("Maximum AI probability:", round(max(scores), 4))
print("Frames above 0.5:", sum(s >= 0.5 for s in scores))
print("Frames below 0.5:", sum(s < 0.5 for s in scores))

del detector
gc.collect()
