
from backend.app.services.combined_video import (
    predict_combined_video
)

video_path = input("Enter video path: ").strip().strip('"')

print("\nStarting DeepShield combined video detection...")

result = predict_combined_video(video_path)

print("\n===== DEEPSHIELD COMBINED VIDEO RESULT =====")

for key, value in result.items():
    print(f"{key}: {value}")
