from backend.app.services.mars_video import predict_video

video_path = input("Enter video file path: ").strip().strip('"')

print("\nStarting MARS video detection...")

result = predict_video(video_path)

print("\n===== DEEPSHIELD VIDEO RESULT =====")

for key, value in result.items():
    print(f"{key}: {value}")