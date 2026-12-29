<div align="center">

# 🛡️ AI Content Detection Platform

**Multimodal detection of AI-generated and manipulated images, videos and audio**

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Status](https://img.shields.io/badge/Status-In%20Development-orange)

[Features](#-features) • [Architecture](#-architecture) • [Getting Started](#-getting-started) • [API](#-api-reference) • [Roadmap](#-roadmap)

</div>

---

## 📖 Overview

Synthetic media is getting harder to spot by eye. This platform analyses uploaded media with deep learning models, computer vision and modality-specific detection pipelines, and estimates how likely it is to be AI-generated or manipulated.

## ✨ Features

| Modality | What it does | Core tools |
|---|---|---|
| 🖼️ **Image** | Flags AI-generated images | Smaug AI Image Detector, PyTorch |
| 🎬 **Video** | Samples and analyses frames for manipulation | OpenCV, PyTorch |
| 🎙️ **Audio** | Detects synthetic or cloned speech | PyTorch |

- ⚡ FastAPI backend with interactive API docs
- 🔀 Automatic routing of each file to the right pipeline
- 📊 Probability scores instead of a bare yes/no

## 🏗 Architecture

```mermaid
flowchart LR
    A[Upload] --> B[FastAPI]
    B --> C{Media type}
    C -->|Image| D[Smaug Detector]
    C -->|Video| E[Frame sampling + analysis]
    C -->|Audio| F[Audio model]
    D --> G[Score + verdict]
    E --> G
    F --> G
```

## 🧠 Image Detection Model

Image analysis uses [**Smaug-AI-Image-Detector**](https://huggingface.co/abacusai/Smaug-AI-Image-Detector) by Abacus.AI, an open-source fine-tune of Google's EmbeddingGemma-2, released under Apache 2.0. It returns the probability that an image is AI-generated.

```python
import sys
from huggingface_hub import snapshot_download

sys.path.insert(0, snapshot_download("abacusai/Smaug-AI-Image-Detector"))
from smaug_image_detect import SmaugImageDetect

detector = SmaugImageDetect.from_pretrained("abacusai/Smaug-AI-Image-Detector")
score = detector("photo.jpg")  # probability of being AI-generated
```

## 🚀 Getting Started

### Prerequisites
- Python 3.10+
- Git
- A GPU is recommended for faster inference

### Installation

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Run

```bash
uvicorn app.main:app --reload
```

Open **http://127.0.0.1:8000/docs** for the interactive API.

## 🔌 API Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/detect/image` | Analyse an image |
| `POST` | `/detect/video` | Analyse a video |
| `POST` | `/detect/audio` | Analyse an audio clip |
| `GET` | `/health` | Service status |

```bash
curl -X POST http://127.0.0.1:8000/detect/image -F "file=@photo.jpg"
```

Example response:

```json
{
  "media_type": "image",
  "ai_probability": 0.97,
  "verdict": "likely_ai_generated"
}
```

## 📁 Project Structure

```text
.
├── app/
│   ├── main.py          # FastAPI entry point
│   ├── routers/         # API endpoints
│   ├── pipelines/       # image, video, audio
│   └── utils/
├── models/              # weights (not committed)
├── tests/
├── requirements.txt
└── README.md
```

## 🗺 Roadmap

- [ ] Heatmaps highlighting manipulated regions
- [ ] Web dashboard
- [ ] Batch processing
- [ ] Docker deployment

## ⚠️ Limitations

Detection results are probabilistic and can be wrong, especially for heavily compressed, edited or unfamiliar content. Do not treat a score as proof on its own.

## 🤝 Contributing

Contributions are welcome. Fork the repo, create a feature branch, and open a pull request.

## 👨‍💻 Author

**Priyabrata Patra** and team

---

<div align="center">⭐ Star this repo if you find it useful!</div>
