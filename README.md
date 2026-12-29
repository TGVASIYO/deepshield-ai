<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f2027,50:2c5364,100:00c6ff&height=220&section=header&text=AI%20Content%20Detection&fontSize=48&fontColor=ffffff&animation=fadeIn&desc=Real%20or%20Synthetic%3F%20Let%27s%20find%20out.&descAlignY=65" width="100%" alt="AI Content Detection banner"/>

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=22&duration=3000&pause=800&color=00C6FF&center=true&vCenter=true&width=600&lines=Detect+AI-generated+images;Spot+manipulated+videos;Catch+synthetic+audio" alt="Typing animation"/>

<br/>

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Status](https://img.shields.io/badge/Status-In_Development-orange?style=for-the-badge)

**[✨ Features](#-features) &nbsp;•&nbsp; [🏗 Architecture](#-architecture) &nbsp;•&nbsp; [🚀 Start](#-getting-started) &nbsp;•&nbsp; [🔌 API](#-api-reference) &nbsp;•&nbsp; [🗺 Roadmap](#-roadmap)**

</div>

---

## 📖 Overview

Synthetic media is getting harder to spot by eye. This platform analyses uploaded media with deep learning models, computer vision and modality-specific detection pipelines, and estimates how likely it is to be AI-generated or manipulated.

## ✨ Features

<table>
<tr>
<td align="center" width="33%"><h1>🖼️</h1><h3>Image</h3>Flags AI-generated images<br/><br/><code>Smaug</code> <code>PyTorch</code></td>
<td align="center" width="33%"><h1>🎬</h1><h3>Video</h3>Samples and analyses frames<br/><br/><code>OpenCV</code> <code>PyTorch</code></td>
<td align="center" width="33%"><h1>🎙️</h1><h3>Audio</h3>Detects synthetic or cloned speech<br/><br/><code>PyTorch</code></td>
</tr>
</table>

> ⚡ FastAPI backend &nbsp;|&nbsp; 🔀 Automatic media routing &nbsp;|&nbsp; 📊 Probability scores

## 🏗 Architecture

```mermaid
flowchart LR
    A([📤 Upload]) --> B[⚡ FastAPI]
    B --> C{Media type?}
    C -->|Image| D[🖼️ Smaug Detector]
    C -->|Video| E[🎬 Frame Analysis]
    C -->|Audio| F[🎙️ Audio Model]
    D & E & F --> G[📊 AI Probability]
    G --> H([✅ Verdict])

    classDef io fill:#00c6ff,stroke:#0072ff,color:#000
    classDef core fill:#2c5364,stroke:#00c6ff,color:#fff
    classDef model fill:#6a11cb,stroke:#b388ff,color:#fff
    class A,H io
    class B,C,G core
    class D,E,F model
```

### 🔄 Request Flow

```mermaid
sequenceDiagram
    actor U as User
    participant API as FastAPI
    participant P as Pipeline
    participant M as Model
    U->>API: Upload media
    API->>P: Route by type
    P->>M: Preprocessed input
    M-->>P: Probability
    P-->>API: Score + verdict
    API-->>U: JSON response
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

<details>
<summary><b>📁 Project Structure (click to expand)</b></summary>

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

</details>

## 🗺 Roadmap

```mermaid
flowchart LR
    A[🔥 Manipulation heatmaps] --> B[🖥️ Web dashboard] --> C[📦 Batch processing] --> D[🐳 Docker deployment]
```

## ⚠️ Limitations

Detection results are probabilistic and can be wrong, especially for heavily compressed, edited or unfamiliar content. Do not treat a score as proof on its own.

## 🤝 Contributing

Contributions are welcome. Fork the repo, create a feature branch, and open a pull request.

## 👨‍💻 Author

**Priyabrata Patra** and team

---

<div align="center">

### ⭐ Star this repo if you find it useful!

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:00c6ff,50:2c5364,100:0f2027&height=120&section=footer" width="100%" alt=""/>

</div>
