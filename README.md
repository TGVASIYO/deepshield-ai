 <div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:0f2027,50:2c5364,100:00c6ff&height=220&section=header&text=DeepShield%20AI&fontSize=58&fontColor=ffffff&animation=fadeIn&desc=Real%20or%20Synthetic%3F%20Discover%20the%20Truth.&descAlignY=68" width="100%" alt="DeepShield AI Banner"/>

# 🛡️ DeepShield AI

### Intelligent Multimodal AI Content Detection Platform

**Detecting AI-generated and manipulated digital media through deep learning.**

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&size=20&duration=3000&pause=800&color=00C6FF&center=true&vCenter=true&width=650&lines=Analyze+AI-generated+images;Investigate+synthetic+videos;Explore+multimodal+content+verification;Building+trust+in+the+digital+world" alt="Typing animation"/>

<br/>

![Python](https://img.shields.io/badge/Python-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)
![Status](https://img.shields.io/badge/Status-Under_Development-orange?style=for-the-badge)

[Features](#-key-features) • [Architecture](#-system-architecture) • [Models](#-detection-technologies) • [Installation](#-getting-started) • [API](#-api-reference) • [Roadmap](#-roadmap)

</div>

---

## 📖 About the Project

DeepShield AI is an AI-powered digital content detection platform designed to analyze and identify potentially AI-generated or manipulated media.

With the rapid growth of generative AI technologies, distinguishing authentic content from synthetic content has become increasingly challenging.

DeepShield aims to address this challenge through deep learning models, computer vision, and modality-specific detection pipelines.

The platform currently focuses on image detection and experimental video analysis, with audio detection planned as a future extension.

### 🎯 Project Objectives

- Identify AI-generated images using pretrained deep learning models.
- Analyze video content through frame extraction and detection.
- Explore synthetic audio and voice detection.
- Provide probability-based detection results.
- Develop a unified backend for different media types.
- Build a scalable architecture for future multimodal analysis.

## ✨ Key Features

<table>
<tr>
<td align="center" width="33%">
<h1>🖼️</h1>
<h3>Image Detection</h3>
Analyze images and estimate the likelihood of AI generation.
<br/><br/>
<code>Smaug</code> <code>PyTorch</code>
<br/>
<sub>Implemented</sub>
</td>
<td align="center" width="33%">
<h1>🎬</h1>
<h3>Video Analysis</h3>
Extract video frames and analyze them using detection pipelines.
<br/><br/>
<code>MARS</code> <code>Smaug</code>
<br/>
<sub>Experimental</sub>
</td>
<td align="center" width="33%">
<h1>🎙️</h1>
<h3>Audio Detection</h3>
Explore identification of synthetic and cloned speech.
<br/><br/>
<code>Audio ML</code>
<br/>
<sub>Planned</sub>
</td>
</tr>
</table>

### Additional Capabilities

- FastAPI-based backend architecture.
- Modular detection services.
- Probability-based predictions.
- Video frame-level analysis.
- JSON-based API responses.
- Extensible multimodal architecture.

---

## 🖥️ Project Visuals

DeepShield is designed to provide an intuitive interface for analyzing digital content.

**Suggested screenshots to add to the repository:**

| Screenshot | File location |
|---|---|
| Main dashboard | `docs/images/dashboard.png` |
| Image upload interface | `docs/images/image-upload.png` |
| Image detection result | `docs/images/image-result.png` |
| Video analysis result | `docs/images/video-result.png` |
| API documentation | `docs/images/api-docs.png` |
| Detection probability visualization | `docs/images/probability-chart.png` |

After adding the actual screenshots, display them using:

```html
<div align="center">
  <img src="docs/images/dashboard.png" width="90%" alt="DeepShield Dashboard"/>
  <p><b>DeepShield AI Dashboard</b></p>
  <img src="docs/images/image-result.png" width="90%" alt="Image Detection Result"/>
  <p><b>AI Image Detection Result</b></p>
  <img src="docs/images/video-result.png" width="90%" alt="Video Detection Result"/>
  <p><b>Video Analysis Result</b></p>
</div>
```

---

## 🏗️ System Architecture

DeepShield follows a modular backend architecture in which uploaded media is routed to the corresponding detection pipeline.

```mermaid
flowchart TD
    A([User Uploads Media]) --> B[FastAPI Backend]
    B --> C{Media Type}

    C -->|Image| D[Image Detection Pipeline]
    C -->|Video| E[Video Analysis Pipeline]
    C -->|Audio| F[Audio Detection - Planned]

    D --> G[Smaug Image Detector]
    E --> H[Video Frame Extraction]
    H --> I[MARS + Smaug Analysis]

    G --> J[Prediction Processing]
    I --> J
    F -. Future Integration .-> J

    J --> K[Probability Score]
    K --> L[Detection Result]
    L --> M([JSON Response])

    style A fill:#00c6ff,color:#000
    style B fill:#2c5364,color:#fff
    style G fill:#6a11cb,color:#fff
    style I fill:#6a11cb,color:#fff
    style M fill:#00c6ff,color:#000
```

### 🔄 Detection Workflow

1. User uploads an image, video, or supported media file.
2. FastAPI receives and validates the request.
3. The backend identifies the media type.
4. The appropriate detection pipeline processes the input.
5. Pretrained models generate prediction scores.
6. The backend processes the scores and generates a result.
7. The result is returned through the API.

---

## 🧠 Detection Technologies

### 1. Image Detection – Smaug AI Image Detector

DeepShield uses the **Smaug-AI-Image-Detector** pretrained model developed by Abacus.AI.

Model: [abacusai/Smaug-AI-Image-Detector](https://huggingface.co/abacusai/Smaug-AI-Image-Detector)

The model is used to estimate the probability that an image is AI-generated.

**Implementation highlights:**

- Pretrained model integration.
- Image preprocessing and inference.
- AI probability score generation.
- Threshold-based prediction.
- Testing against real and AI-generated images.

**Model loading example:**

```python
import sys

from huggingface_hub import snapshot_download

model_path = snapshot_download(
    "abacusai/Smaug-AI-Image-Detector"
)

sys.path.insert(0, model_path)

from smaug_image_detect import SmaugImageDetect

detector = SmaugImageDetect.from_pretrained(
    "abacusai/Smaug-AI-Image-Detector"
)

score = detector("photo.jpg")

print("AI probability:", score)
```

The model is downloaded separately rather than committed to the Git repository because of its large size.

### 2. Video Detection – MARS + Smaug

DeepShield includes an experimental video analysis pipeline.

The implementation extracts video frames and analyzes them to estimate whether the video contains AI-generated visual content.

**Processing pipeline:**

```mermaid
flowchart TD
    A[Upload Video] --> B[Video Processing]
    B --> C[Extract Frames]
    C --> D[Select Sample Frames]
    D --> E[Smaug Frame Analysis]
    D --> F[MARS Video Analysis]
    E --> G[Combine Detection Results]
    F --> G
    G --> H[Average / Median Score]
    H --> I[Final Video Prediction]
```

**Current implementation highlights:**

- Video processing using PyAV.
- Extraction of sampled video frames.
- Frame-level Smaug detection.
- Experimental MARS video analysis.
- Probability aggregation.
- Final video-level prediction.

The current combined video pipeline has been tested using multiple video samples.

Note: Video-level predictions are experimental and should not be interpreted as definitive proof of manipulation.

### 3. Audio Detection – Future Integration

Audio detection is planned as an additional modality.

Potential capabilities include:

- Synthetic speech identification.
- AI voice-cloning detection.
- Audio feature extraction.
- Speech authenticity analysis.

The audio detection model and pipeline are not yet finalized.

---

## 🛠️ Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core programming |
| FastAPI | Backend framework |
| PyTorch | Deep learning inference |
| Smaug | AI-generated image detection |
| MARS | Experimental video detection |
| OpenCV | Computer vision and image processing |
| PyAV | Video frame extraction |
| Hugging Face | Pretrained model distribution |
| Uvicorn | ASGI server |
| Git & GitHub | Version control |

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10 or newer.
- Git.
- Internet connection for initial model download.

## 🖥️ Application Screenshots

<div align="center">

<table>
<tr>
<td align="center" width="33%">
<img src="docs/images/dashboard.png" width="100%" alt="Dashboard"/>
<b>🏠 Main Dashboard</b>
</td>
<td align="center" width="33%">
<img src="docs/images/image-result.png" width="100%" alt="Image Detection"/>
<b>🖼️ Image Detection</b>
</td>
<td align="center" width="33%">
<img src="docs/images/video-result.png" width="100%" alt="Video Detection"/>
<b>🎬 Video Detection</b>
</td>
</tr>
</table>

</div>
