
<div align="center">

<img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=800&size=38&pause=1000&color=38BDF8&center=true&vCenter=true&width=750&height=75&lines=PyIMAnalisys;Local+AI+Image+Analysis;Python+%2B+OpenCV+%2B+Ollama" alt="PyIMAnalisys animated title" />

### A light (if used withount optional installs), locally hosted AI image analysis workstation.

<p>
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python"/>
  <img src="https://img.shields.io/badge/Flask-Backend-000000?style=for-the-badge&logo=flask&logoColor=white" alt="Flask"/>
  <img src="https://img.shields.io/badge/OpenCV-Image%20Processing-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white" alt="OpenCV"/>
  <img src="https://img.shields.io/badge/Ollama-Local%20AI-FFFFFF?style=for-the-badge&logo=ollama&logoColor=black" alt="Ollama"/>
</p>

<p>
  <img src="https://img.shields.io/badge/AI-Vision-8B5CF6?style=flat-square" />
  <img src="https://img.shields.io/badge/Execution-Local-22C55E?style=flat-square" />
  <img src="https://img.shields.io/badge/Interface-Web-38BDF8?style=flat-square" />
  <img src="https://img.shields.io/badge/Architecture-Lightweight-F59E0B?style=flat-square" />
</p>

<br/>

**You can: Analyze images. Track Objects. Generate Descriptions :).**

Powered by Python, OpenCV, Flask and Ollama, and, more!.

</div>

---

## ❓ About

**PyIMAnalisys** is a local-first image analysis toolkit built with Python.
It combines a Flask browser interface, OpenCV processing, ONNX detection
models, MediaPipe hand tracking, YOLO object detection, and Ollama vision
language models.

The project can upload and manage images, generate descriptions from custom
prompts, scan QR codes and ASL content, process videos, and run live webcam
analysis. All core analysis can run on the local machine without a cloud API.

## 🚀 Features

| Feature | Description |
|---|---|
| 📤 Image Upload | Upload images through a browser interface |
| 🗂️ File Manager | Browse and manage uploaded files |
| 🖼️ Image Preview | Preview selected images |
| 💾 Local AI Model Vision | Analyze images using compatible VLMs |
| 💬 Custom Prompts | Ask the AI specific questions about images |
| ⚡ Local Inference | Use Ollama Or Other Service for locally hosted AI inference |
| 🔄 Model Selection | Specify the vision model used for analysis |
| 🐍 Python Backend | Flask-based application architecture |
| 🎨 Web Interface | Browser-based dashboard |

## ❓ How It Works

<div align="center">

```mermaid
flowchart TD
    A["User"] --> B["PyIMAnalisys Web Interface"]
    B --> C["Flask Backend"]
    C --> D["Image Upload"]
    D --> E["Image Storage"]
    E --> F["OpenCV Processing"]
    F --> G["Local Service API"]
    G --> H["Vision Language Model"]
    H --> I["AI Description"]
    I --> B
```

</div>

### Processing pipeline

1. **Upload:** Select an image from your device.
2. **Storage:** Flask receives and stores the uploaded file.
3. **Selection:** Choose an image from the file manager.
4. **Processing:** OpenCV is available for image processing.
5. **Inference:** Ollama sends the image and prompt to a compatible VLM.
6. **Output:** The generated description is displayed in the dashboard.

## 🛠️ Technology Stack

<div align="center">

| Technology | Role |
|:---:|---|
| <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/python/python-original.svg" width="35"/> **Python 3.x** | Main application language |
| <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/flask/flask-original.svg" width="35"/> **Flask** | HTTP server and backend |
| <img src="https://cdn.jsdelivr.net/gh/devicons/devicon/icons/opencv/opencv-original.svg" width="35"/> **OpenCV** | Image processing |
| **Ollama** | Local AI inference |
| **Vision Language Models** | Image understanding |

</div>

## 📦 Dependencies

The supported Python dependencies are pinned in `requirements.txt`. Optional
image-generation dependencies are pinned in `optional.txt`.

### Required components

- Python 3.10+
- Flask 3
- OpenCV
- NumPy
- Pillow
- aiohttp
- Waitress
- Ollama for local vision-language descriptions
- A compatible Ollama vision model
- Git LFS for bundled ONNX/PyTorch model assets

### Dependency philosophy

The project does not require a frontend framework or Node.js. The core
interface is plain HTML and JavaScript served by Flask or aiohttp.

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone --recurse-submodules https://github.com/Francesco12o/PyIMAnalisys.git
cd PyIMAnalisys
git lfs install
git lfs pull
```

### 2. Install Python dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Optional PyTorch image-generation dependencies:

```bash
python -m pip install -r optional.txt
```

Verify that model files were downloaded correctly:

```bash
python scripts/check_models.py
```

### 3. Install and configure Ollama

Install Ollama using its official installation instructions:

https://ollama.com/

Make sure Ollama is running.

### 4. Download a compatible vision model

Example:

```bash
ollama pull moondream
```

Other compatible vision-language models can be used if supported by the application's inference implementation.

### 5. Launch PyIMAnalisys

```bash
python3 upload.py
```

Open the application in your browser:

```text
http://localhost:5000
```

The upload server binds to `127.0.0.1` by default and generates a random API
token at startup. The web dashboard uses this token automatically. To keep the
same token across restarts or expose the server only on a trusted network:

```bash
PYIMAN_API_TOKEN="replace-with-a-long-random-secret" \
PYIMAN_HOST="127.0.0.1" \
python3 upload.py --port 5000
```

API clients must send `X-API-Key` or `Authorization: Bearer <token>`.

---

## 👁️ Vision Engine

<div align="center">

<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=23&pause=1200&color=A78BFA&center=true&vCenter=true&width=650&height=50&lines=Give+an+image+a+question.;Let+your+local+VLM+analyze+it.;Generate+descriptions+locally." alt="Vision engine animation"/>

</div>

The Vision Engine is the AI-powered component of PyIMAnalisys.

It connects the application to Ollama and uses a compatible Vision Language Model to interpret uploaded images.

### Example prompts

```text
Describe this image in detail.

Identify every visible object.

Describe the environment and background.

What colors are dominant in this image?

Explain the composition and lighting.

What is happening in this photograph?
```

### Model compatibility

PyIMAnalisys is designed to work with compatible Ollama vision models.

The default configured model is:

```text
moondream
```

The actual supported models depend on the application's image-request implementation and the capabilities of the selected model.

## 🖥️ Application Interface

<div align="center">

### Upload files

Upload images through the browser and manage stored files.

### File manager

Browse uploaded files and select an image for analysis.

### AI Vision Engine

Preview an image, configure your model and prompt, and generate an AI description.

</div>

> Screenshots of the actual application can be added here as the project develops.

## 📁 Project Structure

```text
PyIMAnalisys/
├── upload.py                 Flask image upload, file manager and Ollama API
├── liveimgserver.py          Live webcam server using YuNet, MediaPipe and YOLO
├── vision.py                 EMG container vision and video processing CLI
├── imganalisys.py            General image analysis and OCR CLI
├── imgdescript.py            Ollama image description CLI
├── imgonnx.py                ONNX image model utilities
├── pthimgen.py               PyTorch image generation CLI
├── asl2txt.py                ASL/sign-language transcription CLI
├── qr2txt.py                 QR-code text extraction CLI
├── video.py                  Video processing utilities
├── vsfind.py / vsiencode.py  Portable vision container tools
├── templates/index.html      Flask browser dashboard
├── models/                   Git LFS-tracked ONNX and PyTorch models
├── scripts/check_models.py   Git LFS model asset verification
├── tests/                    Automated Python tests
├── uploads/                  Uploaded image storage
├── descriptions/             Generated text reports
├── requirements.txt          Pinned core dependencies
├── optional.txt              Pinned optional image-generation dependencies
└── .github/workflows/ci.yml  Automated CI
```

| Path | Purpose |
|---|---|
| `upload.py` | Flask backend and application logic |
| `templates/index.html` | Web dashboard and frontend |
| `uploads/` | Uploaded files |
| `descriptions/` | Generated descriptions and related output |
| `README.md` | Project documentation |

## 🔒 Local-First Architecture

PyIMAnalisys is designed to use a local Ollama instance instead of requiring a third-party cloud AI API.

This provides several advantages:

- Local model execution.
- Control over which VLM is used.
- No mandatory cloud AI subscription.
- Control over uploaded image storage.
- Self-hosted application architecture.

**Important:** Local inference does not automatically guarantee complete privacy. Network exposure, storage permissions and application configuration still matter.

## 🎯 Project Goals

- [x] Flask-based web application
- [x] Browser-based file uploads
- [x] File management
- [x] Image preview
- [x] Ollama integration
- [x] Vision model configuration
- [x] Custom AI prompts
- [ ] Further image-processing functionality
- [ ] Expanded VLM compatibility
- [ ] Additional analysis capabilities

## 💡 Why PyIMAnalisys?

Because AI image analysis shouldn't require a huge software stack.

PyIMAnalisys focuses on a simple combination (if not updated to 0.2.1):

<div align="center">

<img src="https://img.shields.io/badge/Python-Application-blue?style=for-the-badge&logo=python"/>
<img src="https://img.shields.io/badge/Flask-Web%20Server-black?style=for-the-badge&logo=flask"/>
<img src="https://img.shields.io/badge/OpenCV-Image%20Tools-purple?style=for-the-badge&logo=opencv"/>
<img src="https://img.shields.io/badge/Ollama-AI%20Inference-white?style=for-the-badge&logo=ollama"/>

### Light dependencies. Local AI. Powerful image analysis.

</div>

---

<div align="center">

<img src="https://readme-typing-svg.demolab.com?font=JetBrains+Mono&weight=700&size=24&pause=1500&color=38BDF8&center=true&vCenter=true&width=600&height=55&lines=PyIMAnalisys;Built+with+Python.;Powered+by+Local+AI." alt="Animated footer"/>

**PyIMAnalisys — Local AI Image Analysis.**

<sub>Built with Python, Flask, OpenCV and Ollama.</sub>

</div>

## Contributors

- [Francesco12o](https://github.com/Francesco12o)
- GitHub Copilot
- ChatGPT
