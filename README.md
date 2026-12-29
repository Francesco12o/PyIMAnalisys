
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

<div align="center">

<img src="https://media.giphy.com/media/L1R1tvI9svkIWwpVYr/giphy.gif" width="500" alt="Animated technology visual"/>

</div>

## ❓ About

**PyIMAnalisys** is a lightweight Python-based image analysis toolkit that combines a Flask web interface that is slop-coded by AI cuz i was lazybones, OpenCV image processing and locally hosted Vision Language Models through an Ollama Server.

It provides a convenient environment (The Web SLOP i was talking) for uploading images, managing files, previewing visual content and generating local model image questions using customizable prompts, Tracking object, and humans using CLI (Not live tho), and in 0.2.0, where i provided, a not so good live Interface, totally slop coded again.

Instead of relying on external cloud AI services, PyIMAnalisys can use a locally running Ollama instance with a compatible vision-language model, same for hand-tracking, face-tracking, object tracking and more,it uses YOLO, and MediaPipe (from Google).

The goal is simple:

> Make local model image analysis accessible through a light-medium, self-hosted Python toolkit that runs on your CLI.

When i was  coding this app (i did only some of the python coding, while AI did the whole Job):
> it was a simple vision.py that kept failing over and Over , while ONE single image succeeded, and it was only object tracking
> But thanks to ME BEING AN NERD  i did all that bugfixing and developed more tools, using GPT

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

PyIMAnalisys is designed around a deliberately small dependency stack.

### Required components

- Python 3.x
- Flask
- OpenCV
- Ollama
- A compatible Vision Language Model

### Dependency philosophy

No "Never asked for" complicated frontend stack is used or required.

No React, Vue (Fue), Angular or Node.js runtime is needed for the core application.

The backend is Python-based, and the interface runs directly in CLI or web.

## ⚙️ Installation

### 1. Clone the repository

```bash
git clone https://github.com/Francesco12o/PyIMAnalisys.git
cd PyIMAnalisys
```

### 2. Install Python dependencies

```bash
python3 -m pip install Flask opencv-python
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
│
├── upload.py
│
├── templates/
│   └── index.html
│
├── uploads/
│   └── ...
│
├── descriptions/
│   └── ...
│
└── README.md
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
