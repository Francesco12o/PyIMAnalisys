# PyIMAnalisys

PyIMAnalisys is a Python toolkit for image analysis, local vision models, and
video utilities. It includes a browser-based image manager, command-line tools,
and a live webcam analysis server. Image analysis can run locally with OpenCV,
ONNX models, and Ollama.

## Features

- Upload, preview, download, and manage images through a Flask web interface.
- Generate image descriptions with a local Ollama vision-language model.
- Run face, hand, and object detection on webcam frames.
- Analyze images and videos with OpenCV-based tools.
- Extract QR-code text and perform ASL/sign-language workflows.
- Use optional PyTorch-based image-generation tools.

The web interface is plain HTML and JavaScript; it does not require Node.js or
a frontend framework. Some tools require additional model files or system
programs, as noted below.

## Requirements

- Python 3.10 or newer
- Git and Git LFS
- Ollama and a compatible vision model for image descriptions
- Optional: system tools such as FFmpeg, Tesseract, or eSpeak for related CLI
  workflows

Python package versions are pinned in `requirements.txt`. Large model assets
are tracked with Git LFS. Optional image-generation packages are listed in
`optional.txt`.

## Installation

Clone the repository and fetch its model files:

```bash
git clone https://github.com/Francesco12o/PyIMAnalisys.git
cd PyIMAnalisys
git lfs install
git lfs pull
```

Create an environment and install the core dependencies:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

On Windows, activate the environment with `.venv\Scripts\activate`.

Check that model files were downloaded rather than left as Git LFS pointer
files:

```bash
python scripts/check_models.py
```

For optional image generation, install the additional packages:

```bash
python -m pip install -r optional.txt
```

## Run the web application

Install [Ollama](https://ollama.com/) and pull a vision model, for example:

```bash
ollama pull moondream
```

Start the Flask application:

```bash
python upload.py
```

Open <http://127.0.0.1:5000>. The server listens on localhost by default and
creates a random API token at startup; the dashboard uses it automatically.
API clients can provide the token with `X-API-Key` or
`Authorization: Bearer <token>`.

To configure a persistent token and listening address:

```bash
export PYIMAN_API_TOKEN="use-a-long-random-secret"
export PYIMAN_HOST="127.0.0.1"
python upload.py --port 5000
```

Keep the server on localhost unless you have configured a trusted network and
appropriate access controls. Uploaded images are stored under `uploads/`;
generated reports are stored under `descriptions/`.

## Live webcam analysis

With the model assets installed, start the live server:

```bash
python liveimgserver.py
```

Open <http://127.0.0.1:8080>. The live server uses OpenCV DNN models for face,
hand, and object detection. If model loading fails, verify the LFS download
with `python scripts/check_models.py`.

To change the live server address or port, set `LIVEVISION_HOST` or
`LIVEVISION_PORT` before starting it.

## Command-line tools

The repository includes additional scripts for image/video analysis, OCR,
object detection, QR extraction, sign-language workflows, ONNX utilities, and
portable vision containers. Run a script with `--help` for its available
arguments:

```bash
python imganalisys.py --help
python vision.py --help
python qr2txt.py --help
```

Some functions depend on local model files or optional system packages. Use
each tool's help output and startup messages to identify its specific inputs
and requirements.

## Project layout

```text
.
├── upload.py                 Flask web application
├── liveimgserver.py          Live webcam analysis server
├── imganalisys.py            Image analysis CLI
├── imgdescript.py            Ollama image-description CLI
├── imgonnx.py                ONNX image utilities
├── pthimgen.py               Optional PyTorch image generation
├── vision.py                 Image/video vision CLI
├── asl2txt.py                Sign-language transcription utility
├── qr2txt.py                 QR-code extraction utility
├── video.py                  Video utilities
├── vsfind.py, vsiencode.py   Portable vision-container utilities
├── templates/                Flask interface
├── models/                   Git LFS model assets
├── scripts/check_models.py   Model download verification
├── tests/                    Automated tests
├── uploads/                  Uploaded files (local runtime data)
└── descriptions/             Generated reports (local runtime data)
```

## Development

Run the test suite and checks from the repository root:

```bash
python -m unittest discover -s tests -v
python -m compileall -q .
```

GitHub Actions runs formatting, lint, model-asset, compilation, and unit-test
checks on pushes and pull requests.

## License

PyIMAnalisys is distributed under the MIT License. See [LICENSE.md](LICENSE.md).

## Contributors

- [Francesco12o](https://github.com/Francesco12o)
- GitHub Copilot
- ChatGPT
