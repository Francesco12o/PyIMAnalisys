#!/usr/bin/env python3

"""
ImgImport - AI Upload Server
Version: 0.2.0

Features:
- Multiple file uploads
- File listing, downloading and deletion
- Ollama integration
- Moondream image descriptions
- Custom AI prompts
- Automatic TXT description reports
"""

import os
import uuid
import json
import base64
import argparse
import secrets
import urllib.request
import urllib.error
from functools import wraps

from pathlib import Path
from datetime import datetime

from flask import Flask, request, jsonify, render_template, send_from_directory, abort

from werkzeug.utils import secure_filename
from PIL import Image


VERSION = "0.2.0"

BASE_DIR = Path(__file__).resolve().parent
UPLOAD_DIR = BASE_DIR / "uploads"
DESCRIPTION_DIR = BASE_DIR / "descriptions"

OLLAMA_HOST = "http://localhost:11434"
DEFAULT_MODEL = "moondream"

DEFAULT_PROMPT = (
    "Describe this image in detail. Identify the visible objects, "
    "their colors, the environment, background, composition and lighting."
)

MAX_UPLOAD_SIZE = 1024
API_TOKEN = os.environ.get("PYIMAN_API_TOKEN") or secrets.token_urlsafe(32)
ALLOWED_IMAGE_TYPES = {
    ".jpg": "JPEG",
    ".jpeg": "JPEG",
    ".png": "PNG",
}

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
DESCRIPTION_DIR.mkdir(parents=True, exist_ok=True)

app = Flask(__name__)

app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD_SIZE * 1024 * 1024


def require_api_token(view):
    @wraps(view)
    def protected(*args, **kwargs):
        supplied = request.headers.get("X-API-Key", "")
        authorization = request.headers.get("Authorization", "")
        if authorization.lower().startswith("bearer "):
            supplied = authorization[7:].strip()
        if not secrets.compare_digest(supplied, API_TOKEN):
            return jsonify({"success": False, "error": "Unauthorized"}), 401
        return view(*args, **kwargs)

    return protected


# ==================================================
# TERMINAL
# ==================================================


class Terminal:
    BLUE = "\033[94m"
    GREEN = "\033[92m"
    RED = "\033[91m"
    YELLOW = "\033[93m"
    RESET = "\033[0m"

    @staticmethod
    def info(message):
        print(f"{Terminal.BLUE}[INFO]{Terminal.RESET} {message}")

    @staticmethod
    def success(message):
        print(f"{Terminal.GREEN}[OK]{Terminal.RESET} {message}")

    @staticmethod
    def warning(message):
        print(f"{Terminal.YELLOW}[WARNING]{Terminal.RESET} {message}")

    @staticmethod
    def error(message):
        print(f"{Terminal.RED}[ERROR]{Terminal.RESET} {message}")


# ==================================================
# FILE MANAGER
# ==================================================


class FileManager:
    @staticmethod
    def get_files():

        files = []

        for path in UPLOAD_DIR.iterdir():
            if not path.is_file():
                continue

            stat = path.stat()

            files.append(
                {
                    "name": path.name,
                    "size": stat.st_size,
                    "modified": datetime.fromtimestamp(stat.st_mtime).isoformat(),
                    "extension": path.suffix.lower(),
                }
            )

        return sorted(files, key=lambda item: item["modified"], reverse=True)

    @staticmethod
    def get_path(filename):

        safe_name = secure_filename(filename)

        if not safe_name or safe_name != filename:
            return None

        target = UPLOAD_DIR / safe_name

        if not target.is_file():
            return None

        return target

    @staticmethod
    def save_file(file):

        original_name = secure_filename(file.filename)

        if not original_name:
            raise ValueError("Invalid filename")

        extension = Path(original_name).suffix.lower()
        if extension not in ALLOWED_IMAGE_TYPES:
            raise ValueError("Only JPG, JPEG and PNG files are accepted")

        unique_name = f"{uuid.uuid4().hex[:12]}_{original_name}"

        destination = UPLOAD_DIR / unique_name

        file.save(destination)

        try:
            with Image.open(destination) as image:
                image.verify()
            with Image.open(destination) as image:
                if image.format not in (ALLOWED_IMAGE_TYPES[extension],):
                    raise ValueError("File content does not match its image extension")
        except Exception:
            destination.unlink(missing_ok=True)
            raise ValueError("Invalid or corrupted image file")

        return {
            "original_name": original_name,
            "stored_name": unique_name,
            "size": destination.stat().st_size,
        }

    @staticmethod
    def delete_file(filename):

        target = FileManager.get_path(filename)

        if target is None:
            return False

        target.unlink()

        return True


# ==================================================
# OLLAMA CLIENT
# ==================================================


class OllamaClient:
    def __init__(self, host=OLLAMA_HOST):

        self.host = host.rstrip("/")

    def request(self, endpoint, payload=None, timeout=600):

        url = self.host + endpoint

        data = None

        headers = {}

        if payload is not None:
            data = json.dumps(payload).encode("utf-8")

            headers["Content-Type"] = "application/json"

        req = urllib.request.Request(url, data=data, headers=headers)

        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def get_models(self):

        result = self.request("/api/tags")

        return [model["name"] for model in result.get("models", [])]

    def is_online(self):

        try:
            self.request("/api/tags", timeout=5)

            return True

        except Exception:
            return False

    def describe(self, image_path, prompt, model):

        with open(image_path, "rb") as image_file:
            image_data = base64.b64encode(image_file.read()).decode("ascii")

        payload = {
            "model": model,
            "stream": False,
            "messages": [{"role": "user", "content": prompt, "images": [image_data]}],
        }

        result = self.request("/api/chat", payload, timeout=600)

        message = result.get("message", {})

        description = message.get("content", "").strip()

        if not description:
            raise RuntimeError("Ollama returned an empty description")

        return description


# ==================================================
# DESCRIPTION MANAGER
# ==================================================


class DescriptionManager:
    @staticmethod
    def save(filename, model, prompt, description):

        report_name = filename + ".txt"

        report_path = DESCRIPTION_DIR / report_name

        content = f"""============================================================
                    ImgImport AI DESCRIPTION
============================================================

Image: {filename}
Model: {model}
Date: {datetime.now().isoformat()}

PROMPT
------------------------------------------------------------

{prompt}

DESCRIPTION
------------------------------------------------------------

{description}

============================================================
Generated by ImgImport {VERSION}
============================================================
"""

        report_path.write_text(content, encoding="utf-8")

        return report_path


# ==================================================
# FLASK ROUTES
# ==================================================


@app.route("/")
def index():

    return render_template("index.html", api_token=API_TOKEN)


@app.route("/api/status")
@require_api_token
def status():

    client = OllamaClient()

    return jsonify(
        {
            "name": "ImgImport",
            "version": VERSION,
            "status": "online",
            "ollama": client.is_online(),
            "upload_count": len(FileManager.get_files()),
        }
    )


@app.route("/api/models")
@require_api_token
def models():

    try:
        client = OllamaClient()

        available_models = client.get_models()

        return jsonify({"success": True, "models": available_models})

    except Exception as error:
        return jsonify({"success": False, "error": str(error)}), 503


# ==================================================
# UPLOAD
# ==================================================


@app.route("/api/upload", methods=["POST"])
@require_api_token
def upload():

    if "files" not in request.files:
        return jsonify({"success": False, "error": "No files supplied"}), 400

    uploaded_files = request.files.getlist("files")

    results = []
    errors = []

    for file in uploaded_files:
        if not file or not file.filename:
            errors.append("Empty filename")
            continue

        try:
            result = FileManager.save_file(file)

            results.append(result)

            Terminal.success(f"Uploaded: {result['stored_name']}")

        except Exception as error:
            errors.append(str(error))

    return jsonify(
        {
            "success": len(results) > 0,
            "uploaded": results,
            "errors": errors,
            "count": len(results),
        }
    ), 200 if results else 400


# ==================================================
# FILE MANAGEMENT
# ==================================================


@app.route("/api/files")
@require_api_token
def list_files():

    files = FileManager.get_files()

    return jsonify({"success": True, "count": len(files), "files": files})


@app.route("/api/download/<path:filename>")
@require_api_token
def download_file(filename):

    target = FileManager.get_path(filename)

    if target is None:
        abort(404)

    return send_from_directory(UPLOAD_DIR, target.name, as_attachment=True)


@app.route("/api/preview/<path:filename>")
@require_api_token
def preview_file(filename):

    target = FileManager.get_path(filename)

    if target is None:
        abort(404)

    return send_from_directory(UPLOAD_DIR, target.name, as_attachment=False)


@app.route("/api/delete/<path:filename>", methods=["DELETE"])
@require_api_token
def delete_file(filename):

    deleted = FileManager.delete_file(filename)

    if not deleted:
        return jsonify({"success": False, "error": "File not found"}), 404

    Terminal.success(f"Deleted: {filename}")

    return jsonify({"success": True, "message": "File deleted"})


# ==================================================
# AI IMAGE DESCRIPTION
# ==================================================


@app.route("/api/describe", methods=["POST"])
@require_api_token
def describe_image():

    data = request.get_json(silent=True) or {}

    filename = data.get("filename", "").strip()

    prompt = data.get("prompt", DEFAULT_PROMPT).strip()

    model = data.get("model", DEFAULT_MODEL).strip()

    if not filename:
        return jsonify({"success": False, "error": "No image selected"}), 400

    if not prompt:
        return jsonify({"success": False, "error": "Prompt cannot be empty"}), 400

    if not model:
        return jsonify({"success": False, "error": "Model cannot be empty"}), 400

    target = FileManager.get_path(filename)

    if target is None:
        return jsonify({"success": False, "error": "Image not found"}), 404

    allowed_images = {".jpg", ".jpeg", ".png"}

    if target.suffix.lower() not in allowed_images:
        return jsonify(
            {
                "success": False,
                "error": "Moondream description supports JPG, JPEG and PNG",
            }
        ), 415

    Terminal.info(f"Sending {filename} to {model}")

    Terminal.info(f"Prompt: {prompt}")

    started = datetime.now()

    try:
        client = OllamaClient()

        description = client.describe(target, prompt, model)

        elapsed = (datetime.now() - started).total_seconds()

        report = DescriptionManager.save(filename, model, prompt, description)

        Terminal.success(f"AI description generated for {filename}")

        Terminal.info(f"Processing time: {elapsed:.2f}s")

        return jsonify(
            {
                "success": True,
                "filename": filename,
                "model": model,
                "prompt": prompt,
                "description": description,
                "processing_time": elapsed,
                "report": report.name,
            }
        )

    except urllib.error.URLError as error:
        Terminal.error(str(error))

        return jsonify(
            {
                "success": False,
                "error": "Cannot connect to Ollama. Check that Ollama is running.",
            }
        ), 503

    except Exception as error:
        Terminal.error(str(error))

        return jsonify({"success": False, "error": str(error)}), 500


# ==================================================
# DESCRIPTION REPORTS
# ==================================================


@app.route("/api/descriptions")
@require_api_token
def list_descriptions():

    reports = []

    for path in DESCRIPTION_DIR.glob("*.txt"):
        reports.append({"name": path.name, "size": path.stat().st_size})

    return jsonify(
        {
            "success": True,
            "count": len(reports),
            "reports": sorted(reports, key=lambda item: item["name"]),
        }
    )


@app.route("/api/descriptions/<path:filename>")
@require_api_token
def get_description(filename):

    safe_name = secure_filename(filename)

    if not safe_name or safe_name != filename:
        abort(404)

    target = DESCRIPTION_DIR / safe_name

    if not target.is_file():
        abort(404)

    return send_from_directory(DESCRIPTION_DIR, safe_name, as_attachment=True)


# ==================================================
# ERROR HANDLERS
# ==================================================


@app.errorhandler(413)
def file_too_large(error):

    return jsonify({"success": False, "error": "Upload exceeds the maximum allowed size"}), 413


@app.errorhandler(404)
def not_found(error):

    return jsonify({"success": False, "error": "Resource not found"}), 404


# ==================================================
# MAIN
# ==================================================


def main():
    global OLLAMA_HOST

    parser = argparse.ArgumentParser(description="ImgImport AI Upload Server")

    parser.add_argument("--host", default=os.environ.get("PYIMAN_HOST", "127.0.0.1"))

    parser.add_argument("--port", type=int, default=5000)

    parser.add_argument("--max-size", type=int, default=MAX_UPLOAD_SIZE)

    parser.add_argument("--ollama-host", default=OLLAMA_HOST)

    parser.add_argument("--version", action="version", version=f"ImgImport {VERSION}")

    args = parser.parse_args()

    if args.max_size < 1:
        parser.error("--max-size must be at least 1 MB")

    app.config["MAX_CONTENT_LENGTH"] = args.max_size * 1024 * 1024

    OLLAMA_HOST = args.ollama_host.rstrip("/")

    print("=" * 60)
    print("                    ImgImport")
    print("               AI Upload Server")
    print("=" * 60)

    Terminal.info(f"Version: {VERSION}")
    Terminal.info(f"Host: {args.host}")
    Terminal.info(f"Port: {args.port}")
    Terminal.info(f"Maximum upload: {args.max_size} MB")
    Terminal.info(f"Ollama: {OLLAMA_HOST}")
    Terminal.info(f"Storage: {UPLOAD_DIR}")
    Terminal.info(f"Descriptions: {DESCRIPTION_DIR}")
    Terminal.info(
        f"API: set PYIMAN_API_TOKEN to a persistent secret or use this generated token: {API_TOKEN}"
    )

    if OllamaClient().is_online():
        Terminal.success("Ollama connection established")
    else:
        Terminal.warning("Ollama is currently offline")

    Terminal.success("ImgImport initialized")

    print("=" * 60)

    try:
        from waitress import serve
    except ImportError:
        app.run(host=args.host, port=args.port, debug=False, threaded=True)
        return

    serve(app, host=args.host, port=args.port, threads=32)


if __name__ == "__main__":
    main()
