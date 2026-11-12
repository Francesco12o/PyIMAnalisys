#!/usr/bin/env python3

"""
ImgDescript v0.2.1
Ollama Vision Language Model Image Description Engine

Part of ImgAnalisys
"""

import argparse
import base64
import json
import sys
import time
import urllib.request
import urllib.error

from pathlib import Path


VERSION = "0.2.1"

DEFAULT_HOST = "http://localhost:11434"
DEFAULT_OUTPUT = "descriptions"
DEFAULT_TIMEOUT = 600

SUPPORTED_FORMATS = {
    ".jpg",
    ".jpeg",
    ".png"
}

DEFAULT_PROMPT = """
Analyze this image and describe it in detail.

Include:
- Main subjects and objects
- Colors and textures
- Environment and background
- Spatial arrangement
- Lighting and shadows
- Visible text
- Important visual details

Do not invent details.
Only describe what is actually visible.
"""


class Terminal:

    CYAN = "\033[96m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    RED = "\033[91m"
    RESET = "\033[0m"

    @classmethod
    def info(cls, message):
        print(f"{cls.CYAN}[INFO]{cls.RESET} {message}")

    @classmethod
    def success(cls, message):
        print(f"{cls.GREEN}[OK]{cls.RESET} {message}")

    @classmethod
    def warning(cls, message):
        print(f"{cls.YELLOW}[WARNING]{cls.RESET} {message}")

    @classmethod
    def error(cls, message):
        print(f"{cls.RED}[ERROR]{cls.RESET} {message}")


class OllamaClient:

    def __init__(self, host, timeout):

        self.host = host.rstrip("/")
        self.timeout = timeout

    def request(self, endpoint, payload=None):

        data = None

        headers = {}

        if payload is not None:

            data = json.dumps(payload).encode("utf-8")

            headers["Content-Type"] = "application/json"

        request = urllib.request.Request(
            self.host + endpoint,
            data=data,
            headers=headers
        )

        with urllib.request.urlopen(
            request,
            timeout=self.timeout
        ) as response:

            return json.loads(response.read())

    def connect(self):

        return self.request("/api/tags")

    def get_models(self):

        result = self.connect()

        return [
            model["name"]
            for model in result.get("models", [])
        ]

    def describe(self, image_path, model, prompt):

        image_data = base64.b64encode(
            image_path.read_bytes()
        ).decode("ascii")

        payload = {

            "model": model,

            "messages": [
                {
                    "role": "user",
                    "content": prompt,
                    "images": [image_data]
                }
            ],

            "stream": False
        }

        result = self.request(
            "/api/chat",
            payload
        )

        return result.get(
            "message", {}
        ).get(
            "content", ""
        ).strip()


class ModelSelector:

    @staticmethod
    def choose(models):

        if not models:

            raise RuntimeError(
                "No Ollama models are installed."
            )

        print()
        print("=" * 60)
        print("             AVAILABLE OLLAMA MODELS")
        print("=" * 60)

        for index, model in enumerate(models, 1):

            print(f" [{index}] {model}")

        print("=" * 60)

        while True:

            try:

                choice = input(
                    "Select model number: "
                ).strip()

                if choice.lower() in ("q", "quit", "exit"):

                    return None

                index = int(choice)

                if 1 <= index <= len(models):

                    selected = models[index - 1]

                    Terminal.success(
                        f"Selected: {selected}"
                    )

                    return selected

            except ValueError:
                pass

            print("Invalid selection. Try again.")


class DescriptionEngine:

    def __init__(
        self,
        client,
        model,
        output_dir
    ):

        self.client = client
        self.model = model

        self.output_dir = Path(output_dir)

        self.output_dir.mkdir(
            parents=True,
            exist_ok=True
        )

    def save_txt(
        self,
        image_path,
        description,
        elapsed
    ):

        destination = (
            self.output_dir /
            f"{image_path.stem}.txt"
        )

        with destination.open(
            "w",
            encoding="utf-8"
        ) as file:

            file.write(
                "ImgDescript - AI Image Description\n"
            )

            file.write("=" * 60 + "\n\n")

            file.write(
                f"Image: {image_path.name}\n"
            )

            file.write(
                f"Model: {self.model}\n"
            )

            file.write(
                f"Date: {time.strftime('%Y-%m-%d %H:%M:%S')}\n"
            )

            file.write(
                f"Processing time: {elapsed:.2f} seconds\n"
            )

            file.write("\n" + "=" * 60 + "\n\n")

            file.write(description)

            file.write("\n")

        return destination

    def process(self, image_path, prompt):

        image_path = Path(image_path)

        if not image_path.is_file():

            Terminal.error(
                f"Image not found: {image_path}"
            )

            return False

        if image_path.suffix.lower() not in SUPPORTED_FORMATS:

            Terminal.error(
                f"Unsupported format: {image_path.suffix}"
            )

            return False

        Terminal.info(
            f"Image: {image_path}"
        )

        Terminal.info(
            f"Model: {self.model}"
        )

        Terminal.info(
            "Sending image to Ollama..."
        )

        start = time.time()

        try:

            description = self.client.describe(
                image_path,
                self.model,
                prompt
            )

            elapsed = time.time() - start

            if not description:

                raise RuntimeError(
                    "The model returned an empty description."
                )

            print()
            print("=" * 60)
            print("                 AI DESCRIPTION")
            print("=" * 60)
            print()
            print(description)
            print()
            print("=" * 60)

            destination = self.save_txt(
                image_path,
                description,
                elapsed
            )

            Terminal.success(
                f"TXT saved: {destination}"
            )

            Terminal.info(
                f"Processing time: {elapsed:.2f}s"
            )

            return True

        except urllib.error.HTTPError as error:

            Terminal.error(
                f"Ollama HTTP error: {error.code}"
            )

            try:
                details = error.read().decode(
                    "utf-8",
                    errors="replace"
                )

                if details:
                    print(details)

            except Exception:
                pass

            return False

        except Exception as error:

            Terminal.error(str(error))

            return False

    def batch(self, directory, prompt):

        directory = Path(directory)

        if not directory.is_dir():

            Terminal.error(
                f"Directory not found: {directory}"
            )

            return 1

        images = sorted(
            path for path in directory.iterdir()
            if path.is_file()
            and path.suffix.lower() in SUPPORTED_FORMATS
        )

        if not images:

            Terminal.warning(
                "No supported images found."
            )

            return 1

        successful = 0
        failed = 0

        print()

        Terminal.info(
            f"Found {len(images)} images."
        )

        for index, image in enumerate(images, 1):

            print()
            print(
                f"[{index}/{len(images)}] {image.name}"
            )

            if self.process(image, prompt):

                successful += 1

            else:

                failed += 1

        print()
        print("=" * 60)
        print("                  BATCH REPORT")
        print("=" * 60)

        Terminal.success(
            f"Successful: {successful}"
        )

        Terminal.warning(
            f"Failed: {failed}"
        )

        Terminal.info(
            f"Output: {self.output_dir}"
        )

        return 0 if failed == 0 else 1


def build_parser():

    parser = argparse.ArgumentParser(
        prog="imgdescript",
        description="Ollama AI Image Description Engine"
    )

    parser.add_argument(
        "image",
        nargs="?",
        help="Image to describe"
    )

    parser.add_argument(
        "--batch",
        metavar="DIRECTORY",
        help="Describe all images in a directory"
    )

    parser.add_argument(
        "-p",
        "--prompt",
        metavar="PROMPT",
        help="Custom AI image description prompt"
    )

    parser.add_argument(
        "--model",
        help="Select an installed Ollama model"
    )

    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List installed Ollama models"
    )

    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help="Ollama server URL"
    )

    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT,
        help="TXT output directory"
    )

    parser.add_argument(
        "--timeout",
        type=int,
        default=DEFAULT_TIMEOUT,
        help="Request timeout in seconds"
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"ImgDescript {VERSION}"
    )

    return parser


def main():

    parser = build_parser()

    args = parser.parse_args()

    if args.timeout <= 0:

        parser.error("--timeout must be greater than zero")

    if not (
        args.image
        or args.batch
        or args.list_models
    ):

        parser.print_help()

        return 0

    print("=" * 60)
    print("                    ImgDescript")
    print("          Ollama AI Image Description Engine")
    print(f"                    Version {VERSION}")
    print("=" * 60)

    client = OllamaClient(
        args.host,
        args.timeout
    )

    Terminal.info(
        f"Connecting to Ollama: {args.host}"
    )

    try:

        models = client.get_models()

        Terminal.success(
            "Connected to Ollama server."
        )

    except Exception as error:

        Terminal.error(
            f"Connection failed: {error}"
        )

        return 1

    if args.list_models:

        print()
        print("Installed Ollama models:")

        for model in models:

            print(f"  - {model}")

        return 0

    if not models:

        Terminal.error(
            "No installed Ollama models found."
        )

        return 1

    if args.model:

        if args.model not in models:

            Terminal.error(
                f"Model not found: {args.model}"
            )

            Terminal.info(
                "Use --list-models to inspect installed models."
            )

            return 1

        selected_model = args.model

    else:

        selected_model = ModelSelector.choose(
            models
        )

        if selected_model is None:

            Terminal.warning(
                "Model selection cancelled."
            )

            return 0

    engine = DescriptionEngine(
        client,
        selected_model,
        args.output
    )

    prompt = args.prompt or DEFAULT_PROMPT

    Terminal.info(
        "Description prompt ready."
    )

    if args.batch:

        return engine.batch(
            args.batch,
            prompt
        )

    if args.image:

        return 0 if engine.process(
            args.image,
            prompt
        ) else 1

    return 0


if __name__ == "__main__":

    sys.exit(main())
