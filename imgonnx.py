#!/usr/bin/env python3
"""
PyIMAnalisys - Interactive Image ONNX Loader
Version: 0.1.0

Features:
    - Single ONNX model loading
    - Multi-component ONNX model loading
    - OpenCV DNN inference backend
    - Architecture-specific adapter support
    - Pillow image processing
    - NumPy tensor support
    - SSH-compatible terminal image preview
    - Random PNG filenames
    - Interactive and command-line modes
"""

import argparse
import importlib.util
import secrets
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


VERSION = "0.1.0"

DEFAULT_WIDTH = 512
DEFAULT_HEIGHT = 512
DEFAULT_STEPS = 20

TERMINAL_WIDTH = 64
TERMINAL_HEIGHT = 32


# =========================================================
# Terminal interface
# =========================================================

def banner():
    print("\n#######################")
    print("Interactive Image ONNX Loading")
    print("#######################\n")


def info(message):
    print(f"[INFO] {message}")


def warn(message):
    print(f"[WARNING] {message}")


def error(message):
    print(f"[ERROR] {message}", file=sys.stderr)


def ask(message, default=None):
    if default is None:
        return input(message).strip()

    return input(f"{message} [{default}]: ").strip() or default


def ask_yes_no(message, default="n"):
    while True:
        value = ask(message, default).lower()

        if value in ("y", "yes"):
            return True

        if value in ("n", "no"):
            return False

        print("Please enter y or n.")


# =========================================================
# Progress bar
# =========================================================

class ProgressBar:

    def __init__(self, width=20):
        self.width = width
        self.last_percent = -1

    def update(self, percent):
        percent = max(0, min(100, int(percent)))

        if percent == self.last_percent:
            return

        self.last_percent = percent

        filled = int(self.width * percent / 100)
        bar = "#" * filled + "-" * (self.width - filled)

        print(
            f"\r[{bar}] {percent:3d}%",
            end="",
            flush=True
        )

        if percent >= 100:
            print()

    def callback(self, percent):
        self.update(percent)


# =========================================================
# Terminal image preview
# =========================================================

def terminal_preview(image):
    """
    Display an image using ANSI true-colour half-blocks.

    Each terminal character represents two vertical pixels.
    """

    if not sys.stdout.isatty():
        warn("Terminal preview unavailable: stdout is not a TTY.")
        return

    image = image.convert("RGB")

    width, height = image.size

    scale = min(
        TERMINAL_WIDTH / width,
        (TERMINAL_HEIGHT * 2) / height,
        1.0
    )

    new_width = max(1, int(width * scale))
    new_height = max(2, int(height * scale))

    image = image.resize(
        (new_width, new_height),
        Image.Resampling.LANCZOS
    )

    pixels = np.asarray(image)

    print("\n")

    for y in range(0, new_height - 1, 2):
        line = []

        for x in range(new_width):
            upper = pixels[y, x]
            lower = pixels[y + 1, x]

            line.append(
                f"\033[38;2;{upper[0]};{upper[1]};{upper[2]}m"
                f"\033[48;2;{lower[0]};{lower[1]};{lower[2]}m"
                "\u2580"
            )

        print("".join(line) + "\033[0m")

    print("\n")


# =========================================================
# ONNX model loading
# =========================================================

def validate_onnx_path(model_path, component_name):
    if not model_path:
        raise ValueError(f"{component_name} path was not supplied.")

    path = Path(model_path).expanduser()

    if not path.exists():
        raise FileNotFoundError(
            f"{component_name} does not exist: {path}"
        )

    if not path.is_file():
        raise ValueError(
            f"{component_name} must be a file: {path}"
        )

    if path.suffix.lower() != ".onnx":
        raise ValueError(
            f"{component_name} must have a .onnx extension."
        )

    return path.resolve()


def load_onnx_component(model_path, component_name):
    path = validate_onnx_path(model_path, component_name)

    info(f"Loading {component_name}: {path}")

    net = cv2.dnn.readNetFromONNX(str(path))

    if net.empty():
        raise RuntimeError(
            f"OpenCV returned an empty network for {component_name}."
        )

    net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
    net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    info(f"{component_name} loaded successfully.")

    return {
        "net": net,
        "path": path
    }


def load_single_model(model_path):
    info("Loading single ONNX model...")

    return {
        "mode": "single",
        "model": load_onnx_component(
            model_path,
            "ONNX model"
        )
    }


def load_separate_models(
    transformer_path,
    text_encoder_path,
    vae_path,
    tokenizer_path,
    safety_path=None
):
    components = {
        "mode": "separate",
        "transformer": None,
        "text_encoder": None,
        "vae_decoder": None,
        "tokenizer": None,
        "safety_model": None
    }

    components["transformer"] = load_onnx_component(
        transformer_path,
        "Transformer"
    )

    components["text_encoder"] = load_onnx_component(
        text_encoder_path,
        "Text Encoder"
    )

    components["vae_decoder"] = load_onnx_component(
        vae_path,
        "VAE Decoder"
    )

    tokenizer = Path(tokenizer_path).expanduser()

    if not tokenizer.exists():
        raise FileNotFoundError(
            f"Tokenizer does not exist: {tokenizer}"
        )

    components["tokenizer"] = tokenizer.resolve()

    info(f"Tokenizer path registered: {tokenizer}")

    if safety_path:
        components["safety_model"] = load_onnx_component(
            safety_path,
            "Safety Model"
        )

    return components


# =========================================================
# Model adapter
# =========================================================

def load_adapter(adapter_path):
    adapter_path = Path(adapter_path).expanduser()

    if not adapter_path.is_file():
        raise FileNotFoundError(
            f"Model adapter not found: {adapter_path}"
        )

    spec = importlib.util.spec_from_file_location(
        "imgonnx_model_adapter",
        adapter_path
    )

    if spec is None or spec.loader is None:
        raise ImportError("Could not load model adapter.")

    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    if not callable(getattr(module, "generate", None)):
        raise AttributeError(
            "Adapter must implement generate()."
        )

    return module


# =========================================================
# Image generation
# =========================================================

def normalize_image(result):
    if isinstance(result, Image.Image):
        return result.convert("RGB")

    if not isinstance(result, np.ndarray):
        raise TypeError(
            "The adapter must return a Pillow Image or NumPy array."
        )

    array = result

    if array.ndim == 4:
        if array.shape[0] != 1:
            raise ValueError(
                "Adapter returned a batch. Return one image at a time."
            )

        array = array[0]

    if array.ndim == 2:
        if array.dtype != np.uint8:
            array = np.clip(array, 0, 255).astype(np.uint8)

        return Image.fromarray(array, mode="L").convert("RGB")

    if array.ndim != 3:
        raise ValueError(
            f"Unsupported image array shape: {array.shape}"
        )

    if array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
        array = np.transpose(array, (1, 2, 0))

    if np.issubdtype(array.dtype, np.floating):
        array = array.astype(np.float32)

        if not np.all(np.isfinite(array)):
            raise ValueError("Image contains NaN or infinite values.")

        if array.min() < 0:
            array = (array + 1.0) / 2.0

        array = np.clip(array, 0.0, 1.0)
        array = (array * 255).round().astype(np.uint8)

    elif array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)

    return Image.fromarray(array).convert("RGB")


def generate_image(
    adapter,
    components,
    prompt,
    width,
    height,
    steps,
    progress
):
    info("Starting image generation...")

    result = adapter.generate(
        components=components,
        prompt=prompt,
        width=width,
        height=height,
        steps=steps,
        progress=progress
    )

    image = normalize_image(result)

    progress(100)

    return image


# =========================================================
# Image saving
# =========================================================

def save_image(image, output_dir):
    output_dir = Path(output_dir).expanduser()
    output_dir.mkdir(parents=True, exist_ok=True)

    while True:
        filename = (
            f"IMG_{secrets.randbelow(10**18):018d}.png"
        )

        output_path = output_dir / filename

        if not output_path.exists():
            break

    image.save(
        output_path,
        format="PNG",
        optimize=True
    )

    return output_path.resolve()


# =========================================================
# Interactive model selection
# =========================================================

def get_single_model_path(args):
    if args.model:
        return args.model

    return ask("ONNX Model Path: ")


def get_separate_paths(args):
    print()

    transformer = args.transformer or ask("Transformer path: ")
    text_encoder = args.text_encoder or ask("Text Encoder path: ")
    vae = args.vae or ask("VAE decoder path: ")
    tokenizer = args.tokenizer or ask("Tokenizer path: ")

    safety = args.safety

    if safety is None:
        safety = ask("Optional Safety Model: ")

    return {
        "transformer": transformer,
        "text_encoder": text_encoder,
        "vae": vae,
        "tokenizer": tokenizer,
        "safety": safety
    }


def select_model(args):
    separate_arguments = any((
        args.transformer,
        args.text_encoder,
        args.vae,
        args.tokenizer,
        args.safety
    ))

    if args.separate or separate_arguments:
        return get_separate_paths(args), "separate"

    if args.model:
        if args.interactive:
            separate = ask_yes_no(
                "Is your Model using separate diff files? [y/n]",
                "n"
            )

            if separate:
                return get_separate_paths(args), "separate"

        return args.model, "single"

    model_path = get_single_model_path(args)

    separate = ask_yes_no(
        "Is your Model using separate diff files? [y/n]",
        "n"
    )

    if separate:
        return get_separate_paths(args), "separate"

    if not model_path:
        raise ValueError(
            "No model path supplied. Select separate component mode "
            "or provide a single ONNX model."
        )

    return model_path, "single"


# =========================================================
# Argument parser
# =========================================================

def parse_arguments():
    parser = argparse.ArgumentParser(
        description="PyIMAnalisys Interactive Image ONNX Loader"
    )

    parser.add_argument(
        "--model",
        help="Single ONNX model path"
    )

    parser.add_argument(
        "--separate",
        action="store_true",
        help="Use separate ONNX components"
    )

    parser.add_argument(
        "--transformer",
        help="Transformer ONNX path"
    )

    parser.add_argument(
        "--text-encoder",
        help="Text encoder ONNX path"
    )

    parser.add_argument(
        "--vae",
        help="VAE decoder ONNX path"
    )

    parser.add_argument(
        "--tokenizer",
        help="Tokenizer file or directory"
    )

    parser.add_argument(
        "--safety",
        help="Optional safety model ONNX path"
    )

    parser.add_argument(
        "--adapter",
        default="imgonnx_adapter.py",
        help="Architecture-specific Python adapter"
    )

    parser.add_argument(
        "--prompt",
        help="Image generation prompt"
    )

    parser.add_argument(
        "--width",
        type=int,
        default=DEFAULT_WIDTH
    )

    parser.add_argument(
        "--height",
        type=int,
        default=DEFAULT_HEIGHT
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_STEPS
    )

    parser.add_argument(
        "--output",
        default="generated",
        help="Output directory"
    )

    parser.add_argument(
        "--no-display",
        action="store_true",
        help="Disable terminal image preview"
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"imgonnx.py {VERSION}"
    )

    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Disable interactive prompts"
    )

    return parser.parse_args()


# =========================================================
# Main
# =========================================================

def main():
    args = parse_arguments()

    banner()

    try:
        if args.width <= 0 or args.height <= 0:
            raise ValueError(
                "Image dimensions must be positive."
            )

        if args.steps <= 0:
            raise ValueError(
                "Generation steps must be positive."
            )

        args.interactive = not args.non_interactive

        model_configuration, model_mode = select_model(args)

        if model_mode == "single":
            components = load_single_model(
                model_configuration
            )

        else:
            components = load_separate_models(
                transformer_path=model_configuration["transformer"],
                text_encoder_path=model_configuration["text_encoder"],
                vae_path=model_configuration["vae"],
                tokenizer_path=model_configuration["tokenizer"],
                safety_path=model_configuration["safety"]
            )

        adapter = load_adapter(args.adapter)

        prompt = args.prompt

        if not prompt:
            if args.non_interactive:
                raise ValueError(
                    "--prompt is required in non-interactive mode."
                )

            prompt = input("\nImage Prompt: ").strip()

        if not prompt:
            raise ValueError("Image prompt cannot be empty.")

        print()
        print(f"Prompt: {prompt}")
        print("\nGenerating...")

        progress = ProgressBar()

        image = generate_image(
            adapter=adapter,
            components=components,
            prompt=prompt,
            width=args.width,
            height=args.height,
            steps=args.steps,
            progress=progress.callback
        )

        if not args.no_display:
            terminal_preview(image)

        output_path = save_image(
            image,
            args.output
        )

        print(f"\nSaved as: {output_path}")

        return 0

    except KeyboardInterrupt:
        print("\n\nGeneration interrupted.")
        return 130

    except Exception as exc:
        error(str(exc))
        return 1


if __name__ == "__main__":
    sys.exit(main())
