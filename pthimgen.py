#!/usr/bin/env python3
"""
PyIMAnalisys PTH Image Generator
================================

Version: 2.0.0

A configurable image-generation frontend powered by PyTorch.

Required dependencies:
    torch
    Pillow

Optional dependencies:
    diffusers
    transformers

Supported model sources:
    - Hugging Face model identifiers
    - Local Diffusers model directories
    - Automatically discovered local models

Features:
    - Interactive terminal interface
    - Text prompts
    - Negative prompts
    - Optional class ID
    - Model name selection
    - Model directory selection
    - Local model discovery
    - Model configuration inspection
    - Device detection
    - Precision selection
    - Random and fixed seeds
    - Batch generation
    - PNG output
    - JPEG output
    - Image preview
    - Generation progress
    - Configuration profiles
    - JSON configuration import/export
    - Command-line interface
    - Logging
    - Error reporting
    - Model compatibility checks
    - Output directory management

Important:
    A class ID is not a universal Diffusers argument.
    It is passed only when the selected pipeline exposes
    a compatible class-conditioning argument.

    Arbitrary .pth checkpoints are not automatically
    compatible with Diffusers.
"""

from __future__ import annotations

import argparse
import datetime
import gc
import inspect
import json
import logging
import os
import random
import shutil
import signal
import sys
import textwrap
import time
import traceback
import uuid

from dataclasses import dataclass, asdict, field
from pathlib import Path
from typing import Any, Optional, Callable


# ============================================================
# Version information
# ============================================================

APP_NAME = "PyIMAnalisys PTH Image Generator"
APP_VERSION = "2.0.0"
APP_AUTHOR = "PyIMAnalisys"

APP_DESCRIPTION = (
    "Interactive PyTorch image generation frontend "
    "with optional Diffusers integration."
)

DEFAULT_WIDTH = 512
DEFAULT_HEIGHT = 512
DEFAULT_STEPS = 30
DEFAULT_GUIDANCE = 7.5
DEFAULT_SEED = -1
DEFAULT_OUTPUT = "generated"

DEFAULT_NEGATIVE_PROMPT = (
    "low quality, blurry, distorted, malformed"
)

SUPPORTED_IMAGE_FORMATS = (
    "png",
    "jpg",
    "jpeg",
)

SUPPORTED_MODEL_FILES = (
    "model_index.json",
    "config.json",
)

SUPPORTED_CHECKPOINT_EXTENSIONS = (
    ".pth",
    ".pt",
    ".ckpt",
    ".safetensors",
)

CONFIG_DIRECTORY = Path.home() / ".config" / "pyimgen"
CACHE_DIRECTORY = Path.home() / ".cache" / "pyimgen"

DEFAULT_CONFIG_FILE = CONFIG_DIRECTORY / "config.json"
DEFAULT_LOG_FILE = CONFIG_DIRECTORY / "pyimgen.log"


# ============================================================
# Required dependency imports
# ============================================================

try:
    import torch

except ImportError:
    print("[ERROR] PyTorch is required.")
    print("Install it using: pip install torch")
    sys.exit(1)


try:
    from PIL import Image, ImageOps

except ImportError:
    print("[ERROR] Pillow is required.")
    print("Install it using: pip install Pillow")
    sys.exit(1)


# ============================================================
# General utilities
# ============================================================

def timestamp() -> str:
    return datetime.datetime.now().strftime(
        "%Y-%m-%d %H:%M:%S"
    )


def timestamp_filename() -> str:
    return datetime.datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )


def ensure_directory(path: Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def normalize_path(value: str | Path) -> Path:
    return Path(value).expanduser().resolve()


def is_integer(value: str) -> bool:
    try:
        int(value)
        return True
    except (ValueError, TypeError):
        return False


def is_float(value: str) -> bool:
    try:
        float(value)
        return True
    except (ValueError, TypeError):
        return False


def safe_filename(value: str) -> str:
    invalid = '<>:"/\\|?*'

    for character in invalid:
        value = value.replace(character, "_")

    return value.strip(" .")


def human_size(size: int | float) -> str:
    size = float(size)

    units = (
        "B",
        "KB",
        "MB",
        "GB",
        "TB",
    )

    for unit in units:
        if size < 1024 or unit == units[-1]:
            return f"{size:.2f} {unit}"

        size /= 1024

    return f"{size:.2f} TB"


def human_time(seconds: float) -> str:
    seconds = max(0, int(seconds))

    hours, remainder = divmod(seconds, 3600)
    minutes, seconds = divmod(remainder, 60)

    if hours:
        return f"{hours}h {minutes}m {seconds}s"

    if minutes:
        return f"{minutes}m {seconds}s"

    return f"{seconds}s"


def clear_screen() -> None:
    if not sys.stdout.isatty():
        return

    os.system("cls" if os.name == "nt" else "clear")


def pause() -> None:
    try:
        input("\nPress Enter to continue...")
    except EOFError:
        pass


def ask(
    question: str,
    default: Optional[str] = None,
) -> str:
    if default is None:
        suffix = ""
    else:
        suffix = f" [{default}]"

    try:
        result = input(question + suffix + ": ").strip()
    except EOFError:
        return default or ""

    if not result and default is not None:
        return default

    return result


def ask_yes_no(
    question: str,
    default: bool = False,
) -> bool:
    marker = "Y/n" if default else "y/N"

    answer = ask(f"{question} ({marker})")

    if not answer:
        return default

    return answer.lower() in (
        "y",
        "yes",
        "true",
        "1",
    )


def ask_integer(
    question: str,
    default: int,
    minimum: Optional[int] = None,
    maximum: Optional[int] = None,
) -> int:
    while True:
        value = ask(question, str(default))

        if not is_integer(value):
            print("[ERROR] Enter a valid integer.")
            continue

        number = int(value)

        if minimum is not None and number < minimum:
            print(f"[ERROR] Minimum: {minimum}")
            continue

        if maximum is not None and number > maximum:
            print(f"[ERROR] Maximum: {maximum}")
            continue

        return number


def ask_float(
    question: str,
    default: float,
    minimum: Optional[float] = None,
    maximum: Optional[float] = None,
) -> float:
    while True:
        value = ask(question, str(default))

        if not is_float(value):
            print("[ERROR] Enter a valid number.")
            continue

        number = float(value)

        if minimum is not None and number < minimum:
            print(f"[ERROR] Minimum: {minimum}")
            continue

        if maximum is not None and number > maximum:
            print(f"[ERROR] Maximum: {maximum}")
            continue

        return number


# ============================================================
# Terminal interface
# ============================================================

class Terminal:

    WIDTH = 66

    @classmethod
    def line(cls, character: str = "=") -> None:
        print(character * cls.WIDTH)

    @classmethod
    def header(cls, subtitle: str = "") -> None:
        print()
        cls.line()
        print(APP_NAME.center(cls.WIDTH))
        print(f"Version {APP_VERSION}".center(cls.WIDTH))

        if subtitle:
            print(subtitle.center(cls.WIDTH))

        cls.line()
        print()

    @staticmethod
    def info(message: str) -> None:
        print(f"[INFO] {message}")

    @staticmethod
    def success(message: str) -> None:
        print(f"[OK] {message}")

    @staticmethod
    def warning(message: str) -> None:
        print(f"[WARNING] {message}")

    @staticmethod
    def error(message: str) -> None:
        print(f"[ERROR] {message}")

    @staticmethod
    def debug(message: str) -> None:
        print(f"[DEBUG] {message}")

    @staticmethod
    def section(name: str) -> None:
        print()
        print(name)
        print("-" * len(name))

    @staticmethod
    def item(number: int, name: str) -> None:
        print(f"  [{number}] {name}")

    @staticmethod
    def progress(
        current: int,
        total: int,
        width: int = 32,
    ) -> None:
        total = max(total, 1)
        current = min(current, total)

        percentage = current / total
        filled = int(width * percentage)

        bar = (
            "#" * filled
            + "-" * (width - filled)
        )

        print(
            f"\r[{bar}] "
            f"{percentage * 100:6.2f}% "
            f"{current}/{total}",
            end="",
            flush=True,
        )

        if current >= total:
            print()

    @staticmethod
    def table(rows: list[tuple[str, str]]) -> None:
        left_width = max(
            (len(row[0]) for row in rows),
            default=10,
        )

        for left, right in rows:
            print(
                f"{left:<{left_width}} : {right}"
            )

    @staticmethod
    def menu(
        title: str,
        options: list[str],
    ) -> None:
        Terminal.section(title)

        for index, option in enumerate(options, 1):
            Terminal.item(index, option)

        print()


# ============================================================
# Logging
# ============================================================

class AppLogger:

    def __init__(
        self,
        path: Path = DEFAULT_LOG_FILE,
        level: int = logging.INFO,
    ):
        self.path = Path(path)
        ensure_directory(self.path.parent)

        self.logger = logging.getLogger(
            "pyimgen"
        )

        self.logger.setLevel(level)
        self.logger.handlers.clear()

        formatter = logging.Formatter(
            "%(asctime)s [%(levelname)s] %(message)s"
        )

        file_handler = logging.FileHandler(
            self.path,
            encoding="utf-8",
        )

        file_handler.setFormatter(formatter)

        self.logger.addHandler(file_handler)

    def info(self, message: str) -> None:
        self.logger.info(message)

    def warning(self, message: str) -> None:
        self.logger.warning(message)

    def error(self, message: str) -> None:
        self.logger.error(message)

    def exception(self, message: str) -> None:
        self.logger.exception(message)

    def debug(self, message: str) -> None:
        self.logger.debug(message)


LOGGER = AppLogger()


# ============================================================
# Hardware detection
# ============================================================

@dataclass
class HardwareInfo:

    device: str
    device_name: str
    dtype_name: str
    cuda_available: bool
    mps_available: bool
    cpu_count: int
    ram_bytes: Optional[int] = None
    vram_bytes: Optional[int] = None


class Hardware:

    @staticmethod
    def detect_mps() -> bool:
        try:
            return (
                hasattr(torch.backends, "mps")
                and torch.backends.mps.is_available()
            )
        except Exception:
            return False

    @staticmethod
    def detect_cuda() -> bool:
        try:
            return torch.cuda.is_available()
        except Exception:
            return False

    @classmethod
    def detect_device(cls) -> str:
        if cls.detect_cuda():
            return "cuda"

        if cls.detect_mps():
            return "mps"

        return "cpu"

    @staticmethod
    def device_dtype(
        device: str,
        precision: str = "auto",
    ) -> torch.dtype:

        if precision == "float32":
            return torch.float32

        if precision == "float16":
            return torch.float16

        if precision == "bfloat16":
            return torch.bfloat16

        if device == "cuda":
            return torch.float16

        if device == "mps":
            return torch.float16

        return torch.float32

    @classmethod
    def inspect(cls) -> HardwareInfo:

        device = cls.detect_device()

        dtype = cls.device_dtype(device)

        device_name = device.upper()
        vram = None

        if device == "cuda":
            try:
                device_name = torch.cuda.get_device_name(0)

                vram = torch.cuda.get_device_properties(
                    0
                ).total_memory

            except Exception:
                pass

        elif device == "mps":
            device_name = "Apple Metal"

        else:
            device_name = "CPU"

        return HardwareInfo(
            device=device,
            device_name=device_name,
            dtype_name=str(dtype),
            cuda_available=cls.detect_cuda(),
            mps_available=cls.detect_mps(),
            cpu_count=os.cpu_count() or 1,
            vram_bytes=vram,
        )

    @classmethod
    def display(cls) -> HardwareInfo:

        info = cls.inspect()

        Terminal.section("Hardware")

        Terminal.table([
            ("PyTorch", torch.__version__),
            ("Device", info.device),
            ("Device name", info.device_name),
            ("Precision", info.dtype_name),
            ("CUDA", str(info.cuda_available)),
            ("MPS", str(info.mps_available)),
            ("CPU cores", str(info.cpu_count)),
            (
                "VRAM",
                human_size(info.vram_bytes)
                if info.vram_bytes
                else "Unavailable",
            ),
        ])

        return info


# ============================================================
# Configuration data
# ============================================================

@dataclass
class GenerationSettings:

    prompt: str = ""
    negative_prompt: str = ""

    class_id: Optional[int] = None

    steps: int = DEFAULT_STEPS
    guidance: float = DEFAULT_GUIDANCE

    seed: int = DEFAULT_SEED

    width: int = DEFAULT_WIDTH
    height: int = DEFAULT_HEIGHT

    output: str = DEFAULT_OUTPUT

    image_format: str = "png"
    jpeg_quality: int = 95

    preview: bool = False

    batch_count: int = 1

    precision: str = "auto"

    local_files_only: bool = False

    save_metadata: bool = True

    def validate(self) -> None:

        if not self.prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if self.steps < 1:
            raise ValueError("Steps must be positive.")

        if self.steps > 1000:
            raise ValueError("Steps cannot exceed 1000.")

        if self.guidance < 0:
            raise ValueError("Guidance cannot be negative.")

        if self.width < 64 or self.height < 64:
            raise ValueError(
                "Image dimensions must be at least 64."
            )

        if self.width > 8192 or self.height > 8192:
            raise ValueError(
                "Image dimensions cannot exceed 8192."
            )

        if self.width % 8 or self.height % 8:
            raise ValueError(
                "Dimensions must be divisible by 8."
            )

        if self.class_id is not None:
            if self.class_id < 0:
                raise ValueError(
                    "Class ID cannot be negative."
                )

        if self.seed < -1:
            raise ValueError(
                "Seed must be -1 or a positive integer."
            )

        if self.batch_count < 1:
            raise ValueError(
                "Batch count must be positive."
            )

        if self.batch_count > 100:
            raise ValueError(
                "Batch count cannot exceed 100."
            )

        if self.image_format not in SUPPORTED_IMAGE_FORMATS:
            raise ValueError(
                "Unsupported image format."
            )

        if not 1 <= self.jpeg_quality <= 100:
            raise ValueError(
                "JPEG quality must be between 1 and 100."
            )


@dataclass
class ModelSettings:

    source: str = ""
    source_type: str = "auto"

    revision: Optional[str] = None
    variant: Optional[str] = None

    cache_dir: Optional[str] = None

    trust_remote_code: bool = False

    local_files_only: bool = False


# ============================================================
# Configuration manager
# ============================================================

class ConfigurationManager:

    def __init__(
        self,
        path: Path = DEFAULT_CONFIG_FILE,
    ):
        self.path = Path(path)

    def ensure(self) -> None:
        ensure_directory(self.path.parent)

    def save(
        self,
        generation: GenerationSettings,
        model: ModelSettings,
    ) -> None:

        self.ensure()

        payload = {
            "application": APP_NAME,
            "version": APP_VERSION,
            "saved_at": timestamp(),
            "generation": asdict(generation),
            "model": asdict(model),
        }

        temporary = self.path.with_suffix(".tmp")

        with temporary.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                payload,
                file,
                indent=4,
            )

        temporary.replace(self.path)

        LOGGER.info(
            f"Configuration saved to {self.path}"
        )

    def load(self) -> dict[str, Any]:

        if not self.path.is_file():
            raise FileNotFoundError(
                f"Configuration not found: {self.path}"
            )

        with self.path.open(
            "r",
            encoding="utf-8",
        ) as file:
            payload = json.load(file)

        if not isinstance(payload, dict):
            raise ValueError(
                "Invalid configuration format."
            )

        return payload

    def import_file(self, path: str | Path) -> dict[str, Any]:

        path = normalize_path(path)

        with path.open(
            "r",
            encoding="utf-8",
        ) as file:
            payload = json.load(file)

        if not isinstance(payload, dict):
            raise ValueError(
                "Imported configuration must be an object."
            )

        return payload

    def export_file(
        self,
        path: str | Path,
        generation: GenerationSettings,
        model: ModelSettings,
    ) -> Path:

        path = normalize_path(path)

        ensure_directory(path.parent)

        payload = {
            "application": APP_NAME,
            "version": APP_VERSION,
            "generation": asdict(generation),
            "model": asdict(model),
        }

        with path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                payload,
                file,
                indent=4,
            )

        return path

    @staticmethod
    def restore_generation(
        payload: dict[str, Any],
    ) -> GenerationSettings:

        values = payload.get(
            "generation",
            {},
        )

        allowed = GenerationSettings.__dataclass_fields__

        filtered = {
            key: value
            for key, value in values.items()
            if key in allowed
        }

        return GenerationSettings(**filtered)

    @staticmethod
    def restore_model(
        payload: dict[str, Any],
    ) -> ModelSettings:

        values = payload.get(
            "model",
            {},
        )

        allowed = ModelSettings.__dataclass_fields__

        filtered = {
            key: value
            for key, value in values.items()
            if key in allowed
        }

        return ModelSettings(**filtered)


# ============================================================
# Optional dependency detection
# ============================================================

class OptionalDependencies:

    PACKAGES = {
        "diffusers": "diffusers",
        "transformers": "transformers",
        "safetensors": "safetensors",
    }

    @staticmethod
    def available(package: str) -> bool:

        try:
            __import__(package)
            return True

        except ImportError:
            return False

    @classmethod
    def inspect(cls) -> dict[str, bool]:

        return {
            name: cls.available(module)
            for name, module in cls.PACKAGES.items()
        }

    @classmethod
    def display(cls) -> None:

        Terminal.section("Optional dependencies")

        for name, available in cls.inspect().items():
            state = "Installed" if available else "Missing"
            print(f"{name:<18} {state}")

    @classmethod
    def require_diffusers(cls) -> None:

        if not cls.available("diffusers"):
            raise RuntimeError(
                "Diffusers is missing. Install it with "
                "'pip install diffusers'."
            )


# ============================================================
# Model format detection
# ============================================================

@dataclass
class ModelDetection:

    path: Path
    model_type: str
    is_directory: bool
    is_diffusers: bool
    is_checkpoint: bool
    has_config: bool
    size_bytes: int = 0


class ModelDetector:

    @staticmethod
    def directory_size(path: Path) -> int:

        total = 0

        try:
            for item in path.rglob("*"):
                if item.is_file():
                    total += item.stat().st_size

        except (PermissionError, OSError):
            pass

        return total

    @staticmethod
    def is_diffusers(path: Path) -> bool:

        if not path.is_dir():
            return False

        model_index = path / "model_index.json"

        if model_index.is_file():
            return True

        unet_config = path / "unet" / "config.json"

        scheduler_config = (
            path
            / "scheduler"
            / "scheduler_config.json"
        )

        return (
            unet_config.is_file()
            and scheduler_config.is_file()
        )

    @staticmethod
    def is_checkpoint(path: Path) -> bool:

        return (
            path.is_file()
            and path.suffix.lower()
            in SUPPORTED_CHECKPOINT_EXTENSIONS
        )

    @classmethod
    def detect(
        cls,
        value: str | Path,
    ) -> ModelDetection:

        path = normalize_path(value)

        directory = path.is_dir()

        diffusers_model = cls.is_diffusers(path)

        checkpoint = cls.is_checkpoint(path)

        has_config = (
            path.is_dir()
            and (
                path / "config.json"
            ).is_file()
        )

        if diffusers_model:
            model_type = "diffusers"

        elif checkpoint:
            model_type = "checkpoint"

        elif directory:
            model_type = "directory"

        elif path.exists():
            model_type = "file"

        else:
            model_type = "remote-or-missing"

        size = (
            cls.directory_size(path)
            if directory
            else path.stat().st_size
            if path.is_file()
            else 0
        )

        return ModelDetection(
            path=path,
            model_type=model_type,
            is_directory=directory,
            is_diffusers=diffusers_model,
            is_checkpoint=checkpoint,
            has_config=has_config,
            size_bytes=size,
        )

    @classmethod
    def display(cls, value: str | Path) -> ModelDetection:

        result = cls.detect(value)

        Terminal.section("Model inspection")

        Terminal.table([
            ("Path", str(result.path)),
            ("Type", result.model_type),
            ("Directory", str(result.is_directory)),
            ("Diffusers", str(result.is_diffusers)),
            ("Checkpoint", str(result.is_checkpoint)),
            ("Config", str(result.has_config)),
            ("Size", human_size(result.size_bytes)),
        ])

        return result


# ============================================================
# Local model discovery
# ============================================================

class ModelDiscovery:

    SEARCH_DIRECTORIES = [
        Path.cwd(),
        Path.cwd() / "models",
        Path.cwd() / "imgen",
        Path.cwd() / "checkpoints",
        Path.cwd() / "weights",
        Path.home() / "models",
    ]

    IGNORE_DIRECTORIES = {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        "node_modules",
    }

    @classmethod
    def search_directory(
        cls,
        directory: Path,
        recursive: bool = False,
    ) -> list[Path]:

        results = []

        if not directory.is_dir():
            return results

        if ModelDetector.is_diffusers(directory):
            results.append(directory)

        if recursive:
            iterator = directory.rglob("*")
        else:
            iterator = directory.iterdir()

        for item in iterator:

            if not item.is_dir():
                continue

            if item.name in cls.IGNORE_DIRECTORIES:
                continue

            if ModelDetector.is_diffusers(item):
                results.append(item)

        return results

    @classmethod
    def discover(
        cls,
        extra_directories: Optional[list[Path]] = None,
    ) -> list[Path]:

        directories = list(cls.SEARCH_DIRECTORIES)

        if extra_directories:
            directories.extend(extra_directories)

        found = []

        for directory in directories:
            found.extend(
                cls.search_directory(directory)
            )

        unique = []

        for path in found:

            resolved = path.resolve()

            if resolved not in unique:
                unique.append(resolved)

        return unique

    @classmethod
    def display(cls) -> list[Path]:

        models = cls.discover()

        Terminal.section("Detected local models")

        if not models:
            Terminal.warning(
                "No local Diffusers models were found."
            )
            return []

        for index, model in enumerate(models, 1):
            print(f"[{index}] {model}")

        return models

    @classmethod
    def select(cls) -> Optional[Path]:

        models = cls.display()

        if not models:
            return None

        choice = ask_integer(
            "Select model number",
            1,
            1,
            len(models),
        )

        return models[choice - 1]


# ============================================================
# Model configuration inspection
# ============================================================

class ModelInspector:

    @staticmethod
    def read_json(path: Path) -> dict[str, Any]:

        with path.open(
            "r",
            encoding="utf-8",
        ) as file:
            result = json.load(file)

        if not isinstance(result, dict):
            raise ValueError(
                "Expected a JSON object."
            )

        return result

    @classmethod
    def inspect_diffusers(
        cls,
        directory: str | Path,
    ) -> dict[str, Any]:

        directory = normalize_path(directory)

        index = directory / "model_index.json"

        if not index.is_file():
            raise FileNotFoundError(
                "model_index.json was not found."
            )

        data = cls.read_json(index)

        Terminal.section("Diffusers model configuration")

        for key, value in data.items():

            if key.startswith("_"):
                continue

            print(f"{key}: {value}")

        return data

    @staticmethod
    def list_components(
        directory: str | Path,
    ) -> list[str]:

        directory = normalize_path(directory)

        if not directory.is_dir():
            return []

        components = []

        for item in directory.iterdir():

            if item.is_dir():
                components.append(item.name)

        return sorted(components)

    @classmethod
    def inspect_components(
        cls,
        directory: str | Path,
    ) -> None:

        components = cls.list_components(directory)

        Terminal.section("Model components")

        if not components:
            print("No components detected.")
            return

        for component in components:
            print(f"- {component}")


# ============================================================
# Model source selection
# ============================================================

class ModelSourceSelector:

    @staticmethod
    def manual_directory() -> str:

        while True:

            value = ask("Local model directory")

            if not value:
                continue

            path = normalize_path(value)

            if not path.is_dir():
                Terminal.error(
                    "That directory does not exist."
                )
                continue

            if not ModelDetector.is_diffusers(path):
                Terminal.warning(
                    "This does not look like a Diffusers model."
                )

                if not ask_yes_no(
                    "Try loading it anyway?",
                    False,
                ):
                    continue

            return str(path)

    @staticmethod
    def huggingface_identifier() -> str:

        while True:

            value = ask("Hugging Face model ID")

            if value.strip():
                return value.strip()

            Terminal.error("Model ID cannot be empty.")

    @classmethod
    def interactive(cls) -> ModelSettings:

        Terminal.menu(
            "Model source",
            [
                "Local model directory",
                "Hugging Face model ID",
                "Automatically detect local models",
                "Enter a checkpoint path",
            ],
        )

        choice = ask_integer(
            "Selection",
            3,
            1,
            4,
        )

        if choice == 1:

            source = cls.manual_directory()

            return ModelSettings(
                source=source,
                source_type="local",
            )

        if choice == 2:

            source = cls.huggingface_identifier()

            return ModelSettings(
                source=source,
                source_type="huggingface",
            )

        if choice == 3:

            selected = ModelDiscovery.select()

            if selected is not None:
                return ModelSettings(
                    source=str(selected),
                    source_type="local",
                )

            Terminal.warning(
                "No models detected. Enter a model ID instead."
            )

            source = cls.huggingface_identifier()

            return ModelSettings(
                source=source,
                source_type="huggingface",
            )

        source = ask("Checkpoint path")

        return ModelSettings(
            source=source,
            source_type="checkpoint",
        )


# ============================================================
# Pipeline loading
# ============================================================

class PipelineLoader:

    def __init__(
        self,
        model: ModelSettings,
        generation: GenerationSettings,
    ):

        self.model = model
        self.generation = generation

        self.pipeline = None
        self.device = Hardware.detect_device()
        self.dtype = Hardware.device_dtype(
            self.device,
            generation.precision,
        )

    @staticmethod
    def import_pipeline_class():
        try:
            from diffusers import AutoPipelineForText2Image

            return AutoPipelineForText2Image

        except ImportError as exc:
            raise RuntimeError(
                "Diffusers is required for this model type. "
                "Install it using: pip install diffusers"
            ) from exc

    def validate_source(self) -> None:

        source = self.model.source

        if not source:
            raise ValueError(
                "No model source was specified."
            )

        detection = ModelDetector.detect(source)

        if detection.is_checkpoint:
            raise RuntimeError(
                "A standalone checkpoint was detected. "
                "It cannot be loaded by AutoPipelineForText2Image "
                "without a compatible architecture-specific loader."
            )

        if detection.is_directory:
            if not detection.is_diffusers:
                raise RuntimeError(
                    "The local directory does not appear to contain "
                    "a Diffusers model_index.json."
                )

    def load(self):
        self.validate_source()

        pipeline_class = self.import_pipeline_class()

        Terminal.section("Loading model")

        Terminal.info(
            f"Source: {self.model.source}"
        )

        Terminal.info(
            f"Device: {self.device}"
        )

        Terminal.info(
            f"Precision: {self.dtype}"
        )

        arguments = {
            "torch_dtype": self.dtype,
            "local_files_only": (
                self.model.local_files_only
                or self.generation.local_files_only
            ),
        }

        if self.model.revision:
            arguments["revision"] = self.model.revision

        if self.model.variant:
            arguments["variant"] = self.model.variant

        if self.model.cache_dir:
            arguments["cache_dir"] = self.model.cache_dir

        LOGGER.info(
            f"Loading model {self.model.source}"
        )

        try:

            self.pipeline = pipeline_class.from_pretrained(
                self.model.source,
                **arguments,
            )

            self.pipeline.to(self.device)

            self.configure_pipeline()

            Terminal.success(
                "Model loaded successfully."
            )

            LOGGER.info("Pipeline loaded.")

            return self.pipeline

        except Exception as exc:

            LOGGER.exception(
                "Model loading failed."
            )

            self.pipeline = None

            raise RuntimeError(
                f"Could not load model: {exc}"
            ) from exc

    def configure_pipeline(self) -> None:

        if self.pipeline is None:
            return

        try:
            self.pipeline.set_progress_bar_config(
                disable=True
            )
        except Exception:
            pass

        if self.device == "cuda":

            if hasattr(
                self.pipeline,
                "enable_attention_slicing",
            ):
                try:
                    self.pipeline.enable_attention_slicing()
                except Exception:
                    pass

    def unload(self) -> None:

        if self.pipeline is not None:
            del self.pipeline

        self.pipeline = None

        gc.collect()

        if torch.cuda.is_available():
            torch.cuda.empty_cache()


# ============================================================
# Pipeline compatibility
# ============================================================

class PipelineCompatibility:

    @staticmethod
    def signature(pipeline) -> inspect.Signature:

        return inspect.signature(
            pipeline.__call__
        )

    @classmethod
    def parameters(cls, pipeline) -> set[str]:

        return set(
            cls.signature(pipeline).parameters.keys()
        )

    @classmethod
    def supports(
        cls,
        pipeline,
        parameter: str,
    ) -> bool:

        return parameter in cls.parameters(pipeline)

    @classmethod
    def supports_class_id(cls, pipeline) -> Optional[str]:

        parameters = cls.parameters(pipeline)

        if "class_labels" in parameters:
            return "class_labels"

        if "class_id" in parameters:
            return "class_id"

        return None

    @classmethod
    def validate_generation(
        cls,
        pipeline,
        settings: GenerationSettings,
    ) -> None:

        parameters = cls.parameters(pipeline)

        required = (
            "prompt",
            "num_inference_steps",
        )

        missing = [
            name
            for name in required
            if name not in parameters
        ]

        if missing:
            raise RuntimeError(
                "Pipeline does not expose required arguments: "
                + ", ".join(missing)
            )

        if settings.class_id is not None:

            argument = cls.supports_class_id(pipeline)

            if argument is None:
                raise RuntimeError(
                    "The selected pipeline does not expose "
                    "class_id or class_labels. The class ID "
                    "cannot be applied to this model."
                )


# ============================================================
# Random seed management
# ============================================================

class SeedManager:

    @staticmethod
    def random_seed() -> int:

        return random.SystemRandom().randint(
            0,
            2**31 - 1,
        )

    @classmethod
    def resolve(cls, seed: int) -> int:

        if seed == -1:
            return cls.random_seed()

        return seed

    @staticmethod
    def generator(
        device: str,
        seed: int,
    ) -> torch.Generator:

        return torch.Generator(
            device=device
        ).manual_seed(seed)

    @staticmethod
    def seed_python(seed: int) -> None:
        random.seed(seed)

    @staticmethod
    def seed_torch(seed: int) -> None:
        torch.manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    @classmethod
    def seed_everything(cls, seed: int) -> None:

        cls.seed_python(seed)
        cls.seed_torch(seed)


# ============================================================
# Class ID handling
# ============================================================

class ClassIDManager:

    @staticmethod
    def parse(value: Optional[str]) -> Optional[int]:

        if value is None:
            return None

        value = value.strip()

        if not value:
            return None

        if not is_integer(value):
            raise ValueError(
                "Class ID must be an integer."
            )

        result = int(value)

        if result < 0:
            raise ValueError(
                "Class ID cannot be negative."
            )

        return result

    @staticmethod
    def display(class_id: Optional[int]) -> None:

        if class_id is None:
            print("Class ID: disabled")
        else:
            print(f"Class ID: {class_id}")

    @classmethod
    def apply(
        cls,
        pipeline,
        settings: GenerationSettings,
        arguments: dict[str, Any],
    ) -> dict[str, Any]:

        if settings.class_id is None:
            return arguments

        parameter = (
            PipelineCompatibility.supports_class_id(
                pipeline
            )
        )

        if parameter is None:
            raise RuntimeError(
                "This model does not support class conditioning."
            )

        device = Hardware.detect_device()

        arguments[parameter] = torch.tensor(
            [settings.class_id],
            dtype=torch.long,
            device=device,
        )

        return arguments


# ============================================================
# Generation progress
# ============================================================

class GenerationProgress:

    def __init__(self, total_steps: int):

        self.total_steps = max(
            1,
            total_steps,
        )

        self.current_step = 0
        self.started_at = time.time()

    def update(self, step: int) -> None:

        self.current_step = step + 1

        Terminal.progress(
            self.current_step,
            self.total_steps,
        )

    def elapsed(self) -> float:

        return time.time() - self.started_at

    def finish(self) -> None:

        self.current_step = self.total_steps

        Terminal.progress(
            self.total_steps,
            self.total_steps,
        )


# ============================================================
# Generation callback
# ============================================================

class GenerationCallback:

    def __init__(
        self,
        progress: GenerationProgress,
    ):
        self.progress = progress

    def __call__(
        self,
        pipeline,
        step: int,
        timestep,
        callback_kwargs: dict[str, Any],
    ) -> dict[str, Any]:

        self.progress.update(step)

        return callback_kwargs


# ============================================================
# Image metadata
# ============================================================

class ImageMetadata:

    @staticmethod
    def create(
        settings: GenerationSettings,
        model: ModelSettings,
        seed: int,
    ) -> dict[str, Any]:

        return {
            "application": APP_NAME,
            "version": APP_VERSION,
            "created": timestamp(),
            "model": model.source,
            "prompt": settings.prompt,
            "negative_prompt": settings.negative_prompt,
            "class_id": settings.class_id,
            "steps": settings.steps,
            "guidance": settings.guidance,
            "seed": seed,
            "width": settings.width,
            "height": settings.height,
        }

    @staticmethod
    def save(
        path: Path,
        metadata: dict[str, Any],
    ) -> None:

        metadata_path = path.with_suffix(
            path.suffix + ".json"
        )

        with metadata_path.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                metadata,
                file,
                indent=4,
            )


# ============================================================
# Image output management
# ============================================================

class ImageOutput:

    def __init__(
        self,
        settings: GenerationSettings,
    ):
        self.settings = settings

    def output_directory(self) -> Path:

        path = normalize_path(
            self.settings.output
        )

        if path.suffix.lower() in (
            ".png",
            ".jpg",
            ".jpeg",
        ):
            return path.parent

        return path

    def filename(
        self,
        index: int,
        seed: int,
    ) -> Path:

        output = normalize_path(
            self.settings.output
        )

        extension = self.settings.image_format

        if output.suffix.lower() in (
            ".png",
            ".jpg",
            ".jpeg",
        ):

            base = output.with_suffix("")

            if self.settings.batch_count > 1:
                base = Path(
                    str(base) + f"_{index:03d}"
                )

            return base.with_suffix(
                "." + extension
            )

        ensure_directory(output)

        name = (
            f"image_{timestamp_filename()}_"
            f"{index:03d}_{seed}.{extension}"
        )

        return output / name

    def save(
        self,
        image: Image.Image,
        index: int,
        seed: int,
        metadata: dict[str, Any],
    ) -> Path:

        destination = self.filename(
            index,
            seed,
        )

        ensure_directory(destination.parent)

        if self.settings.image_format in (
            "jpg",
            "jpeg",
        ):

            image = image.convert("RGB")

            image.save(
                destination,
                format="JPEG",
                quality=self.settings.jpeg_quality,
                optimize=True,
            )

        else:

            image.save(
                destination,
                format="PNG",
                optimize=True,
            )

        if self.settings.save_metadata:
            ImageMetadata.save(
                destination,
                metadata,
            )

        LOGGER.info(
            f"Saved image: {destination}"
        )

        return destination


# ============================================================
# Image preview
# ============================================================

class ImagePreview:

    @staticmethod
    def supported() -> bool:

        return hasattr(Image.Image, "show")

    @classmethod
    def open(
        cls,
        image: Image.Image,
    ) -> bool:

        if not cls.supported():
            Terminal.warning(
                "Image preview is unavailable."
            )
            return False

        try:
            image.show()
            return True

        except Exception as exc:

            Terminal.warning(
                f"Preview failed: {exc}"
            )

            return False

    @staticmethod
    def open_file(path: str | Path) -> bool:

        path = normalize_path(path)

        if not path.is_file():
            Terminal.error(
                "Image file does not exist."
            )
            return False

        try:

            with Image.open(path) as image:
                image.load()
                image.show()

            return True

        except Exception as exc:

            Terminal.error(str(exc))
            return False


# ============================================================
# Generation engine
# ============================================================

class GenerationEngine:

    def __init__(
        self,
        pipeline,
        model: ModelSettings,
        settings: GenerationSettings,
    ):

        self.pipeline = pipeline
        self.model = model
        self.settings = settings

        self.device = Hardware.detect_device()

        self.output = ImageOutput(
            settings
        )

    def build_arguments(
        self,
        seed: int,
        progress_callback,
    ) -> dict[str, Any]:

        arguments = {
            "prompt": self.settings.prompt,
            "num_inference_steps": self.settings.steps,
            "guidance_scale": self.settings.guidance,
            "width": self.settings.width,
            "height": self.settings.height,
            "generator": SeedManager.generator(
                self.device,
                seed,
            ),
        }

        if self.settings.negative_prompt:
            arguments["negative_prompt"] = (
                self.settings.negative_prompt
            )

        if PipelineCompatibility.supports(
            self.pipeline,
            "callback_on_step_end",
        ):
            arguments["callback_on_step_end"] = (
                progress_callback
            )

        return ClassIDManager.apply(
            self.pipeline,
            self.settings,
            arguments,
        )

    def generate_one(
        self,
        index: int,
    ) -> Path:

        seed = SeedManager.resolve(
            self.settings.seed
        )

        progress = GenerationProgress(
            self.settings.steps
        )

        callback = GenerationCallback(
            progress
        )

        arguments = self.build_arguments(
            seed,
            callback,
        )

        Terminal.section(
            f"Generation {index}"
        )

        Terminal.table([
            ("Prompt", self.settings.prompt),
            ("Seed", str(seed)),
            ("Steps", str(self.settings.steps)),
            ("Guidance", str(self.settings.guidance)),
            (
                "Resolution",
                f"{self.settings.width}x{self.settings.height}",
            ),
            (
                "Class ID",
                str(self.settings.class_id)
                if self.settings.class_id is not None
                else "Disabled",
            ),
        ])

        started = time.time()

        try:

            with torch.inference_mode():

                result = self.pipeline(
                    **arguments
                )

            progress.finish()

            if not hasattr(result, "images"):
                raise RuntimeError(
                    "Pipeline did not return an images collection."
                )

            if not result.images:
                raise RuntimeError(
                    "Pipeline returned no images."
                )

            image = result.images[0]

            if not isinstance(image, Image.Image):
                image = Image.fromarray(image)

            metadata = ImageMetadata.create(
                self.settings,
                self.model,
                seed,
            )

            destination = self.output.save(
                image,
                index,
                seed,
                metadata,
            )

            elapsed = time.time() - started

            Terminal.success(
                f"Saved: {destination}"
            )

            Terminal.info(
                f"Elapsed: {human_time(elapsed)}"
            )

            if self.settings.preview:
                ImagePreview.open(image)

            return destination

        except Exception as exc:

            LOGGER.exception(
                "Image generation failed."
            )

            raise RuntimeError(
                f"Generation failed: {exc}"
            ) from exc

    def generate_batch(self) -> list[Path]:

        self.settings.validate()

        PipelineCompatibility.validate_generation(
            self.pipeline,
            self.settings,
        )

        results = []

        started = time.time()

        for index in range(
            1,
            self.settings.batch_count + 1,
        ):

            destination = self.generate_one(
                index
            )

            results.append(destination)

        elapsed = time.time() - started

        Terminal.section("Batch completed")

        Terminal.table([
            ("Images", str(len(results))),
            ("Elapsed", human_time(elapsed)),
        ])

        for result in results:
            print(f"- {result}")

        return results


# ============================================================
# Generation settings editor
# ============================================================

class SettingsEditor:

    def __init__(
        self,
        settings: GenerationSettings,
    ):
        self.settings = settings

    def edit_prompt(self) -> None:

        self.settings.prompt = ask(
            "Prompt",
            self.settings.prompt,
        )

    def edit_negative_prompt(self) -> None:

        self.settings.negative_prompt = ask(
            "Negative prompt",
            self.settings.negative_prompt,
        )

    def edit_class_id(self) -> None:

        value = ask(
            "Class ID (empty disables it)",
            (
                str(self.settings.class_id)
                if self.settings.class_id is not None
                else ""
            ),
        )

        self.settings.class_id = (
            ClassIDManager.parse(value)
        )

    def edit_steps(self) -> None:

        self.settings.steps = ask_integer(
            "Inference steps",
            self.settings.steps,
            1,
            1000,
        )

    def edit_guidance(self) -> None:

        self.settings.guidance = ask_float(
            "Guidance scale",
            self.settings.guidance,
            0,
            100,
        )

    def edit_seed(self) -> None:

        self.settings.seed = ask_integer(
            "Seed (-1 for random)",
            self.settings.seed,
            -1,
            2**31 - 1,
        )

    def edit_width(self) -> None:

        self.settings.width = ask_integer(
            "Width",
            self.settings.width,
            64,
            8192,
        )

    def edit_height(self) -> None:

        self.settings.height = ask_integer(
            "Height",
            self.settings.height,
            64,
            8192,
        )

    def edit_resolution(self) -> None:

        self.edit_width()
        self.edit_height()

    def edit_output(self) -> None:

        self.settings.output = ask(
            "Output path",
            self.settings.output,
        )

    def edit_format(self) -> None:

        print("1. PNG")
        print("2. JPEG")

        choice = ask_integer(
            "Format",
            1,
            1,
            2,
        )

        self.settings.image_format = (
            "png" if choice == 1 else "jpeg"
        )

    def edit_quality(self) -> None:

        self.settings.jpeg_quality = ask_integer(
            "JPEG quality",
            self.settings.jpeg_quality,
            1,
            100,
        )

    def edit_batch(self) -> None:

        self.settings.batch_count = ask_integer(
            "Batch count",
            self.settings.batch_count,
            1,
            100,
        )

    def edit_preview(self) -> None:

        self.settings.preview = ask_yes_no(
            "Enable preview",
            self.settings.preview,
        )

    def edit_metadata(self) -> None:

        self.settings.save_metadata = ask_yes_no(
            "Save generation metadata",
            self.settings.save_metadata,
        )

    def edit_all(self) -> None:

        self.edit_prompt()
        self.edit_negative_prompt()
        self.edit_class_id()
        self.edit_steps()
        self.edit_guidance()
        self.edit_seed()
        self.edit_resolution()
        self.edit_output()
        self.edit_format()
        self.edit_quality()
        self.edit_batch()
        self.edit_preview()
        self.edit_metadata()

    def display(self) -> None:

        Terminal.section("Generation settings")

        Terminal.table([
            ("Prompt", self.settings.prompt or "(empty)"),
            (
                "Negative prompt",
                self.settings.negative_prompt or "(empty)",
            ),
            (
                "Class ID",
                str(self.settings.class_id)
                if self.settings.class_id is not None
                else "Disabled",
            ),
            ("Steps", str(self.settings.steps)),
            ("Guidance", str(self.settings.guidance)),
            ("Seed", str(self.settings.seed)),
            (
                "Resolution",
                f"{self.settings.width}x{self.settings.height}",
            ),
            ("Output", self.settings.output),
            ("Format", self.settings.image_format),
            ("Batch", str(self.settings.batch_count)),
            ("Preview", str(self.settings.preview)),
        ])


# ============================================================
# Model settings editor
# ============================================================

class ModelSettingsEditor:

    def __init__(
        self,
        settings: ModelSettings,
    ):
        self.settings = settings

    def edit_source(self) -> None:

        self.settings = (
            ModelSourceSelector.interactive()
        )

    def edit_revision(self) -> None:

        self.settings.revision = ask(
            "Revision",
            self.settings.revision or "",
        ) or None

    def edit_variant(self) -> None:

        self.settings.variant = ask(
            "Variant",
            self.settings.variant or "",
        ) or None

    def edit_cache(self) -> None:

        self.settings.cache_dir = ask(
            "Cache directory",
            self.settings.cache_dir or "",
        ) or None

    def edit_local_only(self) -> None:

        self.settings.local_files_only = ask_yes_no(
            "Use local files only",
            self.settings.local_files_only,
        )

    def display(self) -> None:

        Terminal.section("Model settings")

        Terminal.table([
            ("Source", self.settings.source),
            ("Source type", self.settings.source_type),
            (
                "Revision",
                self.settings.revision or "Default",
            ),
            (
                "Variant",
                self.settings.variant or "Default",
            ),
            (
                "Cache",
                self.settings.cache_dir or "Default",
            ),
            (
                "Local only",
                str(self.settings.local_files_only),
            ),
        ])


# ============================================================
# Profile manager
# ============================================================

class ProfileManager:

    def __init__(
        self,
        directory: Path = CONFIG_DIRECTORY / "profiles",
    ):
        self.directory = Path(directory)
        ensure_directory(self.directory)

    def path(self, name: str) -> Path:

        name = safe_filename(name)

        if not name:
            raise ValueError(
                "Profile name cannot be empty."
            )

        return self.directory / f"{name}.json"

    def save(
        self,
        name: str,
        generation: GenerationSettings,
        model: ModelSettings,
    ) -> Path:

        destination = self.path(name)

        payload = {
            "generation": asdict(generation),
            "model": asdict(model),
            "created": timestamp(),
        }

        with destination.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                payload,
                file,
                indent=4,
            )

        return destination

    def list_profiles(self) -> list[Path]:

        return sorted(
            self.directory.glob("*.json")
        )

    def load(
        self,
        name: str,
    ) -> tuple[GenerationSettings, ModelSettings]:

        source = self.path(name)

        with source.open(
            "r",
            encoding="utf-8",
        ) as file:
            payload = json.load(file)

        generation = (
            ConfigurationManager.restore_generation(
                payload
            )
        )

        model = (
            ConfigurationManager.restore_model(
                payload
            )
        )

        return generation, model

    def delete(self, name: str) -> bool:

        source = self.path(name)

        if not source.is_file():
            return False

        source.unlink()

        return True

    def display(self) -> None:

        profiles = self.list_profiles()

        Terminal.section("Saved profiles")

        if not profiles:
            print("No profiles found.")
            return

        for profile in profiles:
            print(f"- {profile.stem}")


# ============================================================
# Image library
# ============================================================

class ImageLibrary:

    def __init__(
        self,
        directory: str | Path = DEFAULT_OUTPUT,
    ):
        self.directory = normalize_path(directory)

    def images(self) -> list[Path]:

        if not self.directory.is_dir():
            return []

        extensions = {
            ".png",
            ".jpg",
            ".jpeg",
        }

        return sorted(
            path
            for path in self.directory.iterdir()
            if path.is_file()
            and path.suffix.lower() in extensions
        )

    def display(self) -> list[Path]:

        results = self.images()

        Terminal.section("Generated image library")

        if not results:
            print("No generated images found.")
            return []

        for index, path in enumerate(results, 1):

            size = path.stat().st_size

            print(
                f"[{index}] {path.name} "
                f"({human_size(size)})"
            )

        return results

    def preview_selected(self) -> None:

        results = self.display()

        if not results:
            return

        choice = ask_integer(
            "Select image",
            1,
            1,
            len(results),
        )

        ImagePreview.open_file(
            results[choice - 1]
        )


# ============================================================
# System diagnostics
# ============================================================

class Diagnostics:

    @staticmethod
    def python_info() -> dict[str, str]:

        return {
            "version": sys.version.split()[0],
            "executable": sys.executable,
            "platform": sys.platform,
        }

    @staticmethod
    def torch_info() -> dict[str, str]:

        return {
            "version": torch.__version__,
            "cuda": str(torch.cuda.is_available()),
            "device": Hardware.detect_device(),
        }

    @classmethod
    def display(cls) -> None:

        python = cls.python_info()
        pytorch = cls.torch_info()

        Terminal.header("System diagnostics")

        Terminal.section("Python")

        Terminal.table([
            ("Version", python["version"]),
            ("Executable", python["executable"]),
            ("Platform", python["platform"]),
        ])

        Terminal.section("PyTorch")

        Terminal.table([
            ("Version", pytorch["version"]),
            ("CUDA", pytorch["cuda"]),
            ("Device", pytorch["device"]),
        ])

        OptionalDependencies.display()

        Hardware.display()

    @staticmethod
    def check_directories() -> None:

        Terminal.section("Directories")

        paths = {
            "Configuration": CONFIG_DIRECTORY,
            "Cache": CACHE_DIRECTORY,
            "Working directory": Path.cwd(),
        }

        for name, path in paths.items():

            state = (
                "Exists"
                if path.exists()
                else "Missing"
            )

            print(f"{name}: {path} ({state})")

    @staticmethod
    def check_disk_space(
        path: str | Path = ".",
    ) -> None:

        usage = shutil.disk_usage(
            normalize_path(path)
        )

        Terminal.section("Disk space")

        Terminal.table([
            ("Total", human_size(usage.total)),
            ("Used", human_size(usage.used)),
            ("Free", human_size(usage.free)),
        ])


# ============================================================
# Help system
# ============================================================

class HelpSystem:

    @staticmethod
    def overview() -> None:

        Terminal.header("Help")

        print(
            textwrap.dedent(
                """
                PyIMAnalisys PTH Image Generator

                This application loads compatible Diffusers
                text-to-image pipelines.

                Required packages:
                    torch
                    Pillow

                Optional packages:
                    diffusers
                    transformers

                Model sources:
                    Hugging Face model IDs
                    Local Diffusers model directories

                Class IDs:
                    Class IDs are model-specific.
                    They are not universal text prompts.
                    The selected pipeline must explicitly
                    support class conditioning.

                Standalone checkpoints:
                    A .pth or .safetensors file is not
                    automatically a complete Diffusers model.
                    It requires a compatible architecture
                    and a model-specific loader.

                Output:
                    PNG and JPEG are supported.
                    Generation metadata can be saved
                    alongside each generated image.
                """
            ).strip()
        )

    @staticmethod
    def command_line() -> None:

        Terminal.section("Command-line examples")

        examples = [
            (
                "Interactive mode",
                "python3 pthimgen.py",
            ),
            (
                "Hugging Face model",
                "python3 pthimgen.py --model-name MODEL_ID "
                "--prompt \"A mountain landscape\"",
            ),
            (
                "Local model",
                "python3 pthimgen.py --model-dir ./models/model "
                "--prompt \"A futuristic city\"",
            ),
            (
                "Fixed seed",
                "python3 pthimgen.py --seed 12345",
            ),
            (
                "Preview",
                "python3 pthimgen.py --preview",
            ),
        ]

        for name, command in examples:
            print(f"\n{name}")
            print(command)


# ============================================================
# Interactive application
# ============================================================

class InteractiveApplication:

    def __init__(self):

        self.generation = GenerationSettings()
        self.model = ModelSettings()

        self.configuration = ConfigurationManager()
        self.profiles = ProfileManager()

        self.pipeline = None
        self.loader = None

    def display_main_menu(self) -> None:

        Terminal.header("Interactive mode")

        Terminal.menu(
            "Main menu",
            [
                "Select model",
                "Edit generation settings",
                "Inspect selected model",
                "Load model",
                "Generate image",
                "Generate batch",
                "Image library",
                "Save configuration",
                "Load configuration",
                "Profile manager",
                "System diagnostics",
                "Optional dependencies",
                "Help",
                "Exit",
            ],
        )

    def select_model(self) -> None:

        self.model = (
            ModelSourceSelector.interactive()
        )

        self.loader = None
        self.pipeline = None

    def edit_generation(self) -> None:

        editor = SettingsEditor(
            self.generation
        )

        while True:

            Terminal.header("Generation settings")

            editor.display()

            Terminal.menu(
                "Edit settings",
                [
                    "Prompt",
                    "Negative prompt",
                    "Class ID",
                    "Steps",
                    "Guidance",
                    "Seed",
                    "Resolution",
                    "Output",
                    "Image format",
                    "JPEG quality",
                    "Batch count",
                    "Preview",
                    "Metadata",
                    "Back",
                ],
            )

            choice = ask_integer(
                "Selection",
                14,
                1,
                14,
            )

            actions = {
                1: editor.edit_prompt,
                2: editor.edit_negative_prompt,
                3: editor.edit_class_id,
                4: editor.edit_steps,
                5: editor.edit_guidance,
                6: editor.edit_seed,
                7: editor.edit_resolution,
                8: editor.edit_output,
                9: editor.edit_format,
                10: editor.edit_quality,
                11: editor.edit_batch,
                12: editor.edit_preview,
                13: editor.edit_metadata,
            }

            if choice == 14:
                break

            actions[choice]()

    def inspect_model(self) -> None:

        if not self.model.source:
            Terminal.warning(
                "Select a model first."
            )
            return

        detection = ModelDetector.display(
            self.model.source
        )

        if detection.is_diffusers:

            ModelInspector.inspect_diffusers(
                detection.path
            )

            ModelInspector.inspect_components(
                detection.path
            )

    def load_model(self) -> None:

        if not self.model.source:
            self.select_model()

        self.loader = PipelineLoader(
            self.model,
            self.generation,
        )

        self.pipeline = self.loader.load()

    def generate(self) -> None:

        if self.pipeline is None:
            self.load_model()

        if self.pipeline is None:
            return

        engine = GenerationEngine(
            self.pipeline,
            self.model,
            self.generation,
        )

        engine.generate_one(1)

    def generate_batch(self) -> None:

        if self.pipeline is None:
            self.load_model()

        if self.pipeline is None:
            return

        engine = GenerationEngine(
            self.pipeline,
            self.model,
            self.generation,
        )

        engine.generate_batch()

    def save_configuration(self) -> None:

        self.configuration.save(
            self.generation,
            self.model,
        )

        Terminal.success(
            f"Saved: {self.configuration.path}"
        )

    def load_configuration(self) -> None:

        try:

            payload = self.configuration.load()

            self.generation = (
                ConfigurationManager.restore_generation(
                    payload
                )
            )

            self.model = (
                ConfigurationManager.restore_model(
                    payload
                )
            )

            self.pipeline = None
            self.loader = None

            Terminal.success(
                "Configuration loaded."
            )

        except Exception as exc:

            Terminal.error(str(exc))

    def profile_manager(self) -> None:

        while True:

            Terminal.header("Profile manager")

            Terminal.menu(
                "Profiles",
                [
                    "List profiles",
                    "Save profile",
                    "Load profile",
                    "Delete profile",
                    "Back",
                ],
            )

            choice = ask_integer(
                "Selection",
                1,
                1,
                5,
            )

            if choice == 1:

                self.profiles.display()
                pause()

            elif choice == 2:

                name = ask("Profile name")

                path = self.profiles.save(
                    name,
                    self.generation,
                    self.model,
                )

                Terminal.success(
                    f"Saved {path}"
                )

                pause()

            elif choice == 3:

                name = ask("Profile name")

                try:

                    self.generation, self.model = (
                        self.profiles.load(name)
                    )

                    self.pipeline = None
                    self.loader = None

                    Terminal.success(
                        "Profile loaded."
                    )

                except Exception as exc:

                    Terminal.error(str(exc))

                pause()

            elif choice == 4:

                name = ask("Profile name")

                if self.profiles.delete(name):
                    Terminal.success(
                        "Profile deleted."
                    )
                else:
                    Terminal.warning(
                        "Profile not found."
                    )

                pause()

            else:
                break

    def image_library(self) -> None:

        library = ImageLibrary(
            self.generation.output
        )

        library.preview_selected()

    def unload_model(self) -> None:

        if self.loader is not None:
            self.loader.unload()

        self.loader = None
        self.pipeline = None

    def run(self) -> None:

        while True:

            self.display_main_menu()

            choice = ask_integer(
                "Selection",
                14,
                1,
                14,
            )

            try:

                if choice == 1:
                    self.select_model()

                elif choice == 2:
                    self.edit_generation()

                elif choice == 3:
                    self.inspect_model()

                elif choice == 4:
                    self.load_model()

                elif choice == 5:
                    self.generate()

                elif choice == 6:
                    self.generate_batch()

                elif choice == 7:
                    self.image_library()

                elif choice == 8:
                    self.save_configuration()

                elif choice == 9:
                    self.load_configuration()

                elif choice == 10:
                    self.profile_manager()

                elif choice == 11:
                    Diagnostics.display()
                    Diagnostics.check_directories()

                elif choice == 12:
                    OptionalDependencies.display()

                elif choice == 13:
                    HelpSystem.overview()

                elif choice == 14:
                    self.unload_model()
                    Terminal.success("Goodbye.")
                    break

            except KeyboardInterrupt:
                print()
                Terminal.warning(
                    "Operation interrupted."
                )

            except Exception as exc:

                LOGGER.exception(
                    "Interactive operation failed."
                )

                Terminal.error(str(exc))

            pause()


# ============================================================
# Command-line parser
# ============================================================

def create_parser() -> argparse.ArgumentParser:

    parser = argparse.ArgumentParser(
        prog="pthimgen",
        description=APP_DESCRIPTION,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--version",
        action="version",
        version=APP_VERSION,
    )

    model_group = parser.add_mutually_exclusive_group()

    model_group.add_argument(
        "--model-dir",
        type=str,
        help="Local Diffusers model directory",
    )

    model_group.add_argument(
        "--model-name",
        type=str,
        help="Hugging Face model identifier",
    )

    model_group.add_argument(
        "--checkpoint",
        type=str,
        help="Standalone checkpoint path for inspection",
    )

    parser.add_argument(
        "--auto-detect",
        action="store_true",
        help="Automatically detect a local Diffusers model",
    )

    parser.add_argument(
        "--prompt",
        type=str,
        help="Text prompt",
    )

    parser.add_argument(
        "--negative-prompt",
        type=str,
        default="",
        help="Negative prompt",
    )

    parser.add_argument(
        "--class-id",
        type=int,
        default=None,
        help="Class ID for compatible class-conditioned pipelines",
    )

    parser.add_argument(
        "--steps",
        type=int,
        default=DEFAULT_STEPS,
    )

    parser.add_argument(
        "--guidance",
        type=float,
        default=DEFAULT_GUIDANCE,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
    )

    parser.add_argument(
        "--width",
        type=int,
        default=DEFAULT_WIDTH,
    )

    parser.add_argument(
        "--height",
        type=int,
        default=DEFAULT_HEIGHT,
    )

    parser.add_argument(
        "--output",
        type=str,
        default=DEFAULT_OUTPUT,
    )

    parser.add_argument(
        "--format",
        choices=SUPPORTED_IMAGE_FORMATS,
        default="png",
    )

    parser.add_argument(
        "--jpeg-quality",
        type=int,
        default=95,
    )

    parser.add_argument(
        "--batch",
        type=int,
        default=1,
    )

    parser.add_argument(
        "--preview",
        action="store_true",
    )

    parser.add_argument(
        "--no-metadata",
        action="store_true",
    )

    parser.add_argument(
        "--local-files-only",
        action="store_true",
    )

    parser.add_argument(
        "--revision",
        type=str,
    )

    parser.add_argument(
        "--variant",
        type=str,
    )

    parser.add_argument(
        "--cache-dir",
        type=str,
    )

    parser.add_argument(
        "--precision",
        choices=[
            "auto",
            "float16",
            "float32",
            "bfloat16",
        ],
        default="auto",
    )

    parser.add_argument(
        "--config",
        type=str,
        help="Load configuration JSON",
    )

    parser.add_argument(
        "--save-config",
        type=str,
        help="Save configuration JSON",
    )

    parser.add_argument(
        "--inspect",
        action="store_true",
        help="Inspect model configuration",
    )

    parser.add_argument(
        "--diagnostics",
        action="store_true",
        help="Display system diagnostics",
    )

    parser.add_argument(
        "--list-models",
        action="store_true",
        help="List detected local models",
    )

    parser.add_argument(
        "--list-dependencies",
        action="store_true",
        help="List optional dependencies",
    )

    parser.add_argument(
        "--help-extra",
        action="store_true",
        help="Display extended help",
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Reduce terminal output",
    )

    return parser


# ============================================================
# CLI configuration
# ============================================================

def settings_from_arguments(
    args: argparse.Namespace,
) -> tuple[GenerationSettings, ModelSettings]:

    generation = GenerationSettings(
        prompt=args.prompt or "",
        negative_prompt=args.negative_prompt,
        class_id=args.class_id,
        steps=args.steps,
        guidance=args.guidance,
        seed=args.seed,
        width=args.width,
        height=args.height,
        output=args.output,
        image_format=args.format,
        jpeg_quality=args.jpeg_quality,
        preview=args.preview,
        batch_count=args.batch,
        precision=args.precision,
        local_files_only=args.local_files_only,
        save_metadata=not args.no_metadata,
    )

    model = ModelSettings(
        source="",
        source_type="auto",
        revision=args.revision,
        variant=args.variant,
        cache_dir=args.cache_dir,
        local_files_only=args.local_files_only,
    )

    if args.model_dir:

        model.source = args.model_dir
        model.source_type = "local"

    elif args.model_name:

        model.source = args.model_name
        model.source_type = "huggingface"

    elif args.checkpoint:

        model.source = args.checkpoint
        model.source_type = "checkpoint"

    return generation, model


# ============================================================
# CLI configuration import
# ============================================================

def load_cli_configuration(
    path: str,
) -> tuple[GenerationSettings, ModelSettings]:

    manager = ConfigurationManager()

    payload = manager.import_file(path)

    generation = (
        ConfigurationManager.restore_generation(
            payload
        )
    )

    model = (
        ConfigurationManager.restore_model(
            payload
        )
    )

    return generation, model


# ============================================================
# CLI configuration export
# ============================================================

def save_cli_configuration(
    path: str,
    generation: GenerationSettings,
    model: ModelSettings,
) -> None:

    manager = ConfigurationManager()

    destination = manager.export_file(
        path,
        generation,
        model,
    )

    Terminal.success(
        f"Configuration saved: {destination}"
    )


# ============================================================
# CLI model resolution
# ============================================================

def resolve_cli_model(
    args: argparse.Namespace,
    model: ModelSettings,
) -> ModelSettings:

    if model.source:
        return model

    if args.auto_detect:

        models = ModelDiscovery.discover()

        if not models:
            raise RuntimeError(
                "No local Diffusers models were detected."
            )

        model.source = str(models[0])
        model.source_type = "local"

        Terminal.info(
            f"Selected model: {model.source}"
        )

        return model

    raise RuntimeError(
        "Specify --model-dir, --model-name or --auto-detect."
    )


# ============================================================
# CLI model inspection
# ============================================================

def cli_inspect(
    model: ModelSettings,
) -> None:

    if not model.source:
        raise RuntimeError(
            "No model was specified."
        )

    result = ModelDetector.display(
        model.source
    )

    if result.is_diffusers:

        ModelInspector.inspect_diffusers(
            result.path
        )

        ModelInspector.inspect_components(
            result.path
        )

    elif result.is_checkpoint:

        Terminal.warning(
            "Standalone checkpoint detected."
        )

        Terminal.info(
            "Architecture-specific inspection is required."
        )

    else:

        Terminal.warning(
            "Unknown model format."
        )


# ============================================================
# CLI generation
# ============================================================

def cli_generate(
    model: ModelSettings,
    generation: GenerationSettings,
) -> list[Path]:

    generation.validate()

    loader = PipelineLoader(
        model,
        generation,
    )

    pipeline = loader.load()

    try:

        engine = GenerationEngine(
            pipeline,
            model,
            generation,
        )

        return engine.generate_batch()

    finally:

        loader.unload()


# ============================================================
# CLI entry point
# ============================================================

def cli_main(
    args: argparse.Namespace,
) -> int:

    if args.help_extra:
        HelpSystem.overview()
        HelpSystem.command_line()
        return 0

    if args.diagnostics:
        Diagnostics.display()
        return 0

    if args.list_dependencies:
        OptionalDependencies.display()
        return 0

    if args.list_models:
        ModelDiscovery.display()
        return 0

    generation, model = settings_from_arguments(
        args
    )

    if args.config:

        generation, model = load_cli_configuration(
            args.config
        )

        if args.prompt:
            generation.prompt = args.prompt

        if args.class_id is not None:
            generation.class_id = args.class_id

    if args.checkpoint:

        result = ModelDetector.display(
            args.checkpoint
        )

        if result.is_checkpoint:
            Terminal.warning(
                "This checkpoint needs a compatible architecture loader."
            )

        return 0

    model = resolve_cli_model(
        args,
        model,
    )

    if args.inspect:

        cli_inspect(model)
        return 0

    if not generation.prompt.strip():
        raise RuntimeError(
            "A prompt is required. Use --prompt."
        )

    if args.save_config:

        save_cli_configuration(
            args.save_config,
            generation,
            model,
        )

    cli_generate(
        model,
        generation,
    )

    return 0


# ============================================================
# Application startup
# ============================================================

def startup_checks() -> None:

    ensure_directory(CONFIG_DIRECTORY)
    ensure_directory(CACHE_DIRECTORY)

    LOGGER.info(
        f"{APP_NAME} {APP_VERSION} starting."
    )

    LOGGER.info(
        f"Python {sys.version.split()[0]}"
    )

    LOGGER.info(
        f"PyTorch {torch.__version__}"
    )


def shutdown() -> None:

    gc.collect()

    if torch.cuda.is_available():

        try:
            torch.cuda.empty_cache()
        except Exception:
            pass

    LOGGER.info(
        "Application shutdown."
    )


def main() -> int:

    startup_checks()

    parser = create_parser()

    args = parser.parse_args()

    try:

        interactive_requested = (
            len(sys.argv) == 1
        )

        if interactive_requested:

            app = InteractiveApplication()

            app.run()

            return 0

        return cli_main(args)

    except KeyboardInterrupt:

        print()

        Terminal.warning(
            "Interrupted by user."
        )

        return 130

    except Exception as exc:

        Terminal.error(str(exc))

        LOGGER.exception(
            "Fatal application error."
        )

        return 1

    finally:

        shutdown()


# ============================================================
# Script execution
# ============================================================

if __name__ == "__main__":

    sys.exit(main())
