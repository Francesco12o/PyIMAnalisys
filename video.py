#!/usr/bin/env python3
"""
EMG Multimedia Container
CLI-only media importer for the Vision engine.

Supported input:
    JPG, JPEG, PNG
    MP4, M4V, MPEG, MPG, MPEG4

Output:
    EMG archive containing the original media and metadata.

No third-party Python dependencies beyond OpenCV and the standard library.
"""

import argparse
import hashlib
import json
import os
import shutil
import sys
import time
import zipfile

from datetime import datetime, timezone
from pathlib import Path

VERSION = "1.0.0"
FORMAT = "EMG"
FORMAT_VERSION = 1

IMAGE_FORMATS = {".jpg", ".jpeg", ".png"}
VIDEO_FORMATS = {".mp4", ".m4v", ".mpeg", ".mpg", ".mpeg4"}
SUPPORTED_FORMATS = IMAGE_FORMATS | VIDEO_FORMATS


class EMGError(Exception):
    pass


def log(message, level="INFO"):
    stamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp}] [{level}] {message}", flush=True)


def calculate_hash(path):
    digest = hashlib.sha256()

    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)

    return digest.hexdigest()


def get_media_info(path):
    import cv2

    capture = cv2.VideoCapture(str(path))

    if not capture.isOpened():
        raise EMGError("OpenCV could not inspect the media file.")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    capture.release()

    return {
        "width": width,
        "height": height,
        "fps": fps if fps > 0 else None,
        "frame_count": frames if frames > 0 else None,
        "duration_seconds": (
            frames / fps if frames > 0 and fps > 0 else None
        ),
    }


def inspect_image(path):
    import cv2

    image = cv2.imread(str(path))

    if image is None:
        raise EMGError("OpenCV could not decode this image.")

    height, width = image.shape[:2]

    return {
        "width": width,
        "height": height,
        "channels": int(image.shape[2]) if image.ndim == 3 else 1,
    }


def validate_input(path):
    if not path.exists():
        raise EMGError(f"Input does not exist: {path}")

    if not path.is_file():
        raise EMGError("Input must be a regular file.")

    extension = path.suffix.lower()

    if extension not in SUPPORTED_FORMATS:
        raise EMGError(
            f"Unsupported input extension: {extension}"
        )

    if path.stat().st_size == 0:
        raise EMGError("Input file is empty.")

    return extension


def create_container(source, destination, mute=False, force=False):
    source = source.resolve()
    destination = destination.resolve()

    extension = validate_input(source)

    if source == destination:
        raise EMGError("Input and output paths must be different.")

    if destination.exists() and not force:
        raise EMGError(
            f"Output already exists: {destination}. Use --force to replace it."
        )

    if destination.suffix.lower() != ".emg":
        raise EMGError("Output filename must end in .emg.")

    destination.parent.mkdir(parents=True, exist_ok=True)

    log(f"Input: {source.name}")
    log(f"Detected format: {extension}")
    log(f"File size: {source.stat().st_size:,} bytes")

    if extension in IMAGE_FORMATS:
        media_type = "image"
        media_info = inspect_image(source)
    else:
        media_type = "video"
        media_info = get_media_info(source)

    log(f"Media type: {media_type}")
    log(f"Resolution: {media_info['width']}x{media_info['height']}")

    if media_type == "video":
        log(f"FPS: {media_info['fps']}")
        log(f"Frames: {media_info['frame_count']}")

    log("Calculating SHA-256...")
    checksum = calculate_hash(source)

    manifest = {
        "format": FORMAT,
        "format_version": FORMAT_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "converter_version": VERSION,
        "media_type": media_type,
        "source_name": source.name,
        "source_extension": extension,
        "source_sha256": checksum,
        "source_size": source.stat().st_size,
        "mute": bool(mute),
        "audio_policy": "muted" if mute else "preserve",
        "media": media_info,
    }

    temporary = destination.with_name(
        destination.name + ".tmp"
    )

    try:
        log("Creating EMG container...")

        with zipfile.ZipFile(
            temporary,
            mode="w",
            compression=zipfile.ZIP_STORED,
            allowZip64=True,
        ) as archive:
            archive.write(source, "media/" + source.name)

            archive.writestr(
                "manifest.json",
                json.dumps(manifest, indent=4),
            )

        if destination.exists():
            destination.unlink()

        temporary.replace(destination)

    except Exception:
        if temporary.exists():
            temporary.unlink()
        raise

    log("Container created successfully.", "SUCCESS")
    log(f"Output: {destination}")
    log(f"SHA-256: {checksum}")
    log(f"Audio policy: {'MUTED' if mute else 'PRESERVED'}")
    log("EMG import complete.", "SUCCESS")


def parse_arguments():
    parser = argparse.ArgumentParser(
        prog="video.py",
        description="Import media into the EMG multimedia format.",
        epilog="Example: python3 video.py --insert input.mp4 -as input.emg",
    )

    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Replace an existing output container.",
    )

    parser.add_argument(
        "--insert",
        required=True,
        metavar="FILE",
        help="Input image or video.",
    )

    parser.add_argument(
        "-as",
        "--output-as",
        required=True,
        metavar="FILE",
        help="Output EMG filename.",
    )

    parser.add_argument(
        "--mute",
        action="store_true",
        help="Mark the media as muted for Vision output.",
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {VERSION}",
    )

    return parser.parse_args()


def main():
    args = parse_arguments()

    try:
        create_container(
            Path(args.insert),
            Path(args.output_as),
            mute=args.mute,
            force=args.force,
        )

    except KeyboardInterrupt:
        log("Operation cancelled.", "WARNING")
        return 130

    except (EMGError, OSError, zipfile.BadZipFile) as error:
        log(str(error), "ERROR")
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
