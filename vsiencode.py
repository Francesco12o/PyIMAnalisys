
#!/usr/bin/env python3
"""
VSI Encoder
===========

Converts images and MP4 videos into VSI visual-search containers.

A VSI container is a ZIP-format binary archive using the .vsi extension.

Container structure:

    manifest.json
    itemspec.json
    mediainfo.json
    media/
        frame000001.jpg
        frame000002.jpg
        ...

No audio is extracted, stored, or processed.
"""

import argparse
import cv2
import hashlib
import json
import os
import sys
import zipfile

from datetime import datetime, timezone
from pathlib import Path


VERSION = "0.1.0"
FORMAT_NAME = "VSI"
FORMAT_VERSION = "1.0"

SUPPORTED_IMAGES = {
    ".jpg",
    ".jpeg",
    ".png",
}

SUPPORTED_VIDEOS = {
    ".mp4",
}

FRAME_PREFIX = "frame"
FRAME_DIGITS = 6


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_file(path):
    digest = hashlib.sha256()

    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def json_bytes(data):
    return json.dumps(
        data,
        indent=4,
        ensure_ascii=False
    ).encode("utf-8")


def make_parser():
    parser = argparse.ArgumentParser(
        description="Import images or videos into the VSI visual-search format.",
        epilog=(
            "Examples:\n"
            "  python3 vsiencode.py --insert image.jpg -as image.vsi\n"
            "  python3 vsiencode.py --insert video.mp4 -as video.vsi\n"
            "  python3 vsiencode.py -f --insert video.mp4 -as video.vsi"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="Replace an existing output container."
    )

    parser.add_argument(
        "--insert",
        metavar="FILE",
        required=True,
        help="Input image or MP4 video."
    )

    parser.add_argument(
        "-as",
        "--output-as",
        metavar="FILE",
        required=True,
        help="Output VSI filename."
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {VERSION}"
    )

    return parser


def validate_input(input_path):
    if not input_path.exists():
        raise FileNotFoundError(
            f"Input file does not exist: {input_path}"
        )

    if not input_path.is_file():
        raise ValueError(
            f"Input path is not a regular file: {input_path}"
        )

    extension = input_path.suffix.lower()

    if extension not in SUPPORTED_IMAGES | SUPPORTED_VIDEOS:
        supported = ", ".join(
            sorted(SUPPORTED_IMAGES | SUPPORTED_VIDEOS)
        )

        raise ValueError(
            f"Unsupported input format: {extension or '(no extension)'}\n"
            f"Supported formats: {supported}"
        )

    return extension


def validate_output(output_path, force):
    if output_path.suffix.lower() != ".vsi":
        raise ValueError(
            "Output filename must use the .vsi extension."
        )

    if output_path.exists() and not force:
        raise FileExistsError(
            f"Output already exists: {output_path}\n"
            "Use -f or --force to replace it."
        )

    parent = output_path.parent

    if not parent.exists():
        raise FileNotFoundError(
            f"Output directory does not exist: {parent}"
        )

    if not parent.is_dir():
        raise ValueError(
            f"Output parent is not a directory: {parent}"
        )


def encode_image(input_path):
    image = cv2.imread(
        str(input_path),
        cv2.IMREAD_UNCHANGED
    )

    if image is None:
        raise ValueError(
            f"OpenCV could not decode image: {input_path}"
        )

    success, encoded = cv2.imencode(
        ".png" if input_path.suffix.lower() == ".png" else ".jpg",
        image,
        (
            [cv2.IMWRITE_PNG_COMPRESSION, 3]
            if input_path.suffix.lower() == ".png"
            else [cv2.IMWRITE_JPEG_QUALITY, 95]
        )
    )

    if not success:
        raise RuntimeError(
            "Could not encode input image."
        )

    height, width = image.shape[:2]

    channels = (
        1 if len(image.shape) == 2
        else image.shape[2]
    )

    extension = (
        ".png" if input_path.suffix.lower() == ".png"
        else ".jpg"
    )

    return {
        "data": encoded.tobytes(),
        "filename": f"{FRAME_PREFIX}{1:0{FRAME_DIGITS}d}{extension}",
        "index": 1,
        "timestamp": 0.0,
        "width": width,
        "height": height,
        "channels": channels,
        "format": extension.lstrip(".").upper()
    }


def encode_video(input_path):
    capture = cv2.VideoCapture(str(input_path))

    if not capture.isOpened():
        raise ValueError(
            f"Could not open video: {input_path}"
        )

    fps = capture.get(cv2.CAP_PROP_FPS)
    total_frames = int(
        capture.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    width = int(
        capture.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    if fps <= 0:
        fps = 0.0

    frames = []
    frame_index = 0

    try:
        while True:
            success, frame = capture.read()

            if not success:
                break

            frame_index += 1

            encoded_success, encoded = cv2.imencode(
                ".jpg",
                frame,
                [cv2.IMWRITE_JPEG_QUALITY, 95]
            )

            if not encoded_success:
                raise RuntimeError(
                    f"Failed to encode video frame {frame_index}."
                )

            timestamp = (
                (frame_index - 1) / fps
                if fps > 0
                else 0.0
            )

            frames.append({
                "data": encoded.tobytes(),
                "filename": (
                    f"{FRAME_PREFIX}"
                    f"{frame_index:0{FRAME_DIGITS}d}.jpg"
                ),
                "index": frame_index,
                "timestamp": round(timestamp, 6),
                "width": frame.shape[1],
                "height": frame.shape[0],
                "channels": (
                    1 if len(frame.shape) == 2
                    else frame.shape[2]
                ),
                "format": "JPEG"
            })

            if frame_index % 100 == 0:
                print(
                    f"\rExtracted {frame_index} frames...",
                    end="",
                    flush=True
                )

    finally:
        capture.release()

    if frame_index:
        print()

    if not frames:
        raise ValueError(
            "The video contains no readable frames."
        )

    return {
        "frames": frames,
        "fps": fps,
        "total_frames_reported": total_frames,
        "width": width,
        "height": height,
        "duration": (
            frame_index / fps
            if fps > 0
            else 0.0
        )
    }


def build_image_metadata(input_path, frame):
    return {
        "source": input_path.name,
        "source_type": "image",
        "source_extension": input_path.suffix.lower(),
        "source_size": input_path.stat().st_size,
        "source_sha256": sha256_file(input_path),
        "width": frame["width"],
        "height": frame["height"],
        "channels": frame["channels"],
        "frame_count": 1,
        "fps": None,
        "duration": 0.0,
        "audio": False,
        "created_at": utc_now()
    }


def build_video_metadata(input_path, video):
    return {
        "source": input_path.name,
        "source_type": "video",
        "source_extension": input_path.suffix.lower(),
        "source_size": input_path.stat().st_size,
        "source_sha256": sha256_file(input_path),
        "width": video["width"],
        "height": video["height"],
        "fps": video["fps"],
        "duration": round(video["duration"], 6),
        "frame_count": len(video["frames"]),
        "reported_frame_count": video["total_frames_reported"],
        "audio": False,
        "created_at": utc_now()
    }


def build_itemspec(frames, media_info):
    items = []

    for frame in frames:
        items.append({
            "id": frame["index"],
            "path": f"media/{frame['filename']}",
            "type": "image",
            "format": frame["format"],
            "width": frame["width"],
            "height": frame["height"],
            "channels": frame["channels"],
            "timestamp": frame["timestamp"],
            "sha256": sha256_bytes(frame["data"]),
            "size": len(frame["data"])
        })

    return {
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "item_type": "visual_frame",
        "total_items": len(items),
        "source_type": media_info["source_type"],
        "items": items
    }


def build_manifest(media_info, itemspec):
    return {
        "format": FORMAT_NAME,
        "format_version": FORMAT_VERSION,
        "encoder": "vsiencode.py",
        "encoder_version": VERSION,
        "container_type": "visual_search",
        "created_at": utc_now(),
        "source": media_info["source"],
        "source_type": media_info["source_type"],
        "item_count": itemspec["total_items"],
        "media_directory": "media/",
        "metadata": [
            "itemspec.json",
            "mediainfo.json"
        ],
        "audio_included": False
    }


def write_container(output_path, frames, media_info):
    itemspec = build_itemspec(
        frames,
        media_info
    )

    manifest = build_manifest(
        media_info,
        itemspec
    )

    with zipfile.ZipFile(
        output_path,
        mode="w",
        compression=zipfile.ZIP_STORED,
        allowZip64=True
    ) as archive:

        archive.writestr(
            "manifest.json",
            json_bytes(manifest)
        )

        archive.writestr(
            "itemspec.json",
            json_bytes(itemspec)
        )

        archive.writestr(
            "mediainfo.json",
            json_bytes(media_info)
        )

        for position, frame in enumerate(frames, start=1):
            archive.writestr(
                f"media/{frame['filename']}",
                frame["data"]
            )

            if position % 100 == 0:
                print(
                    f"\rWriting container: {position}/{len(frames)}",
                    end="",
                    flush=True
                )

    if len(frames) >= 100:
        print()


def verify_container(output_path, expected_frames):
    if not zipfile.is_zipfile(output_path):
        raise RuntimeError(
            "Output verification failed: invalid ZIP-based VSI container."
        )

    with zipfile.ZipFile(output_path, "r") as archive:
        names = set(archive.namelist())

        required = {
            "manifest.json",
            "itemspec.json",
            "mediainfo.json"
        }

        missing = required - names

        if missing:
            raise RuntimeError(
                f"Container is missing required files: {missing}"
            )

        manifest = json.loads(
            archive.read("manifest.json")
        )

        itemspec = json.loads(
            archive.read("itemspec.json")
        )

        if manifest["format"] != FORMAT_NAME:
            raise RuntimeError(
                "Invalid VSI format identifier."
            )

        if itemspec["total_items"] != expected_frames:
            raise RuntimeError(
                "Frame count verification failed."
            )

        stored_frames = sum(
            1 for name in names
            if name.startswith("media/")
        )

        if stored_frames != expected_frames:
            raise RuntimeError(
                "Stored frame count verification failed."
            )

        for item in itemspec["items"]:
            if item["path"] not in names:
                raise RuntimeError(
                    f"Missing media frame: {item['path']}"
                )


def print_summary(output_path, media_info, frames):
    output_size = output_path.stat().st_size

    print()
    print("=" * 52)
    print("VSI ENCODING COMPLETED")
    print("=" * 52)
    print(f"Output:       {output_path}")
    print(f"Source:       {media_info['source']}")
    print(f"Type:         {media_info['source_type']}")
    print(f"Frames:       {len(frames)}")

    if media_info["source_type"] == "video":
        print(f"Resolution:   {media_info['width']}x{media_info['height']}")
        print(f"FPS:          {media_info['fps']}")
        print(f"Duration:     {media_info['duration']:.3f}s")
    else:
        print(
            f"Resolution:   "
            f"{frames[0]['width']}x{frames[0]['height']}"
        )

    print(f"Audio:        Not included")
    print(f"Container:    ZIP-based VSI")
    print(f"Compression:  Stored")
    print(f"Size:         {output_size:,} bytes")
    print("=" * 52)


def main():
    parser = make_parser()
    args = parser.parse_args()

    input_path = Path(args.insert)
    output_path = Path(args.output_as)

    try:
        extension = validate_input(input_path)

        validate_output(
            output_path,
            args.force
        )

        print("VSI Encoder")
        print(f"Input:  {input_path}")
        print(f"Output: {output_path}")
        print()

        if extension in SUPPORTED_IMAGES:
            frame = encode_image(input_path)
            frames = [frame]

            media_info = build_image_metadata(
                input_path,
                frame
            )

        elif extension in SUPPORTED_VIDEOS:
            video = encode_video(input_path)
            frames = video["frames"]

            media_info = build_video_metadata(
                input_path,
                video
            )

        else:
            raise ValueError(
                "Unsupported input format."
            )

        print(f"Prepared {len(frames)} visual frame(s).")

        write_container(
            output_path,
            frames,
            media_info
        )

        verify_container(
            output_path,
            len(frames)
        )

        print_summary(
            output_path,
            media_info,
            frames
        )

        return 0

    except KeyboardInterrupt:
        print("\nEncoding interrupted.", file=sys.stderr)

        if output_path.exists():
            output_path.unlink()

        return 130

    except Exception as error:
        print(
            f"\nVSI Encoder Error: {error}",
            file=sys.stderr
        )

        if output_path.exists():
            output_path.unlink()

        return 1


if __name__ == "__main__":
    sys.exit(main())
