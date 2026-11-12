
#!/usr/bin/env python3
"""
VSFind
======

Visual object search for VSI containers.

Uses OpenCV DNN and a YOLO26 ONNX model.

Searches:
    - A single .vsi file
    - Multiple .vsi files
    - Directories containing .vsi files

VSI contents:
    manifest.json
    itemspec.json
    mediainfo.json
    media/frame000001.jpg
    ...

No audio processing is performed.
"""

import argparse
import json
import sys
import zipfile

from pathlib import Path

import cv2
import numpy as np


VERSION = "0.1.0"

DEFAULT_MODEL = "models/yolo/yolo26x.onnx"
INPUT_SIZE = 640


def make_parser():
    parser = argparse.ArgumentParser(
        description="Search VSI visual containers using YOLO object detection.",
        epilog=(
            "Examples:\n"
            "  python3 vsfind.py --insert video.vsi\n"
            "  python3 vsfind.py --insert video.vsi --search person\n"
            "  python3 vsfind.py --insert ./videos --search car\n"
            "  python3 vsfind.py --insert video.vsi --class-id 67\n"
            "  python3 vsfind.py --insert video.vsi --names classes.json --search phone\n"
            "  python3 vsfind.py --insert video.vsi --conf 0.60\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter
    )

    parser.add_argument(
        "--insert",
        metavar="PATH",
        required=True,
        help="Input VSI file or directory containing VSI files."
    )

    parser.add_argument(
        "--search",
        metavar="TEXT",
        help="Search for an object by class name."
    )

    parser.add_argument(
        "--class-id",
        type=int,
        help="Search for a specific numeric model class ID."
    )

    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        metavar="FILE",
        help=f"YOLO ONNX model. Default: {DEFAULT_MODEL}"
    )

    parser.add_argument(
        "--names",
        metavar="FILE",
        help="Class vocabulary in JSON or TXT format."
    )

    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        metavar="VALUE",
        help="Minimum confidence from 0.0 to 1.0. Default: 0.25."
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=0,
        metavar="N",
        help="Maximum number of results. 0 means unlimited."
    )

    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively search directories for VSI files."
    )

    parser.add_argument(
        "--output",
        metavar="FILE",
        help="Save search results as JSON."
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {VERSION}"
    )

    return parser


def load_names(path):
    if path is None:
        return {}

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Class vocabulary not found: {path}"
        )

    text = path.read_text(encoding="utf-8")

    if path.suffix.lower() == ".json":
        data = json.loads(text)

        if isinstance(data, list):
            return {
                index: str(name)
                for index, name in enumerate(data)
            }

        if isinstance(data, dict):
            result = {}

            for key, value in data.items():
                try:
                    result[int(key)] = str(value)
                except (TypeError, ValueError):
                    continue

            return result

        raise ValueError(
            "JSON vocabulary must contain a list or dictionary."
        )

    return {
        index: line.strip()
        for index, line in enumerate(text.splitlines())
        if line.strip()
    }


def discover_vsi(path, recursive):
    if not path.exists():
        raise FileNotFoundError(
            f"Input does not exist: {path}"
        )

    if path.is_file():
        if path.suffix.lower() != ".vsi":
            raise ValueError(
                "Input file must have the .vsi extension."
            )

        return [path]

    if not path.is_dir():
        raise ValueError(
            "Input must be a VSI file or directory."
        )

    iterator = (
        path.rglob("*.vsi")
        if recursive
        else path.glob("*.vsi")
    )

    files = sorted(
        item for item in iterator
        if item.is_file()
    )

    if not files:
        raise FileNotFoundError(
            f"No VSI containers found in: {path}"
        )

    return files


def load_model(model_path):
    model_path = Path(model_path)

    if not model_path.is_file():
        raise FileNotFoundError(
            f"YOLO model not found: {model_path}"
        )

    print(f"Loading model: {model_path}")

    net = cv2.dnn.readNetFromONNX(
        str(model_path),
        cv2.dnn.ENGINE_NEW
    )

    if net.empty():
        raise RuntimeError(
            "OpenCV loaded an empty neural network."
        )

    print("Model loaded successfully.")

    return net


def read_vsi(path):
    if not zipfile.is_zipfile(path):
        raise ValueError(
            "File is not a valid ZIP-based VSI container."
        )

    with zipfile.ZipFile(path, "r") as archive:
        names = set(archive.namelist())

        required = {
            "manifest.json",
            "itemspec.json",
            "mediainfo.json"
        }

        missing = required - names

        if missing:
            raise ValueError(
                f"Invalid VSI container. Missing: {', '.join(sorted(missing))}"
            )

        manifest = json.loads(
            archive.read("manifest.json")
        )

        itemspec = json.loads(
            archive.read("itemspec.json")
        )

        mediainfo = json.loads(
            archive.read("mediainfo.json")
        )

        if manifest.get("format") != "VSI":
            raise ValueError(
                "Unrecognized container format."
            )

        items = itemspec.get("items", [])

        if not isinstance(items, list):
            raise ValueError(
                "Invalid VSI itemspec."
            )

        for item in items:
            member = item.get("path")

            if not isinstance(member, str):
                continue

            if member not in names:
                raise ValueError(
                    f"Missing frame in VSI: {member}"
                )

            image_data = archive.read(member)

            image = cv2.imdecode(
                np.frombuffer(image_data, dtype=np.uint8),
                cv2.IMREAD_COLOR
            )

            if image is None:
                print(
                    f"Warning: cannot decode {member}",
                    file=sys.stderr
                )
                continue

            yield {
                "image": image,
                "frame": item.get("id", 0),
                "timestamp": item.get("timestamp", 0.0),
                "path": member,
                "width": item.get("width", image.shape[1]),
                "height": item.get("height", image.shape[0])
            }


def detect(net, image, confidence_threshold):
    height, width = image.shape[:2]

    blob = cv2.dnn.blobFromImage(
        image,
        scalefactor=1.0 / 255.0,
        size=(INPUT_SIZE, INPUT_SIZE),
        swapRB=True,
        crop=False
    )

    net.setInput(blob)

    output = net.forward()

    output = np.asarray(output)

    if output.ndim == 3:
        output = output[0]

    if output.ndim != 2 or output.shape[1] < 6:
        raise RuntimeError(
            f"Unexpected YOLO output shape: {output.shape}"
        )

    detections = []

    scale_x = width / INPUT_SIZE
    scale_y = height / INPUT_SIZE

    for row in output:
        x1, y1, x2, y2, confidence, class_id = row[:6]

        confidence = float(confidence)

        if confidence < confidence_threshold:
            continue

        class_id = int(class_id)

        # Handle normalized coordinates if the model returns them.
        if max(abs(x1), abs(y1), abs(x2), abs(y2)) <= 1.5:
            x1 *= width
            x2 *= width
            y1 *= height
            y2 *= height
        else:
            x1 *= scale_x
            x2 *= scale_x
            y1 *= scale_y
            y2 *= scale_y

        x1 = max(0, min(width, int(x1)))
        y1 = max(0, min(height, int(y1)))
        x2 = max(0, min(width, int(x2)))
        y2 = max(0, min(height, int(y2)))

        if x2 <= x1 or y2 <= y1:
            continue

        detections.append({
            "class_id": class_id,
            "confidence": confidence,
            "bbox": [x1, y1, x2, y2]
        })

    return detections


def class_matches(detection, names, search, class_id):
    detected_id = detection["class_id"]

    if class_id is not None:
        return detected_id == class_id

    if search is None:
        return True

    label = names.get(
        detected_id,
        f"class_{detected_id}"
    )

    return search.lower() in label.lower()


def class_label(class_id, names):
    return names.get(
        class_id,
        f"class_{class_id}"
    )


def search_container(
    path,
    net,
    names,
    search,
    class_id,
    confidence_threshold,
    limit,
    results
):
    print()
    print(f"Scanning: {path}")

    frame_count = 0
    detection_count = 0
    match_count = 0

    for frame in read_vsi(path):
        frame_count += 1

        detections = detect(
            net,
            frame["image"],
            confidence_threshold
        )

        detection_count += len(detections)

        for detection in detections:
            if not class_matches(
                detection,
                names,
                search,
                class_id
            ):
                continue

            label = class_label(
                detection["class_id"],
                names
            )

            result = {
                "container": str(path),
                "frame": frame["frame"],
                "timestamp": frame["timestamp"],
                "media_path": frame["path"],
                "class_id": detection["class_id"],
                "class_name": label,
                "confidence": round(
                    detection["confidence"],
                    6
                ),
                "bbox": detection["bbox"]
            }

            results.append(result)
            match_count += 1

            x1, y1, x2, y2 = detection["bbox"]

            print(
                f"  MATCH: {label} "
                f"(ID {detection['class_id']}) "
                f"| {detection['confidence']:.2%} "
                f"| frame {frame['frame']} "
                f"| {frame['timestamp']:.3f}s "
                f"| box [{x1}, {y1}, {x2}, {y2}]"
            )

            if limit > 0 and len(results) >= limit:
                print()
                print("Result limit reached.")
                return frame_count, detection_count, match_count, True

        if frame_count % 25 == 0:
            print(
                f"\r  Processed {frame_count} frames...",
                end="",
                flush=True
            )

    if frame_count >= 25:
        print()

    print(
        f"  Frames: {frame_count} | "
        f"Detections: {detection_count} | "
        f"Matches: {match_count}"
    )

    return frame_count, detection_count, match_count, False


def save_results(path, results):
    output = {
        "format": "VSFind",
        "version": VERSION,
        "total_matches": len(results),
        "results": results
    }

    Path(path).write_text(
        json.dumps(
            output,
            indent=4,
            ensure_ascii=False
        ),
        encoding="utf-8"
    )

    print(f"JSON results saved: {path}")


def main():
    parser = make_parser()
    args = parser.parse_args()

    if not 0.0 <= args.conf <= 1.0:
        parser.error("--conf must be between 0.0 and 1.0.")

    if args.limit < 0:
        parser.error("--limit cannot be negative.")

    if args.class_id is not None and args.class_id < 0:
        parser.error("--class-id cannot be negative.")

    if args.search is not None and args.class_id is not None:
        parser.error(
            "Use --search or --class-id, not both."
        )

    try:
        input_path = Path(args.insert)

        containers = discover_vsi(
            input_path,
            args.recursive
        )

        names = load_names(args.names)

        if args.search and not names:
            raise ValueError(
                "--search requires a class vocabulary. "
                "Provide one using --names."
            )

        net = load_model(args.model)

        print()
        print("=" * 58)
        print("VSFind Visual Search")
        print("=" * 58)
        print(f"Containers: {len(containers)}")
        print(f"Confidence: {args.conf:.0%}")

        if args.search:
            print(f"Search:     {args.search}")
        elif args.class_id is not None:
            print(f"Class ID:   {args.class_id}")
        else:
            print("Search:     All detected classes")

        print("=" * 58)

        results = []

        total_frames = 0
        total_detections = 0

        for container in containers:
            frames, detections, matches, stopped = search_container(
                container,
                net,
                names,
                args.search,
                args.class_id,
                args.conf,
                args.limit,
                results
            )

            total_frames += frames
            total_detections += detections

            if stopped:
                break

        print()
        print("=" * 58)
        print("VSFind Search Summary")
        print("=" * 58)
        print(f"Containers scanned: {len(containers)}")
        print(f"Frames processed:   {total_frames}")
        print(f"Detections found:   {total_detections}")
        print(f"Matching results:   {len(results)}")
        print("=" * 58)

        if args.output:
            save_results(
                args.output,
                results
            )

        return 0

    except KeyboardInterrupt:
        print("\nSearch interrupted.")
        return 130

    except Exception as error:
        print(
            f"\nVSFind Error: {error}",
            file=sys.stderr
        )
        return 1


if __name__ == "__main__":
    sys.exit(main())
