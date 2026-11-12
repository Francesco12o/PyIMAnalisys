
#!/usr/bin/env python3
"""
ImgAnalisys v0.1.0
Image and Video Analysis Toolkit

Supported formats:
    JPG, JPEG, PNG, MP4

Features:
    - OCR image-to-text conversion
    - HEX binary inspection
    - ASCII art conversion
    - Image and video metadata
    - Pixel inspection
    - Image statistics
    - Video frame sampling
    - Frame extraction
    - Interactive terminal interface
    - Batch processing

Dependencies:
    OpenCV
    NumPy

Optional:
    Tesseract OCR executable

No package installation is performed by this program.
"""

import argparse
import os
import sys
import cv2
import numpy as np
import subprocess
import shutil
import json
import time
import textwrap
from pathlib import Path
from datetime import datetime


# ============================================================
# APPLICATION CONFIGURATION
# ============================================================

APP_NAME = "ImgAnalisys"
APP_VERSION = "0.1.0"
APP_DESCRIPTION = "Image and Video Analysis Toolkit"

IMAGE_FORMATS = (".jpg", ".jpeg", ".png")
VIDEO_FORMATS = (".mp4",)

SUPPORTED_FORMATS = IMAGE_FORMATS + VIDEO_FORMATS

DEFAULT_ASCII_WIDTH = 100
DEFAULT_FRAME_STEP = 30
DEFAULT_MAX_FRAMES = 10
DEFAULT_HEX_LIMIT = 512

ASCII_RAMP = "@%#*+=-:. "

VERSION_BANNER = f"""
============================================================
                    {APP_NAME}
============================================================
                  {APP_DESCRIPTION}
                       Version {APP_VERSION}
============================================================
"""


# ============================================================
# TERMINAL OUTPUT
# ============================================================

class Terminal:

    RESET = "\033[0m"
    BOLD = "\033[1m"
    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    CYAN = "\033[96m"
    WHITE = "\033[97m"
    GRAY = "\033[90m"

    @staticmethod
    def color(text, color):
        return f"{color}{text}{Terminal.RESET}"

    @staticmethod
    def title(text):
        print()
        print(Terminal.color("=" * 60, Terminal.CYAN))
        print(Terminal.color(text.center(60), Terminal.BOLD))
        print(Terminal.color("=" * 60, Terminal.CYAN))

    @staticmethod
    def success(text):
        print(Terminal.color("[OK] ", Terminal.GREEN) + str(text))

    @staticmethod
    def error(text):
        print(Terminal.color("[ERROR] ", Terminal.RED) + str(text))

    @staticmethod
    def warning(text):
        print(Terminal.color("[WARNING] ", Terminal.YELLOW) + str(text))

    @staticmethod
    def info(text):
        print(Terminal.color("[INFO] ", Terminal.BLUE) + str(text))

    @staticmethod
    def separator():
        print(Terminal.color("-" * 60, Terminal.GRAY))

    @staticmethod
    def pause():
        try:
            input("\nPress ENTER to continue...")
        except (EOFError, KeyboardInterrupt):
            pass


# ============================================================
# GENERAL UTILITIES
# ============================================================

def get_file_size(path):
    return os.path.getsize(path)


def format_bytes(size):
    units = ["B", "KB", "MB", "GB", "TB"]

    value = float(size)

    for unit in units:
        if value < 1024 or unit == units[-1]:
            return f"{value:.2f} {unit}"

        value /= 1024

    return f"{value:.2f} TB"


def validate_file(path):
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"File does not exist: {path}")

    if not path.is_file():
        raise ValueError(f"Not a regular file: {path}")

    extension = path.suffix.lower()

    if extension not in SUPPORTED_FORMATS:
        raise ValueError(
            f"Unsupported format: {extension or 'unknown'}"
        )

    return path


def is_image(path):
    return Path(path).suffix.lower() in IMAGE_FORMATS


def is_video(path):
    return Path(path).suffix.lower() in VIDEO_FORMATS


def timestamp():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def safe_input(message):
    try:
        return input(message).strip()
    except (EOFError, KeyboardInterrupt):
        return ""


# ============================================================
# IMAGE LOADING ENGINE
# ============================================================

class ImageLoader:

    @staticmethod
    def load(path):
        path = validate_file(path)

        if not is_image(path):
            raise ValueError("The supplied file is not an image.")

        image = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)

        if image is None:
            raise RuntimeError("OpenCV could not decode the image.")

        return image

    @staticmethod
    def dimensions(image):
        height, width = image.shape[:2]
        return width, height

    @staticmethod
    def channels(image):
        if len(image.shape) == 2:
            return 1

        return image.shape[2]

    @staticmethod
    def grayscale(image):
        if len(image.shape) == 2:
            return image

        if image.shape[2] == 4:
            return cv2.cvtColor(
                image,
                cv2.COLOR_BGRA2GRAY
            )

        return cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

    @staticmethod
    def resize(image, width=None, height=None):
        original_height, original_width = image.shape[:2]

        if width is None and height is None:
            return image

        if width is not None and height is None:
            ratio = width / original_width
            height = int(original_height * ratio)

        elif height is not None and width is None:
            ratio = height / original_height
            width = int(original_width * ratio)

        return cv2.resize(
            image,
            (int(width), int(height)),
            interpolation=cv2.INTER_AREA
        )


# ============================================================
# VIDEO LOADING ENGINE
# ============================================================

class VideoLoader:

    def __init__(self, path):
        self.path = validate_file(path)

        if not is_video(self.path):
            raise ValueError("The supplied file is not an MP4 video.")

        self.capture = cv2.VideoCapture(str(self.path))

        if not self.capture.isOpened():
            raise RuntimeError("Could not open video.")

        self.fps = self.capture.get(cv2.CAP_PROP_FPS)
        self.frame_count = int(
            self.capture.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        self.width = int(
            self.capture.get(cv2.CAP_PROP_FRAME_WIDTH)
        )

        self.height = int(
            self.capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
        )

    def duration(self):
        if self.fps <= 0:
            return 0

        return self.frame_count / self.fps

    def get_frame(self, frame_number):
        self.capture.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_number
        )

        success, frame = self.capture.read()

        if not success:
            return None

        return frame

    def sampled_frames(self, step=DEFAULT_FRAME_STEP,
                       maximum=DEFAULT_MAX_FRAMES):

        if step < 1:
            raise ValueError("Frame step must be at least 1.")

        count = 0

        for frame_number in range(0, self.frame_count, step):
            if maximum and count >= maximum:
                break

            frame = self.get_frame(frame_number)

            if frame is not None:
                timestamp_seconds = (
                    frame_number / self.fps
                    if self.fps > 0 else 0
                )

                yield frame_number, timestamp_seconds, frame
                count += 1

    def release(self):
        if self.capture is not None:
            self.capture.release()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.release()


# ============================================================
# METADATA ENGINE
# ============================================================

class MetadataEngine:

    @staticmethod
    def image_info(path):
        image = ImageLoader.load(path)

        width, height = ImageLoader.dimensions(image)
        channels = ImageLoader.channels(image)

        info = {
            "filename": Path(path).name,
            "format": Path(path).suffix.lower(),
            "width": width,
            "height": height,
            "channels": channels,
            "shape": list(image.shape),
            "dtype": str(image.dtype),
            "file_size": get_file_size(path),
            "file_size_formatted": format_bytes(
                get_file_size(path)
            ),
        }

        return info

    @staticmethod
    def video_info(path):
        with VideoLoader(path) as video:

            duration = video.duration()

            return {
                "filename": Path(path).name,
                "format": ".mp4",
                "width": video.width,
                "height": video.height,
                "fps": video.fps,
                "frame_count": video.frame_count,
                "duration_seconds": duration,
                "duration_formatted": (
                    f"{duration:.2f} seconds"
                ),
                "file_size": get_file_size(path),
                "file_size_formatted": format_bytes(
                    get_file_size(path)
                ),
            }

    @staticmethod
    def print_info(info):
        Terminal.title("MEDIA INFORMATION")

        for key, value in info.items():
            print(
                f"{Terminal.color(key.replace('_', ' ').title(), Terminal.CYAN):<35} "
                f"{value}"
            )

        Terminal.separator()


# ============================================================
# HEX ENGINE
# ============================================================

class HexEngine:

    @staticmethod
    def read(path, limit=DEFAULT_HEX_LIMIT, offset=0):
        validate_file(path)

        if offset < 0:
            raise ValueError("Offset cannot be negative.")

        if limit < 0:
            raise ValueError("Limit cannot be negative.")

        with open(path, "rb") as file:
            file.seek(offset)

            if limit == 0:
                return file.read()

            return file.read(limit)

    @staticmethod
    def hexdump(data, start_offset=0, columns=16):
        if columns < 1:
            raise ValueError("Columns must be positive.")

        lines = []

        for index in range(0, len(data), columns):
            chunk = data[index:index + columns]

            hexadecimal = " ".join(
                f"{byte:02X}" for byte in chunk
            )

            ascii_text = "".join(
                chr(byte)
                if 32 <= byte <= 126
                else "."
                for byte in chunk
            )

            offset = start_offset + index

            lines.append(
                f"{offset:08X}  "
                f"{hexadecimal:<{columns * 3}} "
                f"|{ascii_text}|"
            )

        return "\n".join(lines)

    @staticmethod
    def inspect(path, limit=DEFAULT_HEX_LIMIT, offset=0):
        data = HexEngine.read(path, limit, offset)

        Terminal.title("HEX INSPECTION")

        print(f"File: {path}")
        print(f"Offset: {offset}")
        print(f"Bytes displayed: {len(data)}")

        print()

        print(
            HexEngine.hexdump(
                data,
                start_offset=offset
            )
        )

        print()

        if limit and len(data) == limit:
            Terminal.warning(
                "Output is limited. Increase --hex-limit "
                "to inspect more bytes."
            )

        return data


# ============================================================
# ASCII CONVERSION ENGINE
# ============================================================

class ASCIIEngine:

    @staticmethod
    def convert(image, width=DEFAULT_ASCII_WIDTH,
                invert=False, ramp=ASCII_RAMP):

        if width < 1:
            raise ValueError("ASCII width must be positive.")

        if not ramp:
            raise ValueError("ASCII ramp cannot be empty.")

        grayscale = ImageLoader.grayscale(image)

        height, original_width = grayscale.shape

        ratio = height / original_width

        output_height = max(
            1,
            int(width * ratio * 0.48)
        )

        resized = cv2.resize(
            grayscale,
            (width, output_height),
            interpolation=cv2.INTER_AREA
        )

        if invert:
            resized = 255 - resized

        values = resized.astype(np.float32)

        indexes = (
            values * (len(ramp) - 1) / 255
        ).astype(np.int32)

        lines = []

        for row in indexes:
            lines.append(
                "".join(ramp[index] for index in row)
            )

        return "\n".join(lines)

    @staticmethod
    def print_ascii(image, width=DEFAULT_ASCII_WIDTH,
                    invert=False):

        Terminal.title("ASCII IMAGE")

        print(
            ASCIIEngine.convert(
                image,
                width=width,
                invert=invert
            )
        )

    @staticmethod
    def save_ascii(image, output, width=DEFAULT_ASCII_WIDTH,
                   invert=False):

        result = ASCIIEngine.convert(
            image,
            width=width,
            invert=invert
        )

        with open(output, "w", encoding="utf-8") as file:
            file.write(result)

        Terminal.success(f"ASCII saved to {output}")


# ============================================================
# OCR ENGINE
# ============================================================

class OCREngine:

    @staticmethod
    def available():
        return shutil.which("tesseract") is not None

    @staticmethod
    def recognize(image, language="eng"):
        executable = shutil.which("tesseract")

        if executable is None:
            raise RuntimeError(
                "Tesseract OCR is not available. "
                "OCR requires an installed Tesseract executable."
            )

        if len(image.shape) == 2:
            prepared = image
        else:
            prepared = ImageLoader.grayscale(image)

        prepared = cv2.GaussianBlur(
            prepared,
            (3, 3),
            0
        )

        success, encoded = cv2.imencode(
            ".png",
            prepared
        )

        if not success:
            raise RuntimeError("Could not encode image for OCR.")

        command = [
            executable,
            "stdin",
            "stdout",
            "-l",
            language,
        ]

        process = subprocess.run(
            command,
            input=encoded.tobytes(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120
        )

        if process.returncode != 0:
            error = process.stderr.decode(
                "utf-8",
                errors="replace"
            )

            raise RuntimeError(
                f"Tesseract failed: {error.strip()}"
            )

        return process.stdout.decode(
            "utf-8",
            errors="replace"
        )

    @staticmethod
    def print_text(text):
        Terminal.title("OCR RESULT")

        if not text.strip():
            Terminal.warning("No text was detected.")
            return

        print(text)


# ============================================================
# PIXEL INSPECTION ENGINE
# ============================================================

class PixelEngine:

    @staticmethod
    def inspect(image, x, y):
        height, width = image.shape[:2]

        if x < 0 or y < 0:
            raise ValueError("Coordinates cannot be negative.")

        if x >= width or y >= height:
            raise ValueError(
                f"Coordinates outside image boundaries "
                f"({width}x{height})."
            )

        pixel = image[y, x]

        if isinstance(pixel, np.ndarray):
            values = pixel.tolist()
        else:
            values = int(pixel)

        return {
            "x": x,
            "y": y,
            "pixel": values,
            "dtype": str(image.dtype),
        }

    @staticmethod
    def print_pixel(image, x, y):
        result = PixelEngine.inspect(image, x, y)

        Terminal.title("PIXEL INSPECTION")

        for key, value in result.items():
            print(f"{key}: {value}")


# ============================================================
# IMAGE STATISTICS ENGINE
# ============================================================

class StatisticsEngine:

    @staticmethod
    def analyze(image):
        grayscale = ImageLoader.grayscale(image)

        return {
            "minimum": int(np.min(grayscale)),
            "maximum": int(np.max(grayscale)),
            "mean": float(np.mean(grayscale)),
            "median": float(np.median(grayscale)),
            "standard_deviation": float(
                np.std(grayscale)
            ),
            "brightness": float(
                np.mean(grayscale)
            ),
            "pixel_count": int(grayscale.size),
            "unique_values": int(
                len(np.unique(grayscale))
            ),
        }

    @staticmethod
    def print_statistics(image):
        results = StatisticsEngine.analyze(image)

        Terminal.title("IMAGE STATISTICS")

        for key, value in results.items():
            if isinstance(value, float):
                value = f"{value:.4f}"

            print(f"{key.replace('_', ' ').title()}: {value}")


# ============================================================
# FRAME EXTRACTION ENGINE
# ============================================================

class FrameExtractor:

    @staticmethod
    def extract(path, output_directory,
                step=DEFAULT_FRAME_STEP,
                maximum=DEFAULT_MAX_FRAMES):

        os.makedirs(output_directory, exist_ok=True)

        extracted = 0

        with VideoLoader(path) as video:

            for frame_number, seconds, frame in (
                video.sampled_frames(step, maximum)
            ):

                filename = (
                    f"frame_{frame_number:08d}.jpg"
                )

                destination = os.path.join(
                    output_directory,
                    filename
                )

                success = cv2.imwrite(
                    destination,
                    frame
                )

                if success:
                    extracted += 1

                    print(
                        f"Extracted {filename} "
                        f"at {seconds:.2f}s"
                    )

        Terminal.success(
            f"Extracted {extracted} frames."
        )

        return extracted


# ============================================================
# VIDEO ANALYSIS OPERATIONS
# ============================================================

class VideoAnalyzer:

    @staticmethod
    def ascii_video(path, width=DEFAULT_ASCII_WIDTH,
                    step=DEFAULT_FRAME_STEP,
                    maximum=DEFAULT_MAX_FRAMES):

        with VideoLoader(path) as video:

            for frame_number, seconds, frame in (
                video.sampled_frames(step, maximum)
            ):

                Terminal.title(
                    f"FRAME {frame_number} | {seconds:.2f}s"
                )

                print(
                    ASCIIEngine.convert(
                        frame,
                        width=width
                    )
                )

    @staticmethod
    def ocr_video(path, language="eng",
                  step=DEFAULT_FRAME_STEP,
                  maximum=DEFAULT_MAX_FRAMES):

        with VideoLoader(path) as video:

            for frame_number, seconds, frame in (
                video.sampled_frames(step, maximum)
            ):

                Terminal.title(
                    f"OCR FRAME {frame_number} | {seconds:.2f}s"
                )

                text = OCREngine.recognize(
                    frame,
                    language
                )

                if text.strip():
                    print(text)
                else:
                    Terminal.warning(
                        "No text detected in this frame."
                    )


# ============================================================
# ANALYSIS DISPATCHER
# ============================================================

class AnalysisEngine:

    @staticmethod
    def run(path, operation, args):
        path = validate_file(path)

        Terminal.info(f"Input: {path}")
        Terminal.info(f"Operation: {operation}")

        if operation == "info":
            if is_image(path):
                info = MetadataEngine.image_info(path)
            else:
                info = MetadataEngine.video_info(path)

            MetadataEngine.print_info(info)

        elif operation == "hex":
            HexEngine.inspect(
                path,
                limit=args.hex_limit,
                offset=args.offset
            )

        elif operation == "ascii":

            if is_image(path):
                image = ImageLoader.load(path)

                ASCIIEngine.print_ascii(
                    image,
                    width=args.width,
                    invert=args.invert
                )

            else:
                VideoAnalyzer.ascii_video(
                    path,
                    width=args.width,
                    step=args.frame_step,
                    maximum=args.max_frames
                )

        elif operation == "text":

            if is_image(path):
                image = ImageLoader.load(path)

                text = OCREngine.recognize(
                    image,
                    language=args.language
                )

                OCREngine.print_text(text)

            else:
                VideoAnalyzer.ocr_video(
                    path,
                    language=args.language,
                    step=args.frame_step,
                    maximum=args.max_frames
                )

        elif operation == "stats":

            if not is_image(path):
                raise ValueError(
                    "Statistics currently support images only."
                )

            image = ImageLoader.load(path)
            StatisticsEngine.print_statistics(image)

        elif operation == "pixel":

            if not is_image(path):
                raise ValueError(
                    "Pixel inspection currently supports images only."
                )

            image = ImageLoader.load(path)

            PixelEngine.print_pixel(
                image,
                args.x,
                args.y
            )

        elif operation == "frames":

            if not is_video(path):
                raise ValueError(
                    "Frame extraction requires an MP4 file."
                )

            FrameExtractor.extract(
                path,
                args.output,
                step=args.frame_step,
                maximum=args.max_frames
            )

        else:
            raise ValueError(
                f"Unknown operation: {operation}"
            )


# ============================================================
# INTERACTIVE TERMINAL
# ============================================================

class InteractiveInterface:

    MENU = [
        "Image or video information",
        "Image-to-text OCR",
        "HEX inspection",
        "ASCII conversion",
        "Image statistics",
        "Pixel inspection",
        "Extract video frames",
        "Exit",
    ]

    @staticmethod
    def choose_file():
        path = safe_input("\nEnter image or video path: ")

        if not path:
            return None

        try:
            return validate_file(path)
        except Exception as error:
            Terminal.error(error)
            return None

    @staticmethod
    def choose_operation():
        Terminal.title("IMGANALISYS INTERACTIVE MODE")

        for index, item in enumerate(
            InteractiveInterface.MENU,
            start=1
        ):
            print(f"  [{index}] {item}")

        Terminal.separator()

        choice = safe_input("Select operation: ")

        if not choice.isdigit():
            return None

        choice = int(choice)

        if choice < 1 or choice > len(
            InteractiveInterface.MENU
        ):
            return None

        return choice

    @staticmethod
    def execute():
        while True:

            choice = InteractiveInterface.choose_operation()

            if choice == 8:
                Terminal.success("Exiting ImgAnalisys.")
                break

            if choice is None:
                Terminal.warning("Invalid selection.")
                continue

            path = InteractiveInterface.choose_file()

            if path is None:
                Terminal.pause()
                continue

            try:

                if choice == 1:
                    operation = "info"

                elif choice == 2:
                    operation = "text"

                elif choice == 3:
                    operation = "hex"

                elif choice == 4:
                    operation = "ascii"

                elif choice == 5:
                    operation = "stats"

                elif choice == 6:
                    operation = "pixel"

                else:
                    operation = "frames"

                arguments = argparse.Namespace(
                    hex_limit=DEFAULT_HEX_LIMIT,
                    offset=0,
                    width=DEFAULT_ASCII_WIDTH,
                    invert=False,
                    frame_step=DEFAULT_FRAME_STEP,
                    max_frames=DEFAULT_MAX_FRAMES,
                    language="eng",
                    x=0,
                    y=0,
                    output="extracted_frames",
                )

                if operation == "pixel":
                    x = safe_input("Pixel X coordinate: ")
                    y = safe_input("Pixel Y coordinate: ")

                    if not x.isdigit() or not y.isdigit():
                        Terminal.error("Invalid coordinates.")
                        Terminal.pause()
                        continue

                    arguments.x = int(x)
                    arguments.y = int(y)

                if operation == "frames":
                    output = safe_input(
                        "Output directory [extracted_frames]: "
                    )

                    if output:
                        arguments.output = output

                AnalysisEngine.run(
                    path,
                    operation,
                    arguments
                )

            except KeyboardInterrupt:
                Terminal.warning("Operation interrupted.")

            except Exception as error:
                Terminal.error(error)

            Terminal.pause()


# ============================================================
# COMMAND-LINE ARGUMENTS
# ============================================================

def create_parser():
    parser = argparse.ArgumentParser(
        prog="imganalisys.py",
        description=APP_DESCRIPTION,
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=textwrap.dedent("""
        Examples:

          python3 imganalisys.py --info image.jpg

          python3 imganalisys.py --text image.png

          python3 imganalisys.py --hex image.jpg

          python3 imganalisys.py --hex video.mp4 --hex-limit 4096

          python3 imganalisys.py --ascii image.jpeg

          python3 imganalisys.py --ascii video.mp4 --frame-step 60

          python3 imganalisys.py --stats image.png

          python3 imganalisys.py --pixel image.jpg --x 100 --y 200

          python3 imganalisys.py --frames video.mp4 --output frames

          python3 imganalisys.py --interactive
        """)
    )

    operations = parser.add_mutually_exclusive_group()

    operations.add_argument(
        "--info",
        metavar="FILE",
        help="Display media information."
    )

    operations.add_argument(
        "--text",
        metavar="FILE",
        help="Extract text using OCR."
    )

    operations.add_argument(
        "--hex",
        metavar="FILE",
        help="Inspect file bytes in hexadecimal."
    )

    operations.add_argument(
        "--ascii",
        metavar="FILE",
        help="Convert images or video frames to ASCII."
    )

    operations.add_argument(
        "--stats",
        metavar="FILE",
        help="Analyze image statistics."
    )

    operations.add_argument(
        "--pixel",
        metavar="FILE",
        help="Inspect a pixel at X and Y."
    )

    operations.add_argument(
        "--frames",
        metavar="FILE",
        help="Extract sampled frames from an MP4."
    )

    operations.add_argument(
        "--interactive",
        action="store_true",
        help="Launch interactive terminal mode."
    )

    parser.add_argument(
        "--width",
        type=int,
        default=DEFAULT_ASCII_WIDTH,
        help="ASCII output width."
    )

    parser.add_argument(
        "--invert",
        action="store_true",
        help="Invert ASCII brightness."
    )

    parser.add_argument(
        "--hex-limit",
        type=int,
        default=DEFAULT_HEX_LIMIT,
        help="Maximum HEX bytes. Use 0 for unlimited."
    )

    parser.add_argument(
        "--offset",
        type=int,
        default=0,
        help="Starting byte offset for HEX inspection."
    )

    parser.add_argument(
        "--frame-step",
        type=int,
        default=DEFAULT_FRAME_STEP,
        help="Number of video frames between samples."
    )

    parser.add_argument(
        "--max-frames",
        type=int,
        default=DEFAULT_MAX_FRAMES,
        help="Maximum sampled video frames. Use 0 for all."
    )

    parser.add_argument(
        "--language",
        default="eng",
        help="Tesseract OCR language."
    )

    parser.add_argument(
        "--x",
        type=int,
        default=0,
        help="Pixel X coordinate."
    )

    parser.add_argument(
        "--y",
        type=int,
        default=0,
        help="Pixel Y coordinate."
    )

    parser.add_argument(
        "--output",
        default="extracted_frames",
        help="Frame extraction output directory."
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"{APP_NAME} {APP_VERSION}"
    )

    return parser


# ============================================================
# APPLICATION ENTRY POINT
# ============================================================

def main():
    print(
        Terminal.color(
            VERSION_BANNER,
            Terminal.CYAN
        )
    )

    parser = create_parser()
    args = parser.parse_args()

    if args.interactive:
        InteractiveInterface.execute()
        return 0

    selected = [
        ("info", args.info),
        ("text", args.text),
        ("hex", args.hex),
        ("ascii", args.ascii),
        ("stats", args.stats),
        ("pixel", args.pixel),
        ("frames", args.frames),
    ]

    operation = None
    path = None

    for name, value in selected:
        if value is not None:
            operation = name
            path = value
            break

    if operation is None:
        parser.print_help()
        return 0

    try:
        AnalysisEngine.run(
            path,
            operation,
            args
        )

        return 0

    except KeyboardInterrupt:
        Terminal.warning("Operation interrupted.")
        return 130

    except Exception as error:
        Terminal.error(error)
        return 1


# ============================================================
# PYTHON EXECUTION GUARD
# ============================================================

if __name__ == "__main__":
    sys.exit(main())
