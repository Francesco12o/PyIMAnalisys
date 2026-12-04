#!/usr/bin/env python3
"""
ASL2TXT
PyIMAnalisys 0.2.0 - OrbitABC

OpenCV 5 DNN + NumPy
26-class ASL alphabet recognition.

Usage:
    python3 asl2txt.py -I uploads/image.jpg
    python3 asl2txt.py -V uploads/video.mp4
    python3 asl2txt.py -I uploads/video.mp4 -rawtext
    python3 asl2txt.py -V uploads/video.mp4 -espeak
    python3 asl2txt.py --camera
"""

import argparse
import os
import sys
import time
import shutil
import subprocess

from pathlib import Path
from collections import deque

import cv2
import numpy as np


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent

MODEL = ROOT / "models/sign_language/american/asl_cnn_model.onnx"
LABELS = ROOT / "models/sign_language/american/class_names.txt"

INPUT_SIZE = 96

VIDEO_EXTENSIONS = {
    ".mp4", ".avi", ".mov", ".mkv",
    ".webm", ".mpeg", ".mpg", ".m4v"
}

LETTERS = list("abcdefghijklmnopqrstuvwxyz")


# ============================================================
# TERMINAL
# ============================================================

def info(message):
    print(f"[ASL2TXT] {message}")


def error(message):
    print(f"[ERROR] {message}", file=sys.stderr)


# ============================================================
# MODEL
# ============================================================

class ASLModel:

    def __init__(self, model_path, labels_path):

        if not Path(model_path).is_file():
            raise FileNotFoundError(
                f"ONNX model not found: {model_path}"
            )

        if not Path(labels_path).is_file():
            raise FileNotFoundError(
                f"Labels not found: {labels_path}"
            )

        self.labels = [
            x.strip().lower()
            for x in Path(labels_path).read_text(
                encoding="utf-8"
            ).replace("\n", "").split(",")
            if x.strip()
        ]

        if len(self.labels) != 26:
            raise ValueError(
                f"Expected 26 labels, received {len(self.labels)}"
            )

        info("Loading ONNX model using OpenCV DNN...")

        self.net = cv2.dnn.readNetFromONNX(str(model_path))

        if self.net.empty():
            raise RuntimeError("Could not load ONNX model.")

        info("ONNX model loaded successfully.")
        info(f"Classes: {len(self.labels)}")

    def predict(self, image):

        if image.shape != (INPUT_SIZE, INPUT_SIZE, 3):
            raise ValueError(
                f"Expected 96x96x3 input, got {image.shape}"
            )

        tensor = image.astype(np.float32)
        tensor = np.expand_dims(tensor, axis=0)

        self.net.setInput(tensor)

        output = self.net.forward()

        scores = np.asarray(output, dtype=np.float32).reshape(-1)

        if len(scores) != len(self.labels):
            raise RuntimeError(
                f"Expected 26 outputs, received {len(scores)}"
            )

        # Softmax
        scores -= np.max(scores)

        probabilities = np.exp(scores)
        probabilities /= np.sum(probabilities)

        index = int(np.argmax(probabilities))

        return (
            self.labels[index],
            float(probabilities[index])
        )


# ============================================================
# OPENCV-ONLY PREPROCESSING FALLBACK
# ============================================================

def preprocess_frame(frame):

    """
    Experimental preprocessing.

    Extracts a foreground hand-like region using image
    segmentation and converts it to a 96x96 RGB tensor.

    This does NOT reproduce MediaPipe landmark preprocessing.
    """

    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    height, width = image.shape[:2]

    # Focus on the central region.
    margin_x = int(width * 0.15)
    margin_y = int(height * 0.10)

    image = image[
        margin_y:height - margin_y,
        margin_x:width - margin_x
    ]

    if image.size == 0:
        return None

    # Resize while preserving proportions.
    h, w = image.shape[:2]

    scale = 180 / max(h, w)

    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))

    resized = cv2.resize(
        image,
        (new_w, new_h),
        interpolation=cv2.INTER_AREA
    )

    canvas = np.zeros((180, 180, 3), dtype=np.uint8)

    x = (180 - new_w) // 2
    y = (180 - new_h) // 2

    canvas[y:y + new_h, x:x + new_w] = resized

    # Model input.
    result = cv2.resize(
        canvas,
        (INPUT_SIZE, INPUT_SIZE),
        interpolation=cv2.INTER_AREA
    )

    return result


# ============================================================
# TEMPORAL RECOGNITION
# ============================================================

class TextDecoder:

    def __init__(self, history=8, threshold=0.75, hold=8):

        self.history = deque(maxlen=history)

        self.threshold = threshold
        self.hold = hold

        self.text = ""
        self.last_letter = None
        self.streak = 0

    def update(self, letter, confidence):

        if confidence < self.threshold:
            self.history.clear()
            self.streak = 0
            return False

        self.history.append(letter)

        if not self.history:
            return False

        stable = max(
            set(self.history),
            key=self.history.count
        )

        if stable == self.last_letter:
            self.streak += 1
        else:
            self.last_letter = stable
            self.streak = 1

        if self.streak >= self.hold:
            if not self.text or self.text[-1] != stable.upper():
                self.text += stable.upper()
                return True

        return False

    def space(self):
        if self.text and not self.text.endswith(" "):
            self.text += " "

        self.last_letter = None
        self.streak = 0

    def backspace(self):
        self.text = self.text[:-1]
        self.last_letter = None
        self.streak = 0

    def clear(self):
        self.text = ""
        self.last_letter = None
        self.streak = 0


# ============================================================
# IMAGE RECOGNITION
# ============================================================

def recognize_image(path, model, args):

    frame = cv2.imread(str(path))

    if frame is None:
        raise RuntimeError(f"Cannot read image: {path}")

    processed = preprocess_frame(frame)

    if processed is None:
        raise RuntimeError("Image preprocessing failed.")

    letter, confidence = model.predict(processed)

    accepted = confidence >= args.confidence

    result = letter.upper() if accepted else ""

    if not args.rawtext:
        print("Prediction:", result or "Unknown")
        print(f"Confidence: {confidence * 100:.2f}%")

    if args.display:
        preview = frame.copy()

        cv2.putText(
            preview,
            f"ASL: {result or 'Unknown'}",
            (20, 45),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0) if accepted else (0, 0, 255),
            2
        )

        cv2.imshow("ASL2TXT Image", preview)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return result


# ============================================================
# VIDEO RECOGNITION
# ============================================================

def recognize_video(source, model, args):

    capture = cv2.VideoCapture(source)

    if not capture.isOpened():
        raise RuntimeError(f"Cannot open video: {source}")

    decoder = TextDecoder(
        history=args.smoothing,
        threshold=args.confidence,
        hold=args.hold
    )

    fps = capture.get(cv2.CAP_PROP_FPS)

    if not fps or fps <= 0:
        fps = 25

    delay = max(1, int(1000 / fps))

    info("Video recognition started.")

    while True:

        success, frame = capture.read()

        if not success:
            break

        if args.mirror:
            frame = cv2.flip(frame, 1)

        processed = preprocess_frame(frame)

        if processed is None:
            continue

        letter, confidence = model.predict(processed)

        decoder.update(letter, confidence)

        cv2.putText(
            frame,
            f"Prediction: {letter.upper()}",
            (15, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            2
        )

        cv2.putText(
            frame,
            f"Confidence: {confidence * 100:.1f}%",
            (15, 75),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (255, 255, 255),
            2
        )

        cv2.putText(
            frame,
            f"Text: {decoder.text[-45:]}",
            (15, frame.shape[0] - 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        if args.display:

            cv2.imshow("ASL2TXT Video", frame)

            key = cv2.waitKey(delay) & 0xFF

            if key == ord("q") or key == 27:
                break

            elif key == ord(" "):
                decoder.space()

            elif key == ord("c"):
                decoder.clear()

            elif key in (8, 127):
                decoder.backspace()

        else:
            time.sleep(1 / fps)

    capture.release()
    cv2.destroyAllWindows()

    if not args.rawtext:
        print("\nRecognized text:", decoder.text)

    return decoder.text


# ============================================================
# ESPEAK
# ============================================================

def speak(text, voice):

    if not text.strip():
        return

    executable = (
        shutil.which("espeak-ng")
        or shutil.which("espeak")
    )

    if not executable:
        error("eSpeak is not installed.")
        print(text)
        return

    subprocess.run(
        [executable, "-v", voice, text],
        check=False
    )


# ============================================================
# ARGUMENTS
# ============================================================

def arguments():

    parser = argparse.ArgumentParser(
        description="ASL2TXT - OpenCV 5 ONNX recognition"
    )

    source = parser.add_mutually_exclusive_group()

    source.add_argument(
        "-I",
        "--input",
        help="Input image or video"
    )

    source.add_argument(
        "-V",
        "--video",
        help="Video input"
    )

    parser.add_argument(
        "--camera",
        action="store_true",
        help="Use webcam"
    )

    parser.add_argument(
        "-rawtext",
        action="store_true",
        help="Print plain recognized text"
    )

    parser.add_argument(
        "-espeak",
        action="store_true",
        help="Speak recognized text"
    )

    parser.add_argument(
        "--voice",
        default="en-us"
    )

    parser.add_argument(
        "--confidence",
        type=float,
        default=0.75
    )

    parser.add_argument(
        "--smoothing",
        type=int,
        default=8
    )

    parser.add_argument(
        "--hold",
        type=int,
        default=8
    )

    parser.add_argument(
        "--camera-index",
        type=int,
        default=0
    )

    parser.add_argument(
        "--no-display",
        action="store_true"
    )

    parser.add_argument(
        "--no-mirror",
        dest="mirror",
        action="store_false"
    )

    parser.add_argument(
        "--model",
        default=str(MODEL)
    )

    parser.add_argument(
        "--labels",
        default=str(LABELS)
    )

    return parser.parse_args()


# ============================================================
# MAIN
# ============================================================

def main():

    args = arguments()

    if not 0 <= args.confidence <= 1:
        sys.exit("Confidence must be between 0 and 1.")

    if args.smoothing < 1 or args.hold < 1:
        sys.exit("Smoothing and hold must be positive.")

    args.display = not args.no_display

    model = ASLModel(
        args.model,
        args.labels
    )

    source = args.video or args.input

    if args.camera:
        source = args.camera_index

    if source is None:
        source = args.camera_index
        info("No input supplied. Starting webcam.")

    if isinstance(source, str):

        path = Path(source)

        if not path.is_file():
            sys.exit(f"Input file does not exist: {source}")

        if path.suffix.lower() not in VIDEO_EXTENSIONS:
            result = recognize_image(
                path,
                model,
                args
            )
        else:
            result = recognize_video(
                str(path),
                model,
                args
            )

    else:
        result = recognize_video(
            source,
            model,
            args
        )

    if args.rawtext:
        print(result)

    if args.espeak:
        speak(result, args.voice)


if __name__ == "__main__":
    try:
        main()

    except KeyboardInterrupt:
        print("\nASL2TXT interrupted.")

    except Exception as exc:
        error(str(exc))
        sys.exit(1)
