#!/usr/bin/env python3
"""
PyIMAnalisys 0.2.0 - OrbitABC
QR2TXT: QR Code to Text

Requirements:
    OpenCV 5.x
    NumPy

Features:
    - Image QR scanning
    - Video QR scanning
    - Webcam QR scanning
    - Multiple QR code detection
    - Text extraction
    - URL detection
    - Optional text output file
    - Optional annotated output image
"""

import argparse
import sys
import cv2
import numpy as np
from pathlib import Path
from datetime import datetime


class QR2TXT:

    def __init__(self):
        self.detector = cv2.QRCodeDetector()
        self.detected = set()

    def decode(self, image):
        if image is None or image.size == 0:
            return []

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

        attempts = [
            image,
            gray,
            cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC),
            cv2.resize(gray, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC),
            cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
            cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 5)
        ]

        for candidate in attempts:
            try:
                success, decoded, points, _ = self.detector.detectAndDecodeMulti(candidate)
                if success and decoded:
                    results = [
                        (text, points[i] if points is not None else None)
                        for i, text in enumerate(decoded) if text
                    ]
                    if results:
                        return results
            except cv2.error:
                pass

            try:
                text, points, _ = self.detector.detectAndDecode(candidate)
                if text:
                    return [(text, points)]
            except cv2.error:
                pass

        return []

    def process(self, image, frame_number=None):
        results = self.decode(image)

        for text, points in results:

            if points is not None:
                polygon = np.asarray(points, dtype=np.int32)

                if polygon.ndim == 3:
                    polygon = polygon.reshape((-1, 2))

                cv2.polylines(
                    image,
                    [polygon],
                    True,
                    (0, 255, 0),
                    3
                )

            if text not in self.detected:
                self.detected.add(text)

                prefix = (
                    f"[FRAME {frame_number}]"
                    if frame_number is not None
                    else "[QR]"
                )

                print(f"\n{prefix} QR CODE DETECTED")
                print(f"Text: {text}")

                if self.is_url(text):
                    print("Type: URL")
                else:
                    print("Type: TEXT")

        return image, results

    def scan_image(self, path, save_image=False):
        image = cv2.imread(str(path))

        if image is None:
            raise RuntimeError(f"Cannot read image: {path}")

        print("[QR2TXT] Image scanning started.")

        annotated, results = self.process(image)

        if save_image:
            output = Path(path).stem + "_qr_result.jpg"
            cv2.imwrite(output, annotated)
            print(f"[QR2TXT] Saved: {output}")

        return results

    def scan_video(self, path):
        capture = cv2.VideoCapture(str(path))

        if not capture.isOpened():
            raise RuntimeError(f"Cannot open video: {path}")

        print("[QR2TXT] Video scanning started.")

        frame_number = 0

        while True:
            success, frame = capture.read()

            if not success:
                break

            frame_number += 1
            self.process(frame, frame_number)

        capture.release()

        print(f"\n[QR2TXT] Frames processed: {frame_number}")

    def scan_camera(self, index=0):
        capture = cv2.VideoCapture(index)

        if not capture.isOpened():
            raise RuntimeError("Cannot open camera.")

        print("[QR2TXT] Camera scanning started.")
        print("[QR2TXT] Press Q or ESC to stop.")

        while True:
            success, frame = capture.read()

            if not success:
                break

            annotated, _ = self.process(frame)

            cv2.imshow("PyIMAnalisys QR2TXT", annotated)

            key = cv2.waitKey(1) & 0xFF

            if key in (ord("q"), 27):
                break

        capture.release()
        cv2.destroyAllWindows()

    def save_text(self, output):
        with open(output, "w", encoding="utf-8") as file:
            for text in sorted(self.detected):
                file.write(text + "\n")

        print(f"[QR2TXT] Text saved to: {output}")


def main():
    parser = argparse.ArgumentParser(
        description="PyIMAnalisys QR2TXT - QR Code to Text"
    )

    mode = parser.add_mutually_exclusive_group(required=True)

    mode.add_argument("-I", "--image", help="Scan an image")
    mode.add_argument("-V", "--video", help="Scan a video")
    mode.add_argument(
        "--camera",
        action="store_true",
        help="Scan using webcam"
    )

    parser.add_argument(
        "-o", "--output",
        help="Save extracted text to a file"
    )

    parser.add_argument(
        "--save-image",
        action="store_true",
        help="Save annotated image"
    )

    parser.add_argument(
        "--camera-index",
        type=int,
        default=0
    )

    args = parser.parse_args()

    scanner = QR2TXT()

    try:
        if args.image:
            scanner.scan_image(args.image, args.save_image)

        elif args.video:
            scanner.scan_video(args.video)

        elif args.camera:
            scanner.scan_camera(args.camera_index)

        if args.output:
            scanner.save_text(args.output)

        if not scanner.detected:
            print("\n[QR2TXT] No QR codes detected.")

    except KeyboardInterrupt:
        print("\n[QR2TXT] Interrupted.")

    except Exception as error:
        print(f"[QR2TXT] ERROR: {error}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())
