#!/usr/bin/env python3
"""
PyPortable Vision Engine
========================

CLI-only image and video analysis.

Input:
    .emg containers produced by video.py

Models:
    models/handpose/palm_detection_mediapipe_2023feb.onnx
    models/handpose/handpose_estimation_mediapipe_2023feb.onnx
    models/face/face_detection_yunet_2023mar.onnx
    models/yolo/yolo26x.onnx (optional)

Features:
    - MediaPipe hand landmarks (21 points)
    - YuNet face detection and tracking
    - YOLO26 ONNX object detection
    - Persistent IDs using IoU tracking
    - Timestamp overlay
    - Image and video output
    - FFmpeg audio preservation
    - --mute output option

Inference uses OpenCV DNN.
"""

import argparse
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

from datetime import datetime
from pathlib import Path

import cv2
import numpy as np


VERSION = "1.0.0"

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "models"

PALM_MODEL = MODELS / "handpose" / "palm_detection_mediapipe_2023feb.onnx"
HAND_MODEL = MODELS / "handpose" / "handpose_estimation_mediapipe_2023feb.onnx"
FACE_MODEL = MODELS / "face" / "face_detection_yunet_2023mar.onnx"
YOLO_MODEL = MODELS / "yolo" / "yolo26x.onnx"

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
VIDEO_EXTENSIONS = {".mp4", ".m4v", ".mpeg", ".mpg", ".mpeg4"}

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

COLORS = [
    (70, 220, 100),
    (255, 170, 50),
    (220, 80, 220),
    (50, 200, 240),
    (240, 220, 50),
    (150, 120, 255),
]


class VisionError(Exception):
    pass


def log(message, level="INFO"):
    stamp = datetime.now().strftime("%H:%M:%S")
    print(f"[{stamp}] [{level}] {message}", flush=True)


def require_file(path, description):
    if not path.is_file():
        raise VisionError(f"Missing {description}: {path}")


def clamp(value, low, high):
    return max(low, min(high, value))


def sigmoid(value):
    value = np.clip(value, -80, 80)
    return 1.0 / (1.0 + np.exp(-value))


def box_iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b

    ix1 = max(ax1, bx1)
    iy1 = max(ay1, by1)
    ix2 = min(ax2, bx2)
    iy2 = min(ay2, by2)

    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)

    intersection = iw * ih
    area_a = max(0.0, ax2 - ax1) * max(0.0, ay2 - ay1)
    area_b = max(0.0, bx2 - bx1) * max(0.0, by2 - by1)

    union = area_a + area_b - intersection

    if union <= 0:
        return 0.0

    return intersection / union


def center_distance(a, b):
    ax = (a[0] + a[2]) * 0.5
    ay = (a[1] + a[3]) * 0.5
    bx = (b[0] + b[2]) * 0.5
    by = (b[1] + b[3]) * 0.5

    return math.hypot(ax - bx, ay - by)


class ObjectTracker:
    """Simple persistent-ID tracker based on IoU and center distance."""

    def __init__(self, threshold=0.20, max_missing=20):
        self.threshold = threshold
        self.max_missing = max_missing
        self.next_id = 1
        self.tracks = {}

    def update(self, detections):
        """
        detections:
            list of dictionaries containing:
            box, label, confidence
        """

        unmatched = set(self.tracks.keys())
        output = []

        for detection in detections:
            box = detection["box"]
            label = detection.get("label", "object")

            best_id = None
            best_score = -1.0

            for track_id in unmatched:
                track = self.tracks[track_id]

                if track["label"] != label:
                    continue

                overlap = box_iou(box, track["box"])
                distance = center_distance(box, track["box"])

                score = overlap

                if overlap < self.threshold and distance > 100:
                    continue

                score += max(0.0, 1.0 - distance / 250.0) * 0.15

                if score > best_score:
                    best_score = score
                    best_id = track_id

            if best_id is None:
                best_id = self.next_id
                self.next_id += 1

                self.tracks[best_id] = {
                    "box": box,
                    "label": label,
                    "missing": 0,
                }
            else:
                self.tracks[best_id]["box"] = box
                self.tracks[best_id]["missing"] = 0
                unmatched.discard(best_id)

            output.append({
                **detection,
                "id": best_id,
            })

        for track_id in list(self.tracks.keys()):
            if track_id in unmatched:
                self.tracks[track_id]["missing"] += 1

                if self.tracks[track_id]["missing"] > self.max_missing:
                    del self.tracks[track_id]

        return output


def make_palm_anchors():
    """
    Generate the 2016 MediaPipe palm detector anchor centers.

    The detector uses:
        24x24 feature map, 2 anchors per location
        12x12 feature map, 6 anchors per location
    """

    anchors = []

    for grid, count in ((24, 2), (12, 6)):
        for y in range(grid):
            for x in range(grid):
                for _ in range(count):
                    anchors.append([
                        (x + 0.5) / grid,
                        (y + 0.5) / grid,
                    ])

    return np.asarray(anchors, dtype=np.float32)


class PalmDetector:
    def __init__(self, model_path):
        require_file(model_path, "palm detection model")

        self.net = cv2.dnn.readNet(str(model_path))
        self.anchors = make_palm_anchors()
        self.input_size = 192
        self.score_threshold = 0.55
        self.nms_threshold = 0.30

    def detect(self, frame):
        height, width = frame.shape[:2]

        ratio = min(
            self.input_size / width,
            self.input_size / height,
        )

        resized_width = int(width * ratio)
        resized_height = int(height * ratio)

        resized = cv2.resize(
            frame,
            (resized_width, resized_height),
        )

        pad_left = (self.input_size - resized_width) // 2
        pad_top = (self.input_size - resized_height) // 2

        padded = cv2.copyMakeBorder(
            resized,
            pad_top,
            self.input_size - resized_height - pad_top,
            pad_left,
            self.input_size - resized_width - pad_left,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )

        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        blob = rgb.astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0)

        self.net.setInput(blob)
        outputs = self.net.forward(
            self.net.getUnconnectedOutLayersNames()
        )

        if len(outputs) < 2:
            raise VisionError("Unexpected palm model output.")

        boxes = outputs[0][0]
        scores = sigmoid(outputs[1][0].reshape(-1))

        count = min(len(boxes), len(self.anchors))

        boxes = boxes[:count]
        scores = scores[:count]
        anchors = self.anchors[:count]

        selected = np.where(scores >= self.score_threshold)[0]

        if len(selected) == 0:
            return []

        detections = []

        for index in selected:
            delta = boxes[index]

            center = (
                delta[:2] / self.input_size + anchors[index]
            ) * max(width, height)

            size = (
                delta[2:4] / self.input_size
            ) * max(width, height)

            x1 = center[0] - size[0] / 2
            y1 = center[1] - size[1] / 2
            x2 = center[0] + size[0] / 2
            y2 = center[1] + size[1] / 2

            landmarks = (
                delta[4:18].reshape(7, 2)
                / self.input_size
                + anchors[index]
            ) * max(width, height)

            landmarks[:, 0] -= pad_left / ratio
            landmarks[:, 1] -= pad_top / ratio

            x1 -= pad_left / ratio
            x2 -= pad_left / ratio
            y1 -= pad_top / ratio
            y2 -= pad_top / ratio

            detections.append({
                "box": [
                    float(x1), float(y1),
                    float(x2), float(y2),
                ],
                "landmarks": landmarks,
                "confidence": float(scores[index]),
            })

        return self._nms(detections)

    def _nms(self, detections):
        detections.sort(
            key=lambda item: item["confidence"],
            reverse=True,
        )

        selected = []

        while detections:
            current = detections.pop(0)
            selected.append(current)

            detections = [
                item for item in detections
                if box_iou(
                    current["box"],
                    item["box"],
                ) < self.nms_threshold
            ]

        return selected


class HandPose:
    """MediaPipe-style 21-landmark hand estimator."""

    def __init__(self, model_path):
        require_file(model_path, "hand landmark model")

        self.net = cv2.dnn.readNet(str(model_path))
        self.input_size = 224
        self.confidence_threshold = 0.60

    def _crop(self, frame, palm):
        height, width = frame.shape[:2]

        points = np.asarray(palm["box"], dtype=np.float32)
        x1, y1, x2, y2 = points

        center = np.array([
            (x1 + x2) / 2,
            (y1 + y2) / 2,
        ])

        size = max(x2 - x1, y2 - y1) * 4.0

        left = int(center[0] - size / 2)
        top = int(center[1] - size / 2)
        right = int(center[0] + size / 2)
        bottom = int(center[1] + size / 2)

        left = clamp(left, 0, width)
        right = clamp(right, 0, width)
        top = clamp(top, 0, height)
        bottom = clamp(bottom, 0, height)

        crop = frame[top:bottom, left:right]

        if crop.size == 0:
            return None

        side = max(crop.shape[:2])

        pad_top = (side - crop.shape[0]) // 2
        pad_bottom = side - crop.shape[0] - pad_top
        pad_left = (side - crop.shape[1]) // 2
        pad_right = side - crop.shape[1] - pad_left

        crop = cv2.copyMakeBorder(
            crop,
            pad_top,
            pad_bottom,
            pad_left,
            pad_right,
            cv2.BORDER_CONSTANT,
            value=(0, 0, 0),
        )

        palm_points = np.asarray(
            palm["landmarks"],
            dtype=np.float32,
        )

        palm_base = palm_points[0]
        middle_base = palm_points[2]

        angle = math.degrees(
            math.atan2(
                -(middle_base[1] - palm_base[1]),
                middle_base[0] - palm_base[0],
            )
        )

        angle = 90.0 - angle

        rotation_center = (side / 2, side / 2)

        matrix = cv2.getRotationMatrix2D(
            rotation_center,
            angle,
            1.0,
        )

        rotated = cv2.warpAffine(
            crop,
            matrix,
            (side, side),
        )

        resized = cv2.resize(
            rotated,
            (self.input_size, self.input_size),
        )

        rgb = cv2.cvtColor(
            resized,
            cv2.COLOR_BGR2RGB,
        )

        blob = rgb.astype(np.float32) / 255.0
        blob = np.expand_dims(blob, axis=0)

        return blob, {
            "left": left,
            "top": top,
            "pad_left": pad_left,
            "pad_top": pad_top,
            "side": side,
            "angle": angle,
            "matrix": matrix,
        }

    def estimate(self, frame, palm):
        prepared = self._crop(frame, palm)

        if prepared is None:
            return None

        blob, transform = prepared

        self.net.setInput(blob)

        outputs = self.net.forward(
            self.net.getUnconnectedOutLayersNames()
        )

        if len(outputs) < 4:
            raise VisionError(
                "Unexpected hand landmark model output."
            )

        landmarks = outputs[0][0].reshape(21, 3).copy()
        confidence = float(outputs[1][0][0])
        handedness = float(outputs[2][0][0])

        if confidence < self.confidence_threshold:
            return None

        side = transform["side"]
        scale = side / self.input_size

        landmarks[:, 0] = (
            landmarks[:, 0] - self.input_size / 2
        ) * scale

        landmarks[:, 1] = (
            landmarks[:, 1] - self.input_size / 2
        ) * scale

        inverse = cv2.invertAffineTransform(
            transform["matrix"]
        )

        points = []

        for point in landmarks:
            rotated_point = np.array([
                point[0] + side / 2,
                point[1] + side / 2,
                1.0,
            ])

            original = inverse @ rotated_point

            original[0] += (
                transform["left"] - transform["pad_left"]
            )

            original[1] += (
                transform["top"] - transform["pad_top"]
            )

            points.append([
                float(original[0]),
                float(original[1]),
                float(point[2]),
            ])

        points = np.asarray(points, dtype=np.float32)

        x1 = float(np.min(points[:, 0]))
        y1 = float(np.min(points[:, 1]))
        x2 = float(np.max(points[:, 0]))
        y2 = float(np.max(points[:, 1]))

        return {
            "box": [x1, y1, x2, y2],
            "landmarks": points,
            "confidence": confidence,
            "handedness": (
                "Right" if handedness >= 0.5 else "Left"
            ),
        }


class FaceDetector:
    def __init__(self, model_path):
        require_file(model_path, "YuNet face model")

        self.model_path = str(model_path)
        self.detector = None
        self.input_size = None

    def _prepare(self, width, height):
        size = (width, height)

        if self.detector is None:
            self.detector = cv2.FaceDetectorYN.create(
                self.model_path,
                "",
                size,
                0.65,
                0.30,
                5000,
            )
            self.input_size = size

        elif self.input_size != size:
            self.detector.setInputSize(size)
            self.input_size = size

    def detect(self, frame):
        height, width = frame.shape[:2]

        self._prepare(width, height)

        _, faces = self.detector.detect(frame)

        results = []

        if faces is None:
            return results

        for face in faces:
            x, y, w, h = face[:4]

            landmarks = face[4:14].reshape(5, 2)

            results.append({
                "box": [
                    float(x),
                    float(y),
                    float(x + w),
                    float(y + h),
                ],
                "landmarks": landmarks,
                "confidence": float(face[14]),
                "label": "face",
            })

        return results


class YOLODetector:
    """
    Generic YOLO ONNX reader.

    Supports common exported layouts:
        [1, N, 6]       end-to-end detections
        [1, 6, N]       transposed end-to-end detections
        [1, C, N]       standard YOLO output
        [1, N, C]       transposed standard output

    The ONNX export must be compatible with OpenCV DNN.
    """

    def __init__(self, model_path):
        require_file(model_path, "YOLO26 ONNX model")

        self.net = cv2.dnn.readNet(str(model_path))
        self.input_size = 640
        self.confidence_threshold = 0.30
        self.nms_threshold = 0.45

    def detect(self, frame):
        height, width = frame.shape[:2]

        blob = cv2.dnn.blobFromImage(
            frame,
            1.0 / 255.0,
            (self.input_size, self.input_size),
            swapRB=True,
            crop=False,
        )

        self.net.setInput(blob)

        output = self.net.forward(
            self.net.getUnconnectedOutLayersNames()
        )

        if isinstance(output, (tuple, list)):
            output = output[0]

        output = np.asarray(output)

        if output.ndim == 3:
            output = output[0]

        if output.ndim != 2:
            raise VisionError(
                f"Unsupported YOLO output shape: {output.shape}"
            )

        if output.shape[0] < output.shape[1] and output.shape[0] <= 256:
            output = output.T

        detections = []

        for row in output:
            if len(row) < 6:
                continue

            # End-to-end export: x1, y1, x2, y2, score, class
            if len(row) == 6:
                x1, y1, x2, y2, score, class_id = row[:6]

            else:
                # Standard YOLO output:
                # center_x, center_y, width, height, class scores...
                scores = row[4:]
                class_id = int(np.argmax(scores))
                score = float(scores[class_id])

                if score < self.confidence_threshold:
                    continue

                cx, cy, bw, bh = row[:4]

                x1 = cx - bw / 2
                y1 = cy - bh / 2
                x2 = cx + bw / 2
                y2 = cy + bh / 2

            score = float(score)

            if score < self.confidence_threshold:
                continue

            # Map model coordinates back to source frame.
            scale_x = width / self.input_size
            scale_y = height / self.input_size

            box = [
                float(x1 * scale_x),
                float(y1 * scale_y),
                float(x2 * scale_x),
                float(y2 * scale_y),
            ]

            detections.append({
                "box": box,
                "confidence": score,
                "class_id": int(class_id),
                "label": f"class-{int(class_id)}",
            })

        return self._nms(detections)

    def _nms(self, detections):
        detections.sort(
            key=lambda item: item["confidence"],
            reverse=True,
        )

        selected = []

        while detections:
            current = detections.pop(0)
            selected.append(current)

            detections = [
                item for item in detections
                if (
                    item["class_id"] != current["class_id"]
                    or box_iou(
                        current["box"],
                        item["box"],
                    ) < self.nms_threshold
                )
            ]

        return selected


class VisionEngine:
    def __init__(self, args):
        self.args = args

        self.palm = None
        self.hand = None
        self.face = None
        self.yolo = None

        self.hand_tracker = ObjectTracker(
            threshold=0.15,
            max_missing=12,
        )

        self.face_tracker = ObjectTracker(
            threshold=0.15,
            max_missing=25,
        )

        self.object_tracker = ObjectTracker(
            threshold=0.20,
            max_missing=20,
        )

        self.frame_number = 0
        self.started = time.time()

        if not args.no_hands:
            self.palm = PalmDetector(PALM_MODEL)
            self.hand = HandPose(HAND_MODEL)
            log("Hand models loaded.")

        if not args.no_faces:
            self.face = FaceDetector(FACE_MODEL)
            log("YuNet face model loaded.")

        if not args.no_objects:
            if YOLO_MODEL.exists():
                self.yolo = YOLODetector(YOLO_MODEL)
                log("YOLO26 ONNX model loaded.")
            else:
                log(
                    "YOLO26 ONNX model not found; object detection disabled.",
                    "WARNING",
                )
                log(
                    "Expected: models/yolo/yolo26x.onnx",
                    "WARNING",
                )

    def detect_hands(self, frame):
        if self.palm is None:
            return []

        palms = self.palm.detect(frame)
        hands = []

        for palm in palms:
            result = self.hand.estimate(frame, palm)

            if result is not None:
                hands.append(result)

        tracked = []

        detections = [
            {
                "box": hand["box"],
                "label": "hand",
                "confidence": hand["confidence"],
            }
            for hand in hands
        ]

        ids = self.hand_tracker.update(detections)

        for hand, tracked_item in zip(hands, ids):
            hand["id"] = tracked_item["id"]
            tracked.append(hand)

        return tracked

    def detect_faces(self, frame):
        if self.face is None:
            return []

        faces = self.face.detect(frame)

        detections = [
            {
                "box": face["box"],
                "label": "face",
                "confidence": face["confidence"],
            }
            for face in faces
        ]

        tracked = self.face_tracker.update(detections)

        for face, item in zip(faces, tracked):
            face["id"] = item["id"]

        return faces

    def detect_objects(self, frame):
        if self.yolo is None:
            return []

        objects = self.yolo.detect(frame)
        return self.object_tracker.update(objects)

    def draw_box(self, frame, box, label, color):
        height, width = frame.shape[:2]

        x1, y1, x2, y2 = [
            int(round(value)) for value in box
        ]

        x1 = clamp(x1, 0, width - 1)
        x2 = clamp(x2, 0, width - 1)
        y1 = clamp(y1, 0, height - 1)
        y2 = clamp(y2, 0, height - 1)

        cv2.rectangle(
            frame,
            (x1, y1),
            (x2, y2),
            color,
            2,
        )

        text_y = max(20, y1 - 8)

        cv2.putText(
            frame,
            label,
            (x1, text_y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

    def draw_hands(self, frame, hands):
        for hand in hands:
            points = hand["landmarks"]

            color = COLORS[hand["id"] % len(COLORS)]

            for start, end in HAND_CONNECTIONS:
                p1 = tuple(
                    np.round(points[start, :2]).astype(int)
                )

                p2 = tuple(
                    np.round(points[end, :2]).astype(int)
                )

                cv2.line(
                    frame,
                    p1,
                    p2,
                    color,
                    2,
                    cv2.LINE_AA,
                )

            for point in points:
                x, y = np.round(point[:2]).astype(int)

                cv2.circle(
                    frame,
                    (int(x), int(y)),
                    3,
                    (255, 255, 255),
                    -1,
                    cv2.LINE_AA,
                )

                cv2.circle(
                    frame,
                    (int(x), int(y)),
                    2,
                    color,
                    -1,
                    cv2.LINE_AA,
                )

            label = (
                f"HAND ID {hand['id']} "
                f"{hand['handedness']} "
                f"{hand['confidence']:.2f}"
            )

            self.draw_box(
                frame,
                hand["box"],
                label,
                color,
            )

    def draw_faces(self, frame, faces):
        for face in faces:
            color = (255, 190, 60)

            self.draw_box(
                frame,
                face["box"],
                (
                    f"FACE ID {face['id']} "
                    f"{face['confidence']:.2f}"
                ),
                color,
            )

            for point in face["landmarks"]:
                x, y = np.round(point).astype(int)

                cv2.circle(
                    frame,
                    (int(x), int(y)),
                    3,
                    (50, 255, 255),
                    -1,
                )

    def draw_objects(self, frame, objects):
        for item in objects:
            color = (80, 230, 120)

            label = (
                f"OBJECT ID {item['id']} "
                f"{item['label']} "
                f"{item['confidence']:.2f}"
            )

            self.draw_box(
                frame,
                item["box"],
                label,
                color,
            )

    def draw_overlay(self, frame, hands, faces, objects):
        now = datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"
        )

        elapsed = time.time() - self.started

        height, width = frame.shape[:2]

        cv2.rectangle(
            frame,
            (0, 0),
            (width, 78),
            (15, 15, 15),
            -1,
        )

        lines = [
            f"PYPORTABLE VISION {VERSION}",
            f"{now} | FRAME {self.frame_number}",
            (
                f"HANDS {len(hands)} | "
                f"FACES {len(faces)} | "
                f"OBJECTS {len(objects)} | "
                f"ELAPSED {elapsed:.1f}s"
            ),
        ]

        for index, line in enumerate(lines):
            cv2.putText(
                frame,
                line,
                (12, 20 + index * 23),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (235, 235, 235),
                1,
                cv2.LINE_AA,
            )

    def process_frame(self, frame):
        self.frame_number += 1

        hands = self.detect_hands(frame)
        faces = self.detect_faces(frame)
        objects = self.detect_objects(frame)

        self.draw_hands(frame, hands)
        self.draw_faces(frame, faces)
        self.draw_objects(frame, objects)

        self.draw_overlay(
            frame,
            hands,
            faces,
            objects,
        )

        return frame


def load_emg(path):
    if not zipfile.is_zipfile(path):
        raise VisionError(
            "Input is not a valid EMG ZIP container."
        )

    with zipfile.ZipFile(path, "r") as archive:
        try:
            manifest = json.loads(
                archive.read("manifest.json")
            )
        except (KeyError, json.JSONDecodeError) as error:
            raise VisionError(
                f"Invalid EMG manifest: {error}"
            )

        if manifest.get("format") != "EMG":
            raise VisionError("Unknown container format.")

        media_name = manifest.get("source_name")

        if not media_name:
            raise VisionError("EMG source filename is missing.")

        media_member = "media/" + Path(media_name).name

        if media_member not in archive.namelist():
            raise VisionError("Media payload is missing.")

        temporary = tempfile.NamedTemporaryFile(
            prefix="vision_emg_",
            suffix=Path(media_name).suffix,
            delete=False,
        )

        temporary_path = Path(temporary.name)

        try:
            with temporary:
                temporary.write(
                    archive.read(media_member)
                )
        except Exception:
            temporary_path.unlink(missing_ok=True)
            raise

    return temporary_path, manifest


def verify_sha256(path, expected):
    if not expected:
        return

    import hashlib

    digest = hashlib.sha256()

    with open(path, "rb") as stream:
        for block in iter(
            lambda: stream.read(1024 * 1024),
            b"",
        ):
            digest.update(block)

    actual = digest.hexdigest()

    if actual != expected:
        raise VisionError(
            "EMG media SHA-256 verification failed."
        )


def process_image(engine, source, destination):
    frame = cv2.imread(str(source))

    if frame is None:
        raise VisionError("Could not decode input image.")

    log(f"Image resolution: {frame.shape[1]}x{frame.shape[0]}")

    result = engine.process_frame(frame)

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not cv2.imwrite(str(destination), result):
        raise VisionError("Could not write output image.")

    log(f"Image output: {destination}", "SUCCESS")


def process_video(engine, source, destination, mute):
    capture = cv2.VideoCapture(str(source))

    if not capture.isOpened():
        raise VisionError("Could not open input video.")

    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    total = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    if fps <= 0:
        fps = 30.0

    if width <= 0 or height <= 0:
        raise VisionError("Invalid video dimensions.")

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    temporary_video = destination.with_name(
        destination.stem + ".vision_silent.mp4"
    )

    codec = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(temporary_video),
        codec,
        fps,
        (width, height),
    )

    if not writer.isOpened():
        capture.release()
        raise VisionError("Could not initialize video writer.")

    log(f"Video: {width}x{height} at {fps:.3f} FPS")
    log(f"Total frames: {total or 'unknown'}")

    last_progress = -1

    try:
        while True:
            success, frame = capture.read()

            if not success:
                break

            result = engine.process_frame(frame)
            writer.write(result)

            if total > 0:
                progress = int(
                    engine.frame_number / total * 100
                )

                if progress != last_progress and progress % 5 == 0:
                    log(
                        f"Processing: {progress}% "
                        f"({engine.frame_number}/{total})"
                    )
                    last_progress = progress

    finally:
        capture.release()
        writer.release()

    if not temporary_video.exists():
        raise VisionError("Temporary video was not created.")

    ffmpeg = shutil.which("ffmpeg")

    if not ffmpeg:
        temporary_video.replace(destination)

        log(
            "FFmpeg not found. Output has no audio.",
            "WARNING",
        )

        return

    if mute:
        command = [
            ffmpeg,
            "-y",
            "-i", str(temporary_video),
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-an",
            str(destination),
        ]
    else:
        command = [
            ffmpeg,
            "-y",
            "-i", str(temporary_video),
            "-i", str(source),
            "-map", "0:v:0",
            "-map", "1:a?",
            "-c:v", "libx264",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac",
            "-shortest",
            str(destination),
        ]

    log(
        "Creating final MP4 with audio..."
        if not mute
        else "Creating muted MP4..."
    )

    result = subprocess.run(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
    )

    temporary_video.unlink(missing_ok=True)

    if result.returncode != 0:
        raise VisionError(
            "FFmpeg failed:\n" + result.stderr[-3000:]
        )

    log(f"Video output: {destination}", "SUCCESS")


def parse_arguments():
    parser = argparse.ArgumentParser(
        prog="vision.py",
        description="PyPortable Vision Engine",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "-o",
        "--open",
        required=True,
        metavar="FILE",
        help="Input EMG container.",
    )

    parser.add_argument(
        "-t",
        "--target",
        required=True,
        metavar="FILE",
        help="Output image or MP4 video.",
    )

    parser.add_argument(
        "--mute",
        action="store_true",
        help="Remove audio from the output video.",
    )

    parser.add_argument(
        "--no-hands",
        action="store_true",
        help="Disable hand detection.",
    )

    parser.add_argument(
        "--no-faces",
        action="store_true",
        help="Disable face detection.",
    )

    parser.add_argument(
        "--no-objects",
        action="store_true",
        help="Disable YOLO object detection.",
    )

    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {VERSION}",
    )

    return parser.parse_args()


def main():
    args = parse_arguments()

    container_media = None

    try:
        input_path = Path(args.open).resolve()
        output_path = Path(args.target).resolve()

        if not input_path.is_file():
            raise VisionError(
                f"Input does not exist: {input_path}"
            )

        if input_path == output_path:
            raise VisionError(
                "Input and output paths must be different."
            )

        if output_path.exists():
            raise VisionError(
                f"Output already exists: {output_path}"
            )

        if output_path.suffix.lower() not in (
            IMAGE_EXTENSIONS | {".mp4"}
        ):
            raise VisionError(
                "Output must use JPG, JPEG, PNG, or MP4."
            )

        log(f"PyPortable Vision Engine {VERSION}")
        log(f"OpenCV: {cv2.__version__}")
        log(f"Input: {input_path}")
        log(f"Output: {output_path}")

        container_media, manifest = load_emg(input_path)

        verify_sha256(
            container_media,
            manifest.get("source_sha256"),
        )

        log("EMG container verified.", "SUCCESS")

        mute = bool(args.mute or manifest.get("mute", False))

        if mute:
            log("Audio output: MUTED")
        else:
            log("Audio output: PRESERVE")

        engine = VisionEngine(args)

        extension = container_media.suffix.lower()

        if extension in IMAGE_EXTENSIONS:
            if output_path.suffix.lower() not in IMAGE_EXTENSIONS:
                raise VisionError(
                    "Image input requires an image output."
                )

            process_image(
                engine,
                container_media,
                output_path,
            )

        elif extension in VIDEO_EXTENSIONS:
            if output_path.suffix.lower() != ".mp4":
                raise VisionError(
                    "Video input requires an MP4 output."
                )

            process_video(
                engine,
                container_media,
                output_path,
                mute,
            )

        else:
            raise VisionError(
                f"Unsupported media extension: {extension}"
            )

        log("Vision processing completed.", "SUCCESS")

    except KeyboardInterrupt:
        log("Processing interrupted.", "WARNING")
        return 130

    except (
        VisionError,
        OSError,
        cv2.error,
        zipfile.BadZipFile,
        subprocess.SubprocessError,
    ) as error:
        log(str(error), "ERROR")
        return 1

    finally:
        if container_media is not None:
            container_media.unlink(missing_ok=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
