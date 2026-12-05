#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
PyIMAnalisys 0.2.0 — OrbitABC
LiveVision
===============================================================

Single-file live computer-vision server.

Architecture:
    Browser webcam
        |
        | JPEG binary frames
        v
    aiohttp WebSocket
        |
        v
    OpenCV image decoding
        |
        +---- YuNet face detector
        |
        +---- MediaPipe palm detector
        |          |
        |          v
        |      Hand landmark model
        |
        +---- YOLO26 object detector
        |
        v
    JSON detection results
        |
        v
    Browser visualization

Models:
    models/face/face_detection_yunet_2023mar.onnx
    models/handpose/palm_detection_mediapipe_2023feb.onnx
    models/handpose/handpose_estimation_mediapipe_2023feb.onnx
    models/yolo/yolo26x.onnx

Requirements already established in this project:
    Python 3
    OpenCV 5
    NumPy
    aiohttp

No Flask modifications.
No additional Python files.
No external JavaScript files.
No external CSS files.
No ONNX Python package.

Run:
    python3 liveimgserver.py

Open:
    http://127.0.0.1:8080
"""

# ===============================================================
# IMPORTS
# ===============================================================

import os
import sys
import cv2
import json
import time
import math
import asyncio
import logging
import traceback
import platform
import threading

import numpy as np

from pathlib import Path
from datetime import datetime, timezone
from collections import deque
from aiohttp import web


# ===============================================================
# APPLICATION CONFIGURATION
# ===============================================================

APP_NAME = "PyIMAnalisys LiveVision"
APP_VERSION = "0.2.0"
APP_CODENAME = "OrbitABC"

BASE_DIR = Path(__file__).resolve().parent

HOST = os.environ.get("LIVEVISION_HOST", "0.0.0.0")
PORT = int(os.environ.get("LIVEVISION_PORT", "8080"))

MAX_FRAME_SIZE = 8 * 1024 * 1024

MAX_FRAME_WIDTH = 320
MAX_FRAME_HEIGHT = 426

DEFAULT_FRAME_RATE = 8
MIN_FRAME_RATE = 1
MAX_FRAME_RATE = 20

JPEG_QUALITY = 65

PALM_INPUT_SIZE = 192
HAND_INPUT_SIZE = 224

YOLO_INPUT_SIZE = int(
    os.environ.get("LIVEVISION_YOLO_SIZE", "640")
)

FACE_SCORE_THRESHOLD = 0.20
FACE_NMS_THRESHOLD = 0.30

PALM_SCORE_THRESHOLD = 0.25
PALM_NMS_THRESHOLD = 0.30

HAND_SCORE_THRESHOLD = 0.25

OBJECT_SCORE_THRESHOLD = 0.35
OBJECT_NMS_THRESHOLD = 0.45

MAX_HANDS = 2
MAX_OBJECTS = 80
MAX_FACES = 30

PROCESS_EVERY_N_FRAMES = 1

ENABLE_FACE = True
ENABLE_HANDS = True
ENABLE_OBJECTS = False

# MediaPipe-style models commonly use RGB values normalized
# from [0, 255] to [-1, 1].
#
# If your particular ONNX conversion expects [0, 1], change
# this environment variable:
#
# LIVEVISION_HAND_NORMALIZATION=zero_one
#
# Supported values:
#   minus_one_one
#   zero_one
#   raw

HAND_NORMALIZATION = os.environ.get(
    "LIVEVISION_HAND_NORMALIZATION",
    "minus_one_one"
).lower()

PALM_NORMALIZATION = os.environ.get(
    "LIVEVISION_PALM_NORMALIZATION",
    "zero_one"
).lower()


# ===============================================================
# MODEL PATHS
# ===============================================================

MODEL_PATHS = {
    "face": BASE_DIR / "models" / "face" /
            "face_detection_yunet_2023mar.onnx",

    "palm": BASE_DIR / "models" / "handpose" /
            "palm_detection_mediapipe_2023feb.onnx",

    "hand": BASE_DIR / "models" / "handpose" /
            "handpose_estimation_mediapipe_2023feb.onnx",

    "yolo": BASE_DIR / "models" / "yolo" /
            "yolo26x.onnx",
}


# ===============================================================
# COCO LABELS
# ===============================================================

COCO_LABELS = [
    "person",
    "bicycle",
    "car",
    "motorcycle",
    "airplane",
    "bus",
    "train",
    "truck",
    "boat",
    "traffic light",
    "fire hydrant",
    "stop sign",
    "parking meter",
    "bench",
    "bird",
    "cat",
    "dog",
    "horse",
    "sheep",
    "cow",
    "elephant",
    "bear",
    "zebra",
    "giraffe",
    "backpack",
    "umbrella",
    "handbag",
    "tie",
    "suitcase",
    "frisbee",
    "skis",
    "snowboard",
    "sports ball",
    "kite",
    "baseball bat",
    "baseball glove",
    "skateboard",
    "surfboard",
    "tennis racket",
    "bottle",
    "wine glass",
    "cup",
    "fork",
    "knife",
    "spoon",
    "bowl",
    "banana",
    "apple",
    "sandwich",
    "orange",
    "broccoli",
    "carrot",
    "hot dog",
    "pizza",
    "donut",
    "cake",
    "chair",
    "couch",
    "potted plant",
    "bed",
    "dining table",
    "toilet",
    "tv",
    "laptop",
    "mouse",
    "remote",
    "keyboard",
    "cell phone",
    "microwave",
    "oven",
    "toaster",
    "sink",
    "refrigerator",
    "book",
    "clock",
    "vase",
    "scissors",
    "teddy bear",
    "hair drier",
    "toothbrush"
]


# ===============================================================
# LOGGING
# ===============================================================

class LiveLogger:

    def __init__(self):
        self.logger = logging.getLogger("LiveVision")
        self.logger.setLevel(logging.INFO)

        self.logger.handlers.clear()

        handler = logging.StreamHandler(sys.stdout)

        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(message)s",
            datefmt="%H:%M:%S"
        )

        handler.setFormatter(formatter)

        self.logger.addHandler(handler)

    def info(self, message, *args):
        self.logger.info(message, *args)

    def warning(self, message, *args):
        self.logger.warning(message, *args)

    def error(self, message, *args):
        self.logger.error(message, *args)

    def debug(self, message, *args):
        self.logger.debug(message, *args)


LOG = LiveLogger()


# ===============================================================
# GENERAL HELPERS
# ===============================================================

def clamp(value, minimum, maximum):

    return max(
        minimum,
        min(maximum, value)
    )


def safe_float(value, default=0.0):

    try:
        result = float(value)

        if not math.isfinite(result):
            return default

        return result

    except Exception:
        return default


def timestamp():

    return datetime.now(
        timezone.utc
    ).isoformat()


def normalization(array, mode):

    if mode == "zero_one":
        return array / 255.0

    if mode == "raw":
        return array

    return (array / 127.5) - 1.0


def image_to_rgb(image):

    return cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )


def sigmoid(values):

    values = np.asarray(
        values,
        dtype=np.float32
    )

    values = np.clip(
        values,
        -80.0,
        80.0
    )

    return 1.0 / (
        1.0 + np.exp(-values)
    )


def safe_json_number(value):

    value = safe_float(value)

    if not math.isfinite(value):
        return 0.0

    return round(value, 4)


def get_model_size(path):

    try:
        return round(
            path.stat().st_size / (1024 * 1024),
            2
        )

    except Exception:
        return 0.0


# ===============================================================
# STATISTICS
# ===============================================================

class LiveStatistics:

    def __init__(self):

        self.started_at = time.time()

        self.frames_received = 0
        self.frames_processed = 0
        self.frames_rejected = 0

        self.websocket_connections = 0
        self.websocket_disconnects = 0

        self.processing_times = deque(
            maxlen=200
        )

        self.last_processing_ms = 0.0

        self.last_frame_width = 0
        self.last_frame_height = 0

        self.face_detections = 0
        self.hand_detections = 0
        self.object_detections = 0

        self.errors = 0

        self.lock = threading.Lock()

    def increment(self, field, amount=1):

        with self.lock:

            if hasattr(self, field):
                setattr(
                    self,
                    field,
                    getattr(self, field) + amount
                )

    def add_processing_time(self, milliseconds):

        with self.lock:

            self.last_processing_ms = milliseconds

            self.processing_times.append(
                milliseconds
            )

    def set_dimensions(self, width, height):

        with self.lock:

            self.last_frame_width = width
            self.last_frame_height = height

    def snapshot(self):

        with self.lock:

            elapsed = max(
                time.time() - self.started_at,
                0.001
            )

            average = 0.0

            if self.processing_times:

                average = sum(
                    self.processing_times
                ) / len(self.processing_times)

            return {
                "uptime_seconds": round(
                    elapsed,
                    2
                ),

                "frames_received": self.frames_received,

                "frames_processed": self.frames_processed,

                "frames_rejected": self.frames_rejected,

                "websocket_connections": self.websocket_connections,

                "websocket_disconnects": self.websocket_disconnects,

                "last_processing_ms": round(
                    self.last_processing_ms,
                    2
                ),

                "average_processing_ms": round(
                    average,
                    2
                ),

                "face_detections": self.face_detections,

                "hand_detections": self.hand_detections,

                "object_detections": self.object_detections,

                "errors": self.errors,

                "last_frame_width": self.last_frame_width,

                "last_frame_height": self.last_frame_height
            }


STATS = LiveStatistics()


# ===============================================================
# MODEL STATUS
# ===============================================================

class ModelStatus:

    def __init__(self):

        self.models = {
            "face": {
                "loaded": False,
                "available": False,
                "error": None,
                "path": str(MODEL_PATHS["face"])
            },

            "palm": {
                "loaded": False,
                "available": False,
                "error": None,
                "path": str(MODEL_PATHS["palm"])
            },

            "hand": {
                "loaded": False,
                "available": False,
                "error": None,
                "path": str(MODEL_PATHS["hand"])
            },

            "yolo": {
                "loaded": False,
                "available": False,
                "error": None,
                "path": str(MODEL_PATHS["yolo"])
            }
        }

        self.lock = threading.Lock()

    def set_loaded(self, name):

        with self.lock:

            self.models[name]["loaded"] = True
            self.models[name]["available"] = True
            self.models[name]["error"] = None

    def set_failed(self, name, error):

        with self.lock:

            self.models[name]["loaded"] = False
            self.models[name]["available"] = False
            self.models[name]["error"] = str(error)

    def snapshot(self):

        with self.lock:

            return json.loads(
                json.dumps(self.models)
            )


MODEL_STATUS = ModelStatus()


# ===============================================================
# MEDIAPIPE PALM ANCHORS
# ===============================================================

def generate_palm_anchors():
    input_size = PALM_INPUT_SIZE
    strides = [8, 16, 16, 16]
    anchors = []
    layer_id = 0
    while layer_id < len(strides):
        last_same_stride_layer = layer_id
        while last_same_stride_layer < len(strides) and strides[last_same_stride_layer] == strides[layer_id]:
            last_same_stride_layer += 1
        repeats = 2 * (last_same_stride_layer - layer_id)
        stride = strides[layer_id]
        feature_map_height = math.ceil(input_size / stride)
        feature_map_width = math.ceil(input_size / stride)
        for y in range(feature_map_height):
            for x in range(feature_map_width):
                anchor_x = (x + 0.5) / feature_map_width
                anchor_y = (y + 0.5) / feature_map_height
                for _ in range(repeats):
                    anchors.append([anchor_x, anchor_y, 1.0, 1.0])
        layer_id = last_same_stride_layer
    anchors = np.asarray(anchors, dtype=np.float32)
    if len(anchors) != 2016:
        LOG.warning("Generated palm anchor count is " + str(len(anchors)) + ", expected 2016")
    return anchors

PALM_ANCHORS = generate_palm_anchors()


# ===============================================================
# IMAGE RESIZING
# ===============================================================

def resize_frame(frame):

    height, width = frame.shape[:2]

    if (
        width <= MAX_FRAME_WIDTH
        and height <= MAX_FRAME_HEIGHT
    ):

        return frame

    scale = min(
        MAX_FRAME_WIDTH / width,
        MAX_FRAME_HEIGHT / height
    )

    new_width = int(width * scale)
    new_height = int(height * scale)

    return cv2.resize(
        frame,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )


# ===============================================================
# NON-MAXIMUM SUPPRESSION
# ===============================================================

def perform_nms(
    boxes,
    scores,
    score_threshold,
    nms_threshold
):

    if not boxes:
        return []

    valid_boxes = []
    valid_scores = []

    for box, score in zip(boxes, scores):

        if score < score_threshold:
            continue

        x, y, width, height = box

        if width <= 0 or height <= 0:
            continue

        valid_boxes.append(
            [
                int(x),
                int(y),
                int(width),
                int(height)
            ]
        )

        valid_scores.append(
            float(score)
        )

    if not valid_boxes:
        return []

    indices = cv2.dnn.NMSBoxes(
        valid_boxes,
        valid_scores,
        score_threshold,
        nms_threshold
    )

    if indices is None:
        return []

    indices = np.asarray(
        indices
    ).reshape(-1)

    return [
        int(index)
        for index in indices
    ]


# ===============================================================
# MODEL MANAGER
# ===============================================================

class ModelManager:

    def __init__(self):

        self.face_detector = None

        self.palm_net = None
        self.hand_net = None
        self.yolo_net = None

        self.yolo_input_size = YOLO_INPUT_SIZE

        self.loaded = False

        self.load_lock = threading.Lock()

        self.yolo_output_names = []
        self.palm_output_names = []
        self.hand_output_names = []

    # -----------------------------------------------------------
    # OpenCV backend configuration
    # -----------------------------------------------------------

    def configure_net(self, net, name):

        try:

            net.setPreferableBackend(
                cv2.dnn.DNN_BACKEND_OPENCV
            )

        except Exception as error:

            LOG.warning(
                "%s backend configuration warning: %s",
                name,
                error
            )

        try:

            net.setPreferableTarget(
                cv2.dnn.DNN_TARGET_CPU
            )

        except Exception as error:

            LOG.warning(
                "%s CPU target configuration warning: %s",
                name,
                error
            )

        return net

    # -----------------------------------------------------------
    # Load YuNet
    # -----------------------------------------------------------

    def load_face(self):

        name = "face"
        path = MODEL_PATHS[name]

        LOG.info(
            "[FACE] Loading YuNet model: %s",
            path
        )

        if not path.exists():

            raise FileNotFoundError(
                str(path)
            )

        if not hasattr(cv2, "FaceDetectorYN"):

            raise RuntimeError(
                "cv2.FaceDetectorYN is unavailable in this OpenCV build"
            )

        self.face_detector = cv2.FaceDetectorYN.create(
            str(path),
            "",
            (320, 320),
            FACE_SCORE_THRESHOLD,
            FACE_NMS_THRESHOLD,
            5000
        )

        if self.face_detector is None:

            raise RuntimeError(
                "FaceDetectorYN.create returned None"
            )

        MODEL_STATUS.set_loaded(name)

        LOG.info(
            "[FACE] YuNet loaded successfully"
        )

        LOG.info(
            "[FACE] Model size: %.2f MB",
            get_model_size(path)
        )

    # -----------------------------------------------------------
    # Load palm model
    # -----------------------------------------------------------

    def load_palm(self):

        name = "palm"
        path = MODEL_PATHS[name]

        LOG.info(
            "[PALM] Loading palm detection model: %s",
            path
        )

        if not path.exists():

            raise FileNotFoundError(
                str(path)
            )

        self.palm_net = cv2.dnn.readNetFromONNX(
            str(path)
        )

        self.configure_net(
            self.palm_net,
            "PALM"
        )

        self.palm_output_names = (
            self.palm_net.getUnconnectedOutLayersNames()
        )

        if len(self.palm_output_names) != 2:

            LOG.warning(
                "[PALM] Expected two output layers, found %s",
                len(self.palm_output_names)
            )

        MODEL_STATUS.set_loaded(name)

        LOG.info(
            "[PALM] Loaded successfully"
        )

        LOG.info(
            "[PALM] Outputs: %s",
            self.palm_output_names
        )

        LOG.info(
            "[PALM] Input: NHWC 1x192x192x3"
        )

        LOG.info(
            "[PALM] Anchors: %s",
            len(PALM_ANCHORS)
        )

    # -----------------------------------------------------------
    # Load hand model
    # -----------------------------------------------------------

    def load_hand(self):

        name = "hand"
        path = MODEL_PATHS[name]

        LOG.info(
            "[HAND] Loading hand landmark model: %s",
            path
        )

        if not path.exists():

            raise FileNotFoundError(
                str(path)
            )

        self.hand_net = cv2.dnn.readNetFromONNX(str(path), engine=cv2.dnn.ENGINE_CLASSIC)


        self.hand_output_names = (
            self.hand_net.getUnconnectedOutLayersNames()
        )

        if len(self.hand_output_names) != 4:

            LOG.warning(
                "[HAND] Expected four output layers, found %s",
                len(self.hand_output_names)
            )

        MODEL_STATUS.set_loaded(name)

        LOG.info(
            "[HAND] Loaded successfully"
        )

        LOG.info(
            "[HAND] Outputs: %s",
            self.hand_output_names
        )

        LOG.info(
            "[HAND] Input: NHWC 1x224x224x3"
        )

    # -----------------------------------------------------------
    # Load YOLO
    # -----------------------------------------------------------

    def load_yolo(self):

        name = "yolo"
        path = MODEL_PATHS[name]

        LOG.info(
            "[YOLO] Loading YOLO26 ONNX: %s",
            path
        )

        if not path.exists():

            raise FileNotFoundError(
                str(path)
            )

        self.yolo_net = cv2.dnn.readNetFromONNX(
            str(path)
        )

        self.configure_net(
            self.yolo_net,
            "YOLO"
        )

        self.yolo_output_names = (
            self.yolo_net.getUnconnectedOutLayersNames()
        )

        if not self.yolo_output_names:

            raise RuntimeError(
                "YOLO has no output layers"
            )

        MODEL_STATUS.set_loaded(name)

        LOG.info(
            "[YOLO] Loaded successfully"
        )

        LOG.info(
            "[YOLO] Outputs: %s",
            self.yolo_output_names
        )

        LOG.info(
            "[YOLO] Input size configured: %s",
            self.yolo_input_size
        )

    # -----------------------------------------------------------
    # Load every model independently
    # -----------------------------------------------------------

    def load_models(self):

        with self.load_lock:

            LOG.info(
                "=================================================="
            )

            LOG.info(
                "Initializing OpenCV DNN models"
            )

            LOG.info(
                "OpenCV: %s",
                cv2.__version__
            )

            LOG.info(
                "NumPy: %s",
                np.__version__
            )

            LOG.info(
                "=================================================="
            )

            loaders = [
                ("face", self.load_face),
                ("palm", self.load_palm),
                ("hand", self.load_hand),
                ("yolo", self.load_yolo)
            ]

            for name, loader in loaders:

                try:

                    loader()

                except Exception as error:

                    MODEL_STATUS.set_failed(
                        name,
                        error
                    )

                    LOG.error(
                        "[%s] MODEL LOAD FAILED: %s",
                        name.upper(),
                        error
                    )

                    LOG.error(
                        traceback.format_exc()
                    )

            self.loaded = True

            statuses = MODEL_STATUS.snapshot()

            LOG.info(
                "================ MODEL STATUS ================"
            )

            for name, status in statuses.items():

                state = (
                    "READY"
                    if status["loaded"]
                    else "FAILED"
                )

                LOG.info(
                    "[%s] %s",
                    name.upper(),
                    state
                )

            LOG.info(
                "================================================"
            )

            return statuses

    # ===========================================================
    # FACE DETECTION
    # ===========================================================

    def detect_faces(self, frame):

        if self.face_detector is None:
            return []

        height, width = frame.shape[:2]

        self.face_detector.setInputSize(
            (width, height)
        )

        result = self.face_detector.detect(
            frame
        )

        if result is None:
            return []

        _, faces = result

        if faces is None:
            return []

        detections = []

        for face in faces:

            x, y, w, h = face[:4]

            score = safe_float(
                face[-1]
            )

            x1 = clamp(
                int(x),
                0,
                width
            )

            y1 = clamp(
                int(y),
                0,
                height
            )

            x2 = clamp(
                int(x + w),
                0,
                width
            )

            y2 = clamp(
                int(y + h),
                0,
                height
            )

            detections.append({
                "box": [
                    x1,
                    y1,
                    x2,
                    y2
                ],

                "confidence": safe_json_number(
                    score
                ),

                "label": "face"
            })

        return detections[:MAX_FACES]

    # ===========================================================
    # PALM DETECTION PREPROCESSING
    # ===========================================================

    def palm_preprocess(self, frame):
        height, width = frame.shape[:2]
        ratio = min(PALM_INPUT_SIZE / height, PALM_INPUT_SIZE / width)
        resized_width = int(width * ratio)
        resized_height = int(height * ratio)
        resized = cv2.resize(frame, (resized_width, resized_height), interpolation=cv2.INTER_LINEAR)
        pad_w = PALM_INPUT_SIZE - resized_width
        pad_h = PALM_INPUT_SIZE - resized_height
        left = pad_w // 2
        top = pad_h // 2
        resized = cv2.copyMakeBorder(resized, top, pad_h - top, left, pad_w - left, cv2.BORDER_CONSTANT, value=(0, 0, 0))
        rgb = image_to_rgb(resized).astype(np.float32) / 255.0
        self.palm_pad_bias = np.array([left / ratio, top / ratio], dtype=np.float32)
        return np.expand_dims(rgb, axis=0)

    # ===========================================================
    # PALM OUTPUT DECODING
    # ===========================================================

    def decode_palms(self, frame, regression, scores):
        height, width = frame.shape[:2]
        scale = max(width, height)
        pad_bias = getattr(self, "palm_pad_bias", np.array([0.0, 0.0]))
        regression = np.asarray(regression, dtype=np.float32).reshape(-1, 18)
        scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        if len(PALM_ANCHORS) != len(regression):
            raise RuntimeError("Palm anchor mismatch: model=%d anchors=%d" % (len(regression), len(PALM_ANCHORS)))
        count = min(len(regression), len(scores))
        regression = regression[:count]
        scores = sigmoid(scores[:count])
        anchors = PALM_ANCHORS[:count]
        boxes = []
        confidences = []
        keypoints_list = []
        for index in range(count):
            score = float(scores[index])
            if score < PALM_SCORE_THRESHOLD:
                continue
            raw = regression[index]
            anchor = anchors[index]
            center_x = (raw[0] / PALM_INPUT_SIZE + anchor[0]) * scale - pad_bias[0]
            center_y = (raw[1] / PALM_INPUT_SIZE + anchor[1]) * scale - pad_bias[1]
            box_width = raw[2] / PALM_INPUT_SIZE * scale
            box_height = raw[3] / PALM_INPUT_SIZE * scale
            x1 = clamp(int(center_x - box_width / 2), 0, width - 1)
            y1 = clamp(int(center_y - box_height / 2), 0, height - 1)
            x2 = clamp(int(center_x + box_width / 2), 0, width - 1)
            y2 = clamp(int(center_y + box_height / 2), 0, height - 1)
            if x2 <= x1 or y2 <= y1:
                continue
            points = []
            for point_index in range(7):
                px = (raw[4 + point_index * 2] / PALM_INPUT_SIZE + anchor[0]) * scale - pad_bias[0]
                py = (raw[5 + point_index * 2] / PALM_INPUT_SIZE + anchor[1]) * scale - pad_bias[1]
                points.append([float(px), float(py)])
            boxes.append([x1, y1, x2 - x1, y2 - y1])
            confidences.append(score)
            keypoints_list.append(points)
        selected = perform_nms(boxes, confidences, PALM_SCORE_THRESHOLD, PALM_NMS_THRESHOLD)
        results = []
        for index in selected:
            x, y, w, h = boxes[index]
            results.append({"box": [x, y, x + w, y + h], "confidence": safe_json_number(confidences[index]), "keypoints": keypoints_list[index]})
        return results[:MAX_HANDS]

    # ===========================================================
    # PALM INFERENCE
    # ===========================================================

    def detect_palms(self, frame):

        if self.palm_net is None:
            return []

        blob = self.palm_preprocess(
            frame
        )

        # The model was independently tested using:
        #
        # net.setInput(image, "input_1")
        #
        # Keep the verified input name and NHWC tensor.

        self.palm_net.setInput(
            blob,
            "input_1"
        )

        outputs = self.palm_net.forward(
            self.palm_output_names
        )

        if len(outputs) < 2:

            raise RuntimeError(
                "Palm detector returned fewer than two outputs"
            )

        regression = outputs[0]
        scores = outputs[1]
        raw_scores = np.asarray(scores, dtype=np.float32).reshape(-1)
        LOG.info("[PALM DEBUG] regression=%s scores=%s raw_min=%.5f raw_max=%.5f raw_mean=%.5f", regression.shape, scores.shape, float(raw_scores.min()), float(raw_scores.max()), float(raw_scores.mean()))

        if regression.shape[-1] != 18:

            raise RuntimeError(
                "Unexpected palm regression output: %s"
                % (regression.shape,)
            )

        if scores.shape[-1] != 1:

            raise RuntimeError(
                "Unexpected palm score output: %s"
                % (scores.shape,)
            )

        LOG.info("[PALM DEBUG] Decoding %d regression entries with threshold %.3f", len(regression), PALM_SCORE_THRESHOLD)
        LOG.info("[PALM DEBUG] Decoding %d regression entries with threshold %.3f", len(regression), PALM_SCORE_THRESHOLD)
        palms = self.decode_palms(frame, regression, scores)
        LOG.info("[PALM DEBUG] Decoded palms after NMS: %d", len(palms))
        return palms

    # ===========================================================
    # HAND ROI CREATION
    # ===========================================================

    def create_hand_roi(self, frame, palm):
        height, width = frame.shape[:2]
        x1, y1, x2, y2 = palm["box"]
        palm_bbox = np.array([[x1, y1], [x2, y2]], dtype=np.float32)
        palm_landmarks = np.asarray(palm["keypoints"], dtype=np.float32).reshape(7, 2)

        def crop_pad(image, bbox, for_rotation=False):
            bbox = bbox.copy()
            wh = bbox[1] - bbox[0]
            shift = np.array([0.0, 0.0] if for_rotation else [0.0, -0.4], dtype=np.float32)
            bbox += shift * wh
            center = np.sum(bbox, axis=0) / 2.0
            wh = bbox[1] - bbox[0]
            factor = 4.0 if for_rotation else 3.0
            half = wh * factor / 2.0
            bbox = np.array([center - half, center + half]).astype(np.int32)
            bbox[:, 0] = np.clip(bbox[:, 0], 0, image.shape[1])
            bbox[:, 1] = np.clip(bbox[:, 1], 0, image.shape[0])
            if bbox[1, 0] <= bbox[0, 0] or bbox[1, 1] <= bbox[0, 1]:
                raise ValueError("Invalid palm crop")
            image = image[bbox[0, 1]:bbox[1, 1], bbox[0, 0]:bbox[1, 0]]
            side = int(np.linalg.norm(image.shape[:2])) if for_rotation else max(image.shape[:2])
            pad_h = side - image.shape[0]
            pad_w = side - image.shape[1]
            left, top = pad_w // 2, pad_h // 2
            image = cv2.copyMakeBorder(image, top, pad_h - top, left, pad_w - left, cv2.BORDER_CONSTANT, value=(0, 0, 0))
            bias = bbox[0] - np.array([left, top])
            return image, bbox, bias

        pad_bias = np.array([0, 0], dtype=np.int32)
        image, palm_bbox, bias = crop_pad(frame, palm_bbox, True)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        pad_bias += bias
        palm_bbox -= pad_bias
        palm_landmarks -= pad_bias

        p1 = palm_landmarks[0]
        p2 = palm_landmarks[2]
        radians = np.pi / 2.0 - np.arctan2(-(p2[1] - p1[1]), p2[0] - p1[0])
        radians -= 2.0 * np.pi * np.floor((radians + np.pi) / (2.0 * np.pi))
        angle = float(np.rad2deg(radians))

        center = np.sum(palm_bbox, axis=0) / 2.0
        rotation_matrix = cv2.getRotationMatrix2D(tuple(center), angle, 1.0)
        rotated_image = cv2.warpAffine(image, rotation_matrix, (image.shape[1], image.shape[0]))

        homogeneous = np.column_stack((palm_landmarks, np.ones(7, dtype=np.float32)))
        rotated_points = np.column_stack((homogeneous @ rotation_matrix[0], homogeneous @ rotation_matrix[1]))
        rotated_bbox = np.array([np.min(rotated_points, axis=0), np.max(rotated_points, axis=0)])

        crop, rotated_bbox, _ = crop_pad(rotated_image, rotated_bbox)
        crop = cv2.resize(crop, (HAND_INPUT_SIZE, HAND_INPUT_SIZE), interpolation=cv2.INTER_AREA)
        crop = crop.astype(np.float32) / 255.0

        metadata = {
            "rotated_bbox": rotated_bbox,
            "angle": angle,
            "rotation_matrix": rotation_matrix,
            "pad_bias": pad_bias
        }
        return crop, metadata

    def hand_preprocess(self, crop):
        return np.expand_dims(crop.astype(np.float32), axis=0)

    def infer_hand_landmarks(self, frame, palm):
        if self.hand_net is None:
            return None

        blob, metadata = self.create_hand_roi(frame, palm)
        blob = np.asarray(blob, dtype=np.float32)
        if blob.ndim == 3:
            blob = blob[np.newaxis, ...]
        blob = np.ascontiguousarray(blob)
        self.hand_net.setInput(blob)
        outputs = self.hand_net.forward(self.hand_output_names)

        if len(outputs) != 4:
            raise RuntimeError("Hand model must return four outputs")

        landmarks_raw = np.asarray(outputs[0], dtype=np.float32).reshape(-1)
        presence_raw = np.asarray(outputs[1], dtype=np.float32).reshape(-1)
        handedness_raw = np.asarray(outputs[2], dtype=np.float32).reshape(-1)
        world_raw = np.asarray(outputs[3], dtype=np.float32).reshape(-1)

        if len(landmarks_raw) != 63:
            raise RuntimeError("Expected 63 landmark values, got %s" % len(landmarks_raw))

        presence = float(presence_raw[0]) if len(presence_raw) else 0.0
        handedness = float(handedness_raw[0]) if len(handedness_raw) else 0.0
        landmarks = landmarks_raw.reshape(21, 3).copy()
        world = world_raw[:63].reshape(21, 3).copy() if len(world_raw) >= 63 else np.zeros((21, 3), dtype=np.float32)

        rotated_bbox = metadata["rotated_bbox"]
        angle = metadata["angle"]
        pad_bias = metadata["pad_bias"]
        scale_factor = (rotated_bbox[1] - rotated_bbox[0]) / float(HAND_INPUT_SIZE)
        scale = float(max(scale_factor))
        landmarks[:, :2] = (landmarks[:, :2] - HAND_INPUT_SIZE / 2.0) * scale
        landmarks[:, 2] *= scale

        coords_rotation = cv2.getRotationMatrix2D((0, 0), angle, 1.0)
        rotated_landmarks = landmarks[:, :2] @ coords_rotation[:, :2]
        rotated_world = world[:, :2] @ coords_rotation[:, :2]

        rotation = metadata["rotation_matrix"]
        rotation_component = np.array([[rotation[0, 0], rotation[1, 0]], [rotation[0, 1], rotation[1, 1]]])
        translation = np.array([rotation[0, 2], rotation[1, 2]])
        inverse_translation = -rotation_component @ translation
        inverse_rotation = np.column_stack((rotation_component, inverse_translation))

        center = np.append(np.sum(rotated_bbox, axis=0) / 2.0, 1.0)
        original_center = np.array([center @ inverse_rotation[0], center @ inverse_rotation[1]])
        landmarks[:, :2] = rotated_landmarks + original_center + pad_bias
        world[:, :2] = rotated_world

        mapped_points = [[safe_json_number(p[0]), safe_json_number(p[1]), safe_json_number(p[2])] for p in landmarks]
        world_points = [[safe_json_number(p[0]), safe_json_number(p[1]), safe_json_number(p[2])] for p in world]

        return {
            "landmarks": mapped_points,
            "world_landmarks": world_points,
            "handedness": "Right" if handedness >= 0.5 else "Left",
            "handedness_score": safe_json_number(handedness),
            "presence": safe_json_number(presence),
            "palm_confidence": palm["confidence"]
        }

    # ===========================================================
    # HAND DETECTION PIPELINE
    # ===========================================================

    def detect_hands(self, frame):
        if self.palm_net is None or self.hand_net is None:
            return []

        palms = self.detect_palms(frame)
        results = []

        for palm in palms[:MAX_HANDS]:
            try:
                hand = self.infer_hand_landmarks(frame, palm)
                if hand is None:
                    continue

                if hand["presence"] < HAND_SCORE_THRESHOLD:
                    continue

                hand["box"] = palm["box"]
                hand["palm_keypoints"] = palm["keypoints"]
                results.append(hand)

            except Exception as error:
                LOG.error("[HAND] Landmark inference error: %s", error)
                STATS.increment("errors")

        return results

    # ===========================================================
    # YOLO LETTERBOX
    # ===========================================================

    def yolo_letterbox(self, image):

        height, width = image.shape[:2]

        size = self.yolo_input_size

        scale = min(
            size / width,
            size / height
        )

        new_width = int(
            round(width * scale)
        )

        new_height = int(
            round(height * scale)
        )

        resized = cv2.resize(
            image,
            (
                new_width,
                new_height
            ),
            interpolation=cv2.INTER_LINEAR
        )

        canvas = np.full(
            (
                size,
                size,
                3
            ),
            114,
            dtype=np.uint8
        )

        pad_x = (
            size - new_width
        ) // 2

        pad_y = (
            size - new_height
        ) // 2

        canvas[
            pad_y:pad_y + new_height,
            pad_x:pad_x + new_width
        ] = resized

        return canvas, scale, pad_x, pad_y

    # ===========================================================
    # YOLO PREPROCESSING
    # ===========================================================

    def yolo_preprocess(self, frame):

        letterboxed, scale, pad_x, pad_y = (
            self.yolo_letterbox(frame)
        )

        blob = cv2.dnn.blobFromImage(
            letterboxed,
            scalefactor=1.0 / 255.0,
            size=(
                self.yolo_input_size,
                self.yolo_input_size
            ),
            mean=(0, 0, 0),
            swapRB=True,
            crop=False
        )

        return (
            blob,
            scale,
            pad_x,
            pad_y
        )

    # ===========================================================
    # YOLO OUTPUT NORMALIZATION
    # ===========================================================

    def normalize_yolo_output(self, output):

        array = np.asarray(
            output,
            dtype=np.float32
        )

        array = np.squeeze(
            array
        )

        if array.ndim == 1:

            array = array.reshape(
                1,
                -1
            )

        if array.ndim != 2:

            raise RuntimeError(
                "Unsupported YOLO output dimensions: %s"
                % (array.shape,)
            )

        # Common Ultralytics ONNX output:
        #   (84, 8400)
        #   (8400, 84)
        #
        # Some end-to-end models:
        #   (300, 6)

        if (
            array.shape[0] <= 128
            and array.shape[1] > array.shape[0]
        ):

            array = array.T

        return array

    # ===========================================================
    # YOLO DECODING
    # ===========================================================

    def decode_yolo(
        self,
        frame,
        output,
        scale,
        pad_x,
        pad_y
    ):

        height, width = frame.shape[:2]

        predictions = self.normalize_yolo_output(
            output
        )

        detections = []

        boxes = []
        confidences = []
        class_ids = []

        columns = predictions.shape[1]

        for row in predictions:

            if columns < 6:
                continue

            # End-to-end YOLO output:
            # x1, y1, x2, y2, confidence, class_id

            if columns == 6:

                x1, y1, x2, y2, confidence, class_id = (
                    row[:6]
                )

                confidence = float(
                    confidence
                )

                class_id = int(
                    class_id
                )

                if confidence < OBJECT_SCORE_THRESHOLD:
                    continue

                # Some end-to-end exports provide normalized
                # coordinates, others provide pixel coordinates.

                if max(
                    abs(x1),
                    abs(y1),
                    abs(x2),
                    abs(y2)
                ) <= 1.5:

                    x1 *= self.yolo_input_size
                    x2 *= self.yolo_input_size

                    y1 *= self.yolo_input_size
                    y2 *= self.yolo_input_size

                x1 = (
                    x1 - pad_x
                ) / scale

                x2 = (
                    x2 - pad_x
                ) / scale

                y1 = (
                    y1 - pad_y
                ) / scale

                y2 = (
                    y2 - pad_y
                ) / scale

                x1 = clamp(
                    int(x1),
                    0,
                    width - 1
                )

                y1 = clamp(
                    int(y1),
                    0,
                    height - 1
                )

                x2 = clamp(
                    int(x2),
                    0,
                    width - 1
                )

                y2 = clamp(
                    int(y2),
                    0,
                    height - 1
                )

                if x2 <= x1 or y2 <= y1:
                    continue

                label = (
                    COCO_LABELS[class_id]
                    if 0 <= class_id < len(COCO_LABELS)
                    else "class_%s" % class_id
                )

                detections.append({
                    "box": [
                        x1,
                        y1,
                        x2,
                        y2
                    ],

                    "confidence": safe_json_number(
                        confidence
                    ),

                    "class_id": class_id,

                    "label": label
                })

                continue

            # Standard YOLO output:
            #
            # cx, cy, width, height, class scores...
            #
            # This supports common 84-column COCO output.

            cx = float(row[0])
            cy = float(row[1])

            box_width = float(row[2])
            box_height = float(row[3])

            class_scores = row[4:]

            class_id = int(
                np.argmax(class_scores)
            )

            confidence = float(
                class_scores[class_id]
            )

            if confidence < OBJECT_SCORE_THRESHOLD:
                continue

            # Handle normalized box coordinates.

            if max(
                abs(cx),
                abs(cy),
                abs(box_width),
                abs(box_height)
            ) <= 1.5:

                cx *= self.yolo_input_size
                cy *= self.yolo_input_size

                box_width *= self.yolo_input_size
                box_height *= self.yolo_input_size

            x1 = (
                cx - box_width / 2 - pad_x
            ) / scale

            y1 = (
                cy - box_height / 2 - pad_y
            ) / scale

            x2 = (
                cx + box_width / 2 - pad_x
            ) / scale

            y2 = (
                cy + box_height / 2 - pad_y
            ) / scale

            x1 = clamp(
                int(x1),
                0,
                width - 1
            )

            y1 = clamp(
                int(y1),
                0,
                height - 1
            )

            x2 = clamp(
                int(x2),
                0,
                width - 1
            )

            y2 = clamp(
                int(y2),
                0,
                height - 1
            )

            if x2 <= x1 or y2 <= y1:
                continue

            label = (
                COCO_LABELS[class_id]
                if 0 <= class_id < len(COCO_LABELS)
                else "class_%s" % class_id
            )

            boxes.append([
                x1,
                y1,
                x2 - x1,
                y2 - y1
            ])

            confidences.append(
                confidence
            )

            class_ids.append(
                class_id
            )

        # End-to-end detections were already decoded.

        if detections:

            return detections[:MAX_OBJECTS]

        # Standard YOLO NMS.

        selected = perform_nms(
            boxes,
            confidences,
            OBJECT_SCORE_THRESHOLD,
            OBJECT_NMS_THRESHOLD
        )

        for index in selected:

            x, y, box_width, box_height = (
                boxes[index]
            )

            class_id = class_ids[index]

            label = (
                COCO_LABELS[class_id]
                if 0 <= class_id < len(COCO_LABELS)
                else "class_%s" % class_id
            )

            detections.append({
                "box": [
                    x,
                    y,
                    x + box_width,
                    y + box_height
                ],

                "confidence": safe_json_number(
                    confidences[index]
                ),

                "class_id": class_id,

                "label": label
            })

        detections.sort(
            key=lambda item: item["confidence"],
            reverse=True
        )

        return detections[:MAX_OBJECTS]

    # ===========================================================
    # YOLO INFERENCE
    # ===========================================================

    def detect_objects(self, frame):

        if self.yolo_net is None:
            return []

        blob, scale, pad_x, pad_y = (
            self.yolo_preprocess(frame)
        )

        self.yolo_net.setInput(
            blob
        )

        outputs = self.yolo_net.forward(
            self.yolo_output_names
        )

        if not outputs:
            return []

        output = outputs[0]

        return self.decode_yolo(
            frame,
            output,
            scale,
            pad_x,
            pad_y
        )

    # ===========================================================
    # FULL FRAME PROCESSING
    # ===========================================================

    def process_frame(self, frame):

        started = time.perf_counter()

        frame = resize_frame(
            frame
        )

        height, width = frame.shape[:2]

        STATS.set_dimensions(
            width,
            height
        )

        results = {
            "faces": [],
            "hands": [],
            "objects": []
        }

        # -------------------------------------------------------
        # Face detection
        # -------------------------------------------------------

        if ENABLE_FACE and self.face_detector is not None:

            try:

                results["faces"] = self.detect_faces(
                    frame
                )

            except Exception as error:

                LOG.error(
                    "[FACE] Detection failed: %s",
                    error
                )

                STATS.increment(
                    "errors"
                )

        # -------------------------------------------------------
        # Hand detection
        # -------------------------------------------------------

        if (
            ENABLE_HANDS
            and self.palm_net is not None
            and self.hand_net is not None
        ):

            try:

                results["hands"] = self.detect_hands(
                    frame
                )

            except Exception as error:

                LOG.error(
                    "[HAND] Detection failed: %s",
                    error
                )

                LOG.error(
                    traceback.format_exc()
                )

                STATS.increment(
                    "errors"
                )

        # -------------------------------------------------------
        # Object detection
        # -------------------------------------------------------

        if ENABLE_OBJECTS and self.yolo_net is not None:

            try:

                results["objects"] = self.detect_objects(
                    frame
                )

            except Exception as error:

                LOG.error(
                    "[YOLO] Detection failed: %s",
                    error
                )

                LOG.error(
                    traceback.format_exc()
                )

                STATS.increment(
                    "errors"
                )

        # -------------------------------------------------------
        # Processing statistics
        # -------------------------------------------------------

        elapsed_ms = (
            time.perf_counter() - started
        ) * 1000.0

        STATS.add_processing_time(
            elapsed_ms
        )

        STATS.increment(
            "frames_processed"
        )

        STATS.increment(
            "face_detections",
            len(results["faces"])
        )

        STATS.increment(
            "hand_detections",
            len(results["hands"])
        )

        STATS.increment(
            "object_detections",
            len(results["objects"])
        )

        results["meta"] = {
            "width": width,
            "height": height,

            "processing_ms": round(
                elapsed_ms,
                2
            ),

            "timestamp": timestamp(),

            "opencv": cv2.__version__,

            "fps_estimate": round(
                1000.0 / max(elapsed_ms, 0.001),
                2
            )
        }
        return results



# ===============================================================
# GLOBAL MODEL MANAGER
# ===============================================================

MODELS = ModelManager()


# ===============================================================
# HTML DASHBOARD
# ===============================================================

HTML_PAGE = r"""
<!DOCTYPE html>
<html lang="en">

<head>

<meta charset="UTF-8">

<meta
    name="viewport"
    content="width=device-width, initial-scale=1.0"
>

<meta
    name="theme-color"
    content="#080c16"
>

<title>PyIMAnalisys LiveVision</title>

<style>

:root {
    color-scheme: dark;

    --background: #080c16;
    --panel: #111827;
    --panel-light: #172235;
    --border: #263449;
    --text: #e6edf7;
    --muted: #8fa0b8;
    --blue: #4ea1ff;
    --green: #39d98a;
    --red: #ff657a;
    --yellow: #ffc857;
    --purple: #b18cff;
}

* {
    box-sizing: border-box;
}

html {
    min-height: 100%;
}

body {
    margin: 0;
    padding: 18px;

    background: var(--background);

    color: var(--text);

    font-family:
        system-ui,
        -apple-system,
        BlinkMacSystemFont,
        "Segoe UI",
        sans-serif;
}

header {
    max-width: 1500px;

    margin: 0 auto 18px auto;

    display: flex;

    align-items: center;

    justify-content: space-between;

    gap: 12px;

    flex-wrap: wrap;
}

.brand h1 {
    margin: 0;

    font-size: 24px;

    letter-spacing: 0.3px;
}

.brand p {
    margin: 5px 0 0 0;

    color: var(--muted);

    font-size: 13px;
}

.status {
    display: flex;

    align-items: center;

    gap: 8px;

    padding: 8px 12px;

    border: 1px solid var(--border);

    background: var(--panel);

    border-radius: 30px;

    font-size: 12px;
}

.status-dot {
    width: 9px;
    height: 9px;

    border-radius: 50%;

    background: var(--red);
}

.status-dot.online {
    background: var(--green);

    box-shadow:
        0 0 10px rgba(57, 217, 138, 0.6);
}

.layout {
    max-width: 1500px;

    margin: 0 auto;

    display: grid;

    grid-template-columns:
        minmax(0, 1.7fr)
        minmax(280px, 0.8fr);

    gap: 16px;
}

.panel {
    background: var(--panel);

    border: 1px solid var(--border);

    border-radius: 14px;

    overflow: hidden;
}

.panel-header {
    padding: 13px 15px;

    border-bottom: 1px solid var(--border);

    display: flex;

    justify-content: space-between;

    align-items: center;

    gap: 10px;
}

.panel-header h2 {
    margin: 0;

    font-size: 14px;

    font-weight: 650;
}

.panel-body {
    padding: 14px;
}

.video-container {
    position: relative;

    width: 100%;

    min-height: 260px;

    background: #020409;

    overflow: hidden;

    border-radius: 10px;

    display: flex;

    align-items: center;

    justify-content: center;
}

#video {
    position: absolute;

    width: 100%;
    height: 100%;

    object-fit: contain;

    opacity: 1;

    pointer-events: auto;
}

#overlay {
    position: relative;

    display: block;

    width: 100%;

    height: auto;

    z-index: 2;
}

.video-placeholder {
    position: absolute;

    inset: 0;

    display: flex;

    align-items: center;

    justify-content: center;

    flex-direction: column;

    gap: 10px;

    color: var(--muted);

    text-align: center;

    padding: 20px;
}

.video-placeholder strong {
    color: var(--text);

    font-size: 15px;
}

.video-placeholder span {
    font-size: 12px;
}

.controls {
    display: flex;

    gap: 8px;

    flex-wrap: wrap;

    margin-top: 12px;
}

button {
    border: 1px solid var(--border);

    border-radius: 8px;

    padding: 10px 14px;

    color: var(--text);

    background: var(--panel-light);

    font-weight: 600;

    cursor: pointer;
}

button:hover {
    border-color: var(--blue);
}

button.primary {
    background: #1556a5;

    border-color: #287bd8;
}

button.danger {
    background: #662333;

    border-color: #9e3b52;
}

button:disabled {
    opacity: 0.45;

    cursor: not-allowed;
}

.side {
    display: flex;

    flex-direction: column;

    gap: 16px;
}

.metrics {
    display: grid;

    grid-template-columns:
        repeat(2, minmax(0, 1fr));

    gap: 9px;
}

.metric {
    padding: 12px;

    background: var(--panel-light);

    border: 1px solid var(--border);

    border-radius: 9px;
}

.metric-label {
    color: var(--muted);

    font-size: 11px;
}

.metric-value {
    margin-top: 5px;

    font-size: 21px;

    font-weight: 700;

    font-variant-numeric: tabular-nums;
}

.model-list {
    display: flex;

    flex-direction: column;

    gap: 8px;
}

.model-row {
    display: flex;

    justify-content: space-between;

    align-items: center;

    gap: 10px;

    padding: 9px 10px;

    border-radius: 8px;

    background: var(--panel-light);

    font-size: 12px;
}

.model-state {
    color: var(--red);

    font-weight: 700;
}

.model-state.ready {
    color: var(--green);
}

.model-error {
    color: var(--red);

    font-size: 11px;

    margin-top: 5px;

    overflow-wrap: anywhere;
}

.detection-list {
    display: flex;

    flex-direction: column;

    gap: 7px;

    max-height: 280px;

    overflow-y: auto;
}

.detection-item {
    display: flex;

    align-items: center;

    justify-content: space-between;

    gap: 10px;

    padding: 9px;

    background: var(--panel-light);

    border-radius: 8px;

    font-size: 12px;
}

.detection-name {
    font-weight: 650;
}

.detection-confidence {
    color: var(--muted);

    font-variant-numeric: tabular-nums;
}

.console {
    background: #05080e;

    border: 1px solid var(--border);

    border-radius: 8px;

    padding: 10px;

    min-height: 150px;

    max-height: 280px;

    overflow-y: auto;

    font-family:
        ui-monospace,
        SFMono-Regular,
        Consolas,
        monospace;

    font-size: 11px;

    line-height: 1.6;
}

.console-line {
    overflow-wrap: anywhere;
}

.console-time {
    color: #64748b;
}

.console-info {
    color: #8fc7ff;
}

.console-success {
    color: var(--green);
}

.console-warning {
    color: var(--yellow);
}

.console-error {
    color: var(--red);
}

.footer {
    max-width: 1500px;

    margin: 15px auto 0 auto;

    color: var(--muted);

    font-size: 11px;

    text-align: center;
}

.small {
    color: var(--muted);

    font-size: 11px;
}

@media (max-width: 900px) {

    .layout {
        grid-template-columns: 1fr;
    }

    body {
        padding: 10px;
    }

}

</style>

</head>

<body>

<header>

    <div class="brand">

        <h1>PyIMAnalisys LiveVision</h1>

        <p>
            OrbitABC · OpenCV DNN · aiohttp · Live camera analysis
        </p>

    </div>

    <div class="status">

        <span
            class="status-dot"
            id="connectionDot"
        ></span>

        <span id="connectionText">
            Disconnected
        </span>

    </div>

</header>


<main class="layout">

    <section class="panel">

        <div class="panel-header">

            <h2>Live Camera</h2>

            <span
                class="small"
                id="resolution"
            >
                Waiting for camera
            </span>

        </div>

        <div class="panel-body">

            <div class="video-container">

                <video
                    id="video"
                    autoplay
                    muted
                    playsinline
                ></video>

                <canvas id="overlay"></canvas>

                <div
                    class="video-placeholder"
                    id="placeholder"
                >

                    <strong>
                        LiveVision is waiting
                    </strong>

                    <span>
                        Start the camera to begin detection.
                    </span>

                </div>

            </div>

            <div class="controls">

                <button
                    class="primary"
                    id="startButton"
                >
                    Start camera
                </button>

                <button
                    class="danger"
                    id="stopButton"
                    disabled
                >
                    Stop camera
                </button>

                <button
                    id="reconnectButton"
                >
                    Reconnect
                </button>

            </div>

            <p class="small">
                Camera access requires localhost or a secure HTTPS origin.
                Detection runs on the Python backend.
            </p>

        </div>

    </section>


    <aside class="side">

        <section class="panel">

            <div class="panel-header">

                <h2>Performance</h2>

                <span class="small">
                    Live statistics
                </span>

            </div>

            <div class="panel-body">

                <div class="metrics">

                    <div class="metric">

                        <div class="metric-label">
                            Processing
                        </div>

                        <div
                            class="metric-value"
                            id="processing"
                        >
                            0 ms
                        </div>

                    </div>

                    <div class="metric">

                        <div class="metric-label">
                            Backend FPS
                        </div>

                        <div
                            class="metric-value"
                            id="fps"
                        >
                            0
                        </div>

                    </div>

                    <div class="metric">

                        <div class="metric-label">
                            Frames received
                        </div>

                        <div
                            class="metric-value"
                            id="received"
                        >
                            0
                        </div>

                    </div>

                    <div class="metric">

                        <div class="metric-label">
                            Frames processed
                        </div>

                        <div
                            class="metric-value"
                            id="processed"
                        >
                            0
                        </div>

                    </div>

                </div>

            </div>

        </section>


        <section class="panel">

            <div class="panel-header">

                <h2>Model Status</h2>

                <span class="small">
                    Backend
                </span>

            </div>

            <div class="panel-body">

                <div
                    class="model-list"
                    id="modelList"
                >

                    <div class="small">
                        Waiting for model status...
                    </div>

                </div>

            </div>

        </section>


        <section class="panel">

            <div class="panel-header">

                <h2>Detections</h2>

                <span
                    class="small"
                    id="detectionCount"
                >
                    0
                </span>

            </div>

            <div class="panel-body">

                <div
                    class="detection-list"
                    id="detectionList"
                >

                    <div class="small">
                        No detections yet.
                    </div>

                </div>

            </div>

        </section>

    </aside>


    <section class="panel">

        <div class="panel-header">

            <h2>LiveVision Console</h2>

            <button
                id="clearConsole"
            >
                Clear
            </button>

        </div>

        <div class="panel-body">

            <div
                class="console"
                id="console"
            ></div>

        </div>

    </section>

</main>


<div class="footer">

    PyIMAnalisys 0.2.0 · OrbitABC · LiveVision

</div>


<script>

"use strict";


/* ============================================================
   DOM REFERENCES
   ============================================================ */

const video = document.getElementById("video");

const canvas = document.getElementById("overlay");

const context = canvas.getContext("2d");

const placeholder = document.getElementById("placeholder");

const startButton = document.getElementById("startButton");

const stopButton = document.getElementById("stopButton");

const reconnectButton = document.getElementById("reconnectButton");

const connectionDot = document.getElementById("connectionDot");

const connectionText = document.getElementById("connectionText");

const consoleElement = document.getElementById("console");

const modelList = document.getElementById("modelList");

const detectionList = document.getElementById("detectionList");

const detectionCount = document.getElementById("detectionCount");


/* ============================================================
   APPLICATION STATE
   ============================================================ */

let cameraStream = null;

let socket = null;

let cameraRunning = false;

let socketConnected = false;

let sending = false;

let lastFrameTime = 0;

let frameInterval = 1000 / 8;

let frameCounter = 0;

let lastResults = null;

let reconnectAttempts = 0;

let maximumReconnectAttempts = 10;

let reconnectTimer = null;

let statsTimer = null;

let performanceFrames = 0;

let performanceStarted = performance.now();


/* ============================================================
   CONSOLE
   ============================================================ */

function consoleLog(message, type = "info") {

    const line = document.createElement("div");

    line.className = "console-line";

    const time = new Date().toLocaleTimeString();

    const timeSpan = document.createElement("span");

    timeSpan.className = "console-time";

    timeSpan.textContent = "[" + time + "] ";

    const messageSpan = document.createElement("span");

    messageSpan.className = "console-" + type;

    messageSpan.textContent = message;

    line.appendChild(timeSpan);

    line.appendChild(messageSpan);

    consoleElement.appendChild(line);

    while (consoleElement.children.length > 150) {

        consoleElement.removeChild(
            consoleElement.firstChild
        );

    }

    consoleElement.scrollTop = consoleElement.scrollHeight;

}


document.getElementById("clearConsole").addEventListener(
    "click",
    () => {
        consoleElement.innerHTML = "";
    }
);


/* ============================================================
   CONNECTION STATUS
   ============================================================ */

function setConnectionStatus(connected, message) {

    socketConnected = connected;

    connectionDot.classList.toggle(
        "online",
        connected
    );

    connectionText.textContent = message;

}


/* ============================================================
   WEBSOCKET URL
   ============================================================ */

function websocketURL() {

    const protocol = (
        location.protocol === "https:"
    ) ? "wss:" : "ws:";

    return (
        protocol
        + "//"
        + location.host
        + "/ws"
    );

}


/* ============================================================
   WEBSOCKET CONNECTION
   ============================================================ */

function connectWebSocket() {

    if (
        socket
        && (
            socket.readyState === WebSocket.OPEN
            || socket.readyState === WebSocket.CONNECTING
        )
    ) {

        return;

    }

    consoleLog(
        "Connecting to Python backend...",
        "info"
    );

    setConnectionStatus(
        false,
        "Connecting"
    );

    try {

        socket = new WebSocket(
            websocketURL()
        );

        socket.binaryType = "arraybuffer";

        socket.onopen = () => {

            reconnectAttempts = 0;

            setConnectionStatus(
                true,
                "Backend connected"
            );

            consoleLog(
                "WebSocket connected.",
                "success"
            );

        };


        socket.onmessage = event => {

            if (typeof event.data !== "string") {
                return;
            }

            try {

                const data = JSON.parse(
                    event.data
                );

                handleServerMessage(
                    data
                );

            } catch (error) {

                consoleLog(
                    "Invalid server response: " + error,
                    "error"
                );

            }

        };


        socket.onerror = () => {

            consoleLog(
                "WebSocket communication error.",
                "error"
            );

        };


        socket.onclose = () => {

            setConnectionStatus(
                false,
                "Disconnected"
            );

            consoleLog(
                "WebSocket disconnected.",
                "warning"
            );

            if (cameraRunning) {

                scheduleReconnect();

            }

        };

    } catch (error) {

        consoleLog(
            "Connection failed: " + error,
            "error"
        );

        scheduleReconnect();

    }

}


/* ============================================================
   RECONNECT
   ============================================================ */

function scheduleReconnect() {

    if (!cameraRunning) {
        return;
    }

    if (
        reconnectAttempts >= maximumReconnectAttempts
    ) {

        consoleLog(
            "Maximum reconnect attempts reached.",
            "error"
        );

        return;

    }

    if (reconnectTimer !== null) {
        return;
    }

    reconnectAttempts++;

    const delay = Math.min(
        1000 * reconnectAttempts,
        10000
    );

    consoleLog(
        "Reconnecting in " + delay + " ms...",
        "warning"
    );

    reconnectTimer = setTimeout(
        () => {

            reconnectTimer = null;

            connectWebSocket();

        },
        delay
    );

}


/* ============================================================
   CAMERA INITIALIZATION
   ============================================================ */

async function startCamera() {

    if (cameraRunning) {
        return;
    }

    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {

        consoleLog(
            "Browser does not support getUserMedia.",
            "error"
        );

        return;

    }

    try {

        consoleLog(
            "Requesting camera permission...",
            "info"
        );

        cameraStream = await navigator.mediaDevices.getUserMedia({

            video: {

                facingMode: "user",

                width: {
                    ideal: 640
                },

                height: {
                    ideal: 480
                },

                frameRate: {
                    ideal: 15,
                    max: 30
                }

            },

            audio: false

        });

        video.srcObject = cameraStream;

        await video.play();

        cameraRunning = true;

        placeholder.style.display = "none";

        startButton.disabled = true;

        stopButton.disabled = false;

        canvas.width = video.videoWidth;

        canvas.height = video.videoHeight;

        document.getElementById(
            "resolution"
        ).textContent = (
            video.videoWidth
            + " × "
            + video.videoHeight
        );

        consoleLog(
            "Camera started: "
            + video.videoWidth
            + "x"
            + video.videoHeight,
            "success"
        );

        connectWebSocket();

        startFrameLoop();

    } catch (error) {

        consoleLog(
            "Camera initialization failed: " + error.message,
            "error"
        );

    }

}


/* ============================================================
   CAMERA SHUTDOWN
   ============================================================ */

function stopCamera() {

    cameraRunning = false;

    sending = false;

    if (cameraStream) {

        for (const track of cameraStream.getTracks()) {

            track.stop();

        }

        cameraStream = null;

    }

    video.srcObject = null;

    if (socket) {

        socket.close();

        socket = null;

    }

    if (reconnectTimer !== null) {

        clearTimeout(
            reconnectTimer
        );

        reconnectTimer = null;

    }

    context.clearRect(
        0,
        0,
        canvas.width,
        canvas.height
    );

    startButton.disabled = false;

    stopButton.disabled = true;

    placeholder.style.display = "flex";

    setConnectionStatus(
        false,
        "Camera stopped"
    );

    consoleLog(
        "Camera stopped.",
        "warning"
    );

}


/* ============================================================
   CAMERA BUTTONS
   ============================================================ */

startButton.addEventListener(
    "click",
    startCamera
);

stopButton.addEventListener(
    "click",
    stopCamera
);

reconnectButton.addEventListener(
    "click",
    () => {

        if (socket) {
            socket.close();
            socket = null;
        }

        connectWebSocket();

    }
);


/* ============================================================
   FRAME TRANSMISSION
   ============================================================ */

const frameCanvas = document.createElement("canvas");

const frameContext = frameCanvas.getContext(
    "2d",
    {
        alpha: false
    }
);


function startFrameLoop() {

    requestAnimationFrame(
        frameLoop
    );

}


function frameLoop(now) {

    requestAnimationFrame(
        frameLoop
    );

    if (!cameraRunning) {
        return;
    }

    if (!socketConnected) {
        return;
    }

    if (sending) {
        return;
    }

    if (now - lastFrameTime < frameInterval) {
        return;
    }

    if (
        video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA
    ) {

        return;

    }

    lastFrameTime = now;

    sendCameraFrame();

}


/* ============================================================
   FRAME ENCODING AND SENDING
   ============================================================ */

function sendCameraFrame() {

    if (
        !socket
        || socket.readyState !== WebSocket.OPEN
    ) {

        return;

    }

    if (sending) {
        return;
    }

    sending = true;

    const width = Math.min(
        video.videoWidth,
        960
    );

    const scale = width / video.videoWidth;

    const height = Math.round(
        video.videoHeight * scale
    );

    frameCanvas.width = width;

    frameCanvas.height = height;

    frameContext.drawImage(
        video,
        0,
        0,
        width,
        height
    );

    frameCanvas.toBlob(
        blob => {

            if (!blob) {

                sending = false;

                return;

            }

            if (
                !socket
                || socket.readyState !== WebSocket.OPEN
            ) {

                sending = false;

                return;

            }

            blob.arrayBuffer().then(
                buffer => {

                    if (
                        socket
                        && socket.readyState === WebSocket.OPEN
                    ) {

                        socket.send(
                            buffer
                        );

                        frameCounter++;

                    }

                    sending = false;

                }
            ).catch(
                error => {

                    sending = false;

                    consoleLog(
                        "Frame encoding error: " + error,
                        "error"
                    );

                }
            );

        },
        "image/jpeg",
        0.65
    );

}


/* ============================================================
   SERVER MESSAGE HANDLER
   ============================================================ */

function handleServerMessage(data) {

    if (data.type === "hello") {

        consoleLog(
            "Backend ready. Session: " + data.session,
            "success"
        );

        if (data.models) {

            updateModelList(
                data.models
            );

        }

        return;

    }

    if (data.type === "status") {

        updateModelList(
            data.models
        );

        return;

    }

    if (data.type === "error") {

        consoleLog(
            data.message || "Backend error",
            "error"
        );

        return;

    }

    if (data.type === "result") {

        lastResults = data;

        drawDetections(
            data
        );

        updateDetectionList(
            data
        );

        updateFrameMetrics(
            data
        );

        return;

    }

}


/* ============================================================
   MODEL STATUS DISPLAY
   ============================================================ */

function updateModelList(models) {

    if (!models) {
        return;
    }

    modelList.innerHTML = "";

    const names = [
        ["face", "YuNet Face"],
        ["palm", "MediaPipe Palm"],
        ["hand", "MediaPipe Hand"],
        ["yolo", "YOLO26"]
    ];

    for (const [key, label] of names) {

        const model = models[key];

        if (!model) {
            continue;
        }

        const row = document.createElement("div");

        row.className = "model-row";

        const name = document.createElement("span");

        name.textContent = label;

        const state = document.createElement("span");

        state.className = "model-state";

        if (model.loaded) {

            state.textContent = "READY";

            state.classList.add(
                "ready"
            );

        } else {

            state.textContent = "FAILED";

        }

        row.appendChild(name);

        row.appendChild(state);

        modelList.appendChild(row);

        if (model.error) {

            const error = document.createElement("div");

            error.className = "model-error";

            error.textContent = model.error;

            modelList.appendChild(error);

        }

    }

}


/* ============================================================
   CANVAS SIZING
   ============================================================ */

function prepareCanvas(data) {

    const width = (
        data.meta
        && data.meta.width
    ) || video.videoWidth;

    const height = (
        data.meta
        && data.meta.height
    ) || video.videoHeight;

    if (
        canvas.width !== width
        || canvas.height !== height
    ) {

        canvas.width = width;

        canvas.height = height;

    }

}


/* ============================================================
   BOX DRAWING
   ============================================================ */

function drawBox(
    box,
    color,
    label,
    confidence
) {

    if (!box || box.length < 4) {
        return;
    }

    const x1 = box[0];

    const y1 = box[1];

    const x2 = box[2];

    const y2 = box[3];

    const width = x2 - x1;

    const height = y2 - y1;

    context.strokeStyle = color;

    context.lineWidth = Math.max(
        2,
        canvas.width / 400
    );

    context.strokeRect(
        x1,
        y1,
        width,
        height
    );

    const text = (
        label
        + " "
        + Math.round(confidence * 100)
        + "%"
    );

    context.font = (
        Math.max(12, canvas.width / 65)
        + "px sans-serif"
    );

    const textWidth = context.measureText(
        text
    ).width;

    const textHeight = Math.max(
        20,
        canvas.width / 45
    );

    context.fillStyle = color;

    context.fillRect(
        x1,
        Math.max(0, y1 - textHeight),
        textWidth + 10,
        textHeight
    );

    context.fillStyle = "#05080e";

    context.fillText(
        text,
        x1 + 5,
        Math.max(
            13,
            y1 - 5
        )
    );

}


/* ============================================================
   HAND SKELETON
   ============================================================ */

const HAND_CONNECTIONS = [

    [0, 1],
    [1, 2],
    [2, 3],
    [3, 4],

    [0, 5],
    [5, 6],
    [6, 7],
    [7, 8],

    [5, 9],
    [9, 10],
    [10, 11],
    [11, 12],

    [9, 13],
    [13, 14],
    [14, 15],
    [15, 16],

    [13, 17],
    [17, 18],
    [18, 19],
    [19, 20],

    [0, 17]

];


function drawHand(hand) {

    const landmarks = hand.landmarks;

    if (
        !landmarks
        || landmarks.length !== 21
    ) {

        return;

    }

    context.lineWidth = Math.max(
        2,
        canvas.width / 500
    );

    context.strokeStyle = "#b18cff";

    context.fillStyle = "#e4d7ff";

    for (const connection of HAND_CONNECTIONS) {

        const first = landmarks[
            connection[0]
        ];

        const second = landmarks[
            connection[1]
        ];

        context.beginPath();

        context.moveTo(
            first[0],
            first[1]
        );

        context.lineTo(
            second[0],
            second[1]
        );

        context.stroke();

    }

    for (let index = 0; index < landmarks.length; index++) {

        const point = landmarks[index];

        context.beginPath();

        context.arc(
            point[0],
            point[1],
            Math.max(
                3,
                canvas.width / 250
            ),
            0,
            Math.PI * 2
        );

        context.fill();

    }

    const box = hand.box;

    if (box) {

        drawBox(
            box,
            "#b18cff",
            hand.handedness || "Hand",
            hand.presence || 0
        );

    }

}


/* ============================================================
   DRAW ALL DETECTIONS
   ============================================================ */

function drawDetections(data) {

    prepareCanvas(
        data
    );

    context.clearRect(
        0,
        0,
        canvas.width,
        canvas.height
    );

    if (!data.faces) {
        data.faces = [];
    }

    if (!data.hands) {
        data.hands = [];
    }

    if (!data.objects) {
        data.objects = [];
    }

    for (const face of data.faces) {

        drawBox(
            face.box,
            "#39d98a",
            "Face",
            face.confidence
        );

    }

    for (const object of data.objects) {

        drawBox(
            object.box,
            "#4ea1ff",
            object.label,
            object.confidence
        );

    }

    for (const hand of data.hands) {

        drawHand(
            hand
        );

    }

}


/* ============================================================
   DETECTION LIST
   ============================================================ */

function updateDetectionList(data) {

    const items = [];

    for (const face of data.faces || []) {

        items.push({
            name: "Face",
            confidence: face.confidence
        });

    }

    for (const hand of data.hands || []) {

        items.push({
            name: (
                hand.handedness
                + " hand"
            ),

            confidence: hand.presence
        });

    }

    for (const object of data.objects || []) {

        items.push({
            name: object.label,
            confidence: object.confidence
        });

    }

    detectionCount.textContent = (
        items.length
        + " detected"
    );

    detectionList.innerHTML = "";

    if (!items.length) {

        const empty = document.createElement("div");

        empty.className = "small";

        empty.textContent = "No detections in this frame.";

        detectionList.appendChild(
            empty
        );

        return;

    }

    for (const item of items) {

        const row = document.createElement("div");

        row.className = "detection-item";

        const name = document.createElement("span");

        name.className = "detection-name";

        name.textContent = item.name;

        const confidence = document.createElement("span");

        confidence.className = "detection-confidence";

        confidence.textContent = (
            Math.round(
                item.confidence * 100
            )
            + "%"
        );

        row.appendChild(name);

        row.appendChild(confidence);

        detectionList.appendChild(row);

    }

}


/* ============================================================
   FRAME METRICS
   ============================================================ */

function updateFrameMetrics(data) {

    const meta = data.meta || {};

    document.getElementById(
        "processing"
    ).textContent = (
        meta.processing_ms || 0
    ) + " ms";

    document.getElementById(
        "fps"
    ).textContent = (
        meta.fps_estimate || 0
    );

    performanceFrames++;

    const now = performance.now();

    const elapsed = now - performanceStarted;

    if (elapsed >= 1000) {

        const browserFPS = (
            performanceFrames * 1000 / elapsed
        );

        performanceFrames = 0;

        performanceStarted = now;

        if (meta.width && meta.height) {

            document.getElementById(
                "resolution"
            ).textContent = (
                meta.width
                + " × "
                + meta.height
            );

        }

    }

}


/* ============================================================
   BACKEND STATISTICS
   ============================================================ */

async function updateStatistics() {

    try {

        const response = await fetch(
            "/api/status",
            {
                cache: "no-store"
            }
        );

        if (!response.ok) {
            return;
        }

        const data = await response.json();

        const stats = data.statistics || {};

        document.getElementById(
            "received"
        ).textContent = (
            stats.frames_received || 0
        );

        document.getElementById(
            "processed"
        ).textContent = (
            stats.frames_processed || 0
        );

        if (data.models) {

            updateModelList(
                data.models
            );

        }

    } catch (error) {

        // The dashboard remains usable if the statistics
        // endpoint is temporarily unavailable.

    }

}


/* ============================================================
   INITIALIZATION
   ============================================================ */

consoleLog(
    "LiveVision dashboard initialized.",
    "success"
);

consoleLog(
    "Waiting for Python backend.",
    "info"
);

updateStatistics();

statsTimer = setInterval(
    updateStatistics,
    2000
);


/* ============================================================
   PAGE SHUTDOWN
   ============================================================ */

window.addEventListener(
    "beforeunload",
    () => {

        cameraRunning = false;

        if (cameraStream) {

            for (const track of cameraStream.getTracks()) {

                track.stop();

            }

        }

        if (socket) {
            socket.close();
        }

        if (statsTimer) {
            clearInterval(statsTimer);
        }

    }
);

</script>

</body>

</html>
"""


# ===============================================================
# AIOHTTP APPLICATION
# ===============================================================

class LiveVisionServer:

    def __init__(self):

        self.app = web.Application(
            client_max_size=MAX_FRAME_SIZE
        )

        self.app.add_routes([
            web.get("/", self.index),
            web.get("/ws", self.websocket_handler),
            web.get("/api/status", self.status_handler),
            web.get("/health", self.health_handler),
            web.get("/favicon.ico", self.favicon_handler)
        ])

        self.clients = set()

        self.started_at = time.time()

        self.frame_semaphore = asyncio.Semaphore(
            1
        )

        self.processing_lock = asyncio.Lock()

        self.app.on_startup.append(
            self.startup
        )

        self.app.on_shutdown.append(
            self.shutdown
        )

    # -----------------------------------------------------------
    # Startup
    # -----------------------------------------------------------

    async def startup(self, app):

        LOG.info(
            "Starting LiveVision backend"
        )

        LOG.info(
            "Loading ONNX models..."
        )

        await asyncio.to_thread(
            MODELS.load_models
        )

        LOG.info(
            "Model initialization finished"
        )

        LOG.info(
            "HTTP server ready"
        )

    # -----------------------------------------------------------
    # Shutdown
    # -----------------------------------------------------------

    async def shutdown(self, app):

        LOG.info(
            "Shutting down LiveVision"
        )

        for client in list(self.clients):

            try:

                await client.close(
                    code=1001,
                    message=b"Server shutdown"
                )

            except Exception:
                pass

        self.clients.clear()

        LOG.info(
            "Final statistics: %s",
            STATS.snapshot()
        )

    # -----------------------------------------------------------
    # Index
    # -----------------------------------------------------------

    async def index(self, request):

        return web.Response(
            text=HTML_PAGE,
            content_type="text/html",
            charset="utf-8"
        )

    # -----------------------------------------------------------
    # Favicon
    # -----------------------------------------------------------

    async def favicon_handler(self, request):

        return web.Response(
            status=204
        )

    # -----------------------------------------------------------
    # Health
    # -----------------------------------------------------------

    async def health_handler(self, request):

        statuses = MODEL_STATUS.snapshot()

        return web.json_response({
            "status": "running",

            "application": APP_NAME,

            "version": APP_VERSION,

            "codename": APP_CODENAME,

            "models": statuses,

            "statistics": STATS.snapshot(),

            "timestamp": timestamp()
        })

    # -----------------------------------------------------------
    # Status
    # -----------------------------------------------------------

    async def status_handler(self, request):

        return web.json_response({
            "application": APP_NAME,

            "version": APP_VERSION,

            "models": MODEL_STATUS.snapshot(),

            "statistics": STATS.snapshot(),

            "server": {
                "host": HOST,
                "port": PORT,
                "python": platform.python_version(),
                "platform": platform.platform(),
                "opencv": cv2.__version__,
                "numpy": np.__version__
            }
        })

    # -----------------------------------------------------------
    # WebSocket error helper
    # -----------------------------------------------------------

    async def send_error(
        self,
        websocket,
        message
    ):

        try:

            await websocket.send_json({
                "type": "error",
                "message": str(message)
            })

        except Exception:
            pass

    # -----------------------------------------------------------
    # Send model status
    # -----------------------------------------------------------

    async def send_model_status(self, websocket):

        try:

            await websocket.send_json({
                "type": "status",
                "models": MODEL_STATUS.snapshot()
            })

        except Exception:
            pass

    # -----------------------------------------------------------
    # WebSocket connection
    # -----------------------------------------------------------

    async def websocket_handler(self, request):

        websocket = web.WebSocketResponse(
            heartbeat=30,
            max_msg_size=MAX_FRAME_SIZE,
            compress=False
        )

        await websocket.prepare(
            request
        )

        self.clients.add(
            websocket
        )

        STATS.increment(
            "websocket_connections"
        )

        session_id = (
            hex(id(websocket))[2:]
        )

        LOG.info(
            "[WS] Client connected: %s",
            session_id
        )

        await websocket.send_json({
            "type": "hello",

            "session": session_id,

            "application": APP_NAME,

            "version": APP_VERSION,

            "models": MODEL_STATUS.snapshot()
        })

        try:

            async for message in websocket:

                if message.type == web.WSMsgType.BINARY:

                    await self.handle_binary_frame(
                        websocket,
                        message.data
                    )

                elif message.type == web.WSMsgType.TEXT:

                    await self.handle_text_message(
                        websocket,
                        message.data
                    )

                elif message.type == web.WSMsgType.ERROR:

                    LOG.error(
                        "[WS] WebSocket error: %s",
                        websocket.exception()
                    )

                    break

                elif message.type in (
                    web.WSMsgType.CLOSE,
                    web.WSMsgType.CLOSED,
                    web.WSMsgType.CLOSING
                ):

                    break

        except asyncio.CancelledError:

            raise

        except Exception as error:

            LOG.error(
                "[WS] Client handler error: %s",
                error
            )

            LOG.error(
                traceback.format_exc()
            )

        finally:

            self.clients.discard(
                websocket
            )

            STATS.increment(
                "websocket_disconnects"
            )

            LOG.info(
                "[WS] Client disconnected: %s",
                session_id
            )

        return websocket

    # -----------------------------------------------------------
    # Text messages
    # -----------------------------------------------------------

    async def handle_text_message(
        self,
        websocket,
        message
    ):

        try:

            data = json.loads(
                message
            )

        except Exception:

            await self.send_error(
                websocket,
                "Invalid JSON message"
            )

            return

        command = data.get(
            "command"
        )

        if command == "status":

            await self.send_model_status(
                websocket
            )

            return

        if command == "ping":

            await websocket.send_json({
                "type": "pong",
                "timestamp": timestamp()
            })

            return

        if command == "set_fps":

            requested = int(
                data.get(
                    "fps",
                    DEFAULT_FRAME_RATE
                )
            )

            requested = clamp(
                requested,
                MIN_FRAME_RATE,
                MAX_FRAME_RATE
            )

            await websocket.send_json({
                "type": "ack",
                "fps": requested
            })

            return

        await self.send_error(
            websocket,
            "Unknown command"
        )

    # -----------------------------------------------------------
    # Binary JPEG frames
    # -----------------------------------------------------------

    async def handle_binary_frame(
        self,
        websocket,
        frame_data
    ):

        if not frame_data:

            STATS.increment(
                "frames_rejected"
            )

            return

        if len(frame_data) > MAX_FRAME_SIZE:

            STATS.increment(
                "frames_rejected"
            )

            await self.send_error(
                websocket,
                "Frame exceeds maximum size"
            )

            return

        STATS.increment(
            "frames_received"
        )

        # Decode the JPEG frame.

        try:

            encoded = np.frombuffer(
                frame_data,
                dtype=np.uint8
            )

            frame = cv2.imdecode(
                encoded,
                cv2.IMREAD_COLOR
            )

        except Exception as error:

            STATS.increment(
                "frames_rejected"
            )

            await self.send_error(
                websocket,
                "JPEG decode failed: %s" % error
            )

            return

        if frame is None:

            STATS.increment(
                "frames_rejected"
            )

            return

        if frame.ndim != 3:

            STATS.increment(
                "frames_rejected"
            )

            return

        # Limit the amount of concurrent OpenCV work.
        #
        # Each WebSocket frame is processed by the same model
        # instances. Running concurrent forward() operations
        # on one cv2.dnn.Net is not safe.

        if self.frame_semaphore.locked():

            STATS.increment(
                "frames_rejected"
            )

            return

        async with self.frame_semaphore:

            try:

                results = await asyncio.to_thread(
                    MODELS.process_frame,
                    frame
                )

            except Exception as error:

                STATS.increment(
                    "errors"
                )

                LOG.error(
                    "[FRAME] Processing failed: %s",
                    error
                )

                LOG.error(
                    traceback.format_exc()
                )

                await self.send_error(
                    websocket,
                    "Frame processing failed: %s" % error
                )

                return

        # Do not send a result to a closed client.

        if websocket.closed:
            return

        results["type"] = "result"

        try:
            await websocket.send_json(results)
        except (ConnectionError, OSError, RuntimeError):
            return


# ===============================================================
# SERVER INSTANCE
# ===============================================================

SERVER = LiveVisionServer()


# ===============================================================
# SERVER STARTUP
# ===============================================================

def print_startup_banner():

    print()

    print(
        "=============================================================="
    )

    print(
        "             PyIMAnalisys LiveVision"
    )

    print(
        "                  OrbitABC 0.2.0"
    )

    print(
        "=============================================================="
    )

    print(
        "Python:  %s" % platform.python_version()
    )

    print(
        "OpenCV:  %s" % cv2.__version__
    )

    print(
        "NumPy:   %s" % np.__version__
    )

    print(
        "aiohttp: aiohttp.web"
    )

    print(
        "Project: %s" % BASE_DIR
    )

    print(
        "Host:    %s" % HOST
    )

    print(
        "Port:    %s" % PORT
    )

    print()

    print(
        "Dashboard:"
    )

    print(
        "  http://127.0.0.1:%s" % PORT
    )

    print()

    print(
        "Health:"
    )

    print(
        "  http://127.0.0.1:%s/health" % PORT
    )

    print()

    print(
        "API:"
    )

    print(
        "  http://127.0.0.1:%s/api/status" % PORT
    )

    print()

    print(
        "=============================================================="
    )

    print()


# ===============================================================
# MAIN
# ===============================================================

def main():

    print_startup_banner()

    LOG.info(
        "OpenCV: %s",
        cv2.__version__
    )

    LOG.info(
        "NumPy: %s",
        np.__version__
    )

    LOG.info(
        "aiohttp: aiohttp.web"
    )

    LOG.info(
        "Project directory: %s",
        BASE_DIR
    )

    LOG.info(
        "Server host: %s",
        HOST
    )

    LOG.info(
        "Server port: %s",
        PORT
    )

    LOG.info(
        "Model initialization will run during aiohttp startup"
    )

    web.run_app(
        SERVER.app,

        host=HOST,

        port=PORT,

        print=None,

        access_log=None,

        shutdown_timeout=10
    )


# ===============================================================
# ENTRY POINT
# ===============================================================

if __name__ == "__main__":

    try:

        main()

    except KeyboardInterrupt:

        print()

        LOG.info(
            "LiveVision stopped by user"
        )

    except Exception as error:

        LOG.error(
            "Fatal server error: %s",
            error
        )

        LOG.error(
            traceback.format_exc()
        )

        sys.exit(1)
