#!/usr/bin/env python3

from pathlib import Path
import sys


BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_FILES = [
    "models/face/face_detection_yunet_2023mar.onnx",
    "models/handpose/palm_detection_mediapipe_2023feb.onnx",
    "models/handpose/handpose_estimation_mediapipe_2023feb.onnx",
    "models/sign_language/american/asl_cnn_model.onnx",
    "models/yolo/yolo26x.onnx",
]


def main() -> int:
    missing = []
    pointers = []

    for relative_path in MODEL_FILES:
        path = BASE_DIR / relative_path
        if not path.is_file():
            missing.append(relative_path)
            continue
        with path.open("rb") as model_file:
            header = model_file.read(64)
        if header.startswith(b"version https://git-lfs.github.com/spec/v1"):
            pointers.append(relative_path)

    if missing or pointers:
        if missing:
            print("Missing model files:")
            for path in missing:
                print(f"  - {path}")
        if pointers:
            print("Git LFS pointer files detected:")
            for path in pointers:
                print(f"  - {path}")
        print("\nInstall Git LFS and download the model assets:")
        print("  git lfs install")
        print("  git lfs pull")
        return 1

    print("All declared model assets are present.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
