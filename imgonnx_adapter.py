#!/usr/bin/env python3
from pathlib import Path
"""
imgonnx_adapter.py
Chitra Tiny ONNX text-to-image adapter for imgonnx.py

Pipeline:
    Tokenizer
        |
    Text Encoder
        |
    Transformer (classifier-free guidance)
        |
    VAE Decoder
        |
    RGB Image
"""

import os
import numpy as np


# Chitra Tiny model configuration
LATENT_CHANNELS = 4
LATENT_SIZE = 32
TEXT_LENGTH = 77
TEXT_DIMENSION = 768
OUTPUT_SIZE = 256

LATENT_SCALE = 0.18215
DEFAULT_GUIDANCE = 7.0
DEFAULT_NEGATIVE_PROMPT = ""


class ChitraAdapterError(Exception):
    pass


def get_component(components, *names):
    """Retrieve a component using one of its accepted names."""

    for name in names:
        if name in components and components[name] is not None:
            return components[name]

    raise ChitraAdapterError(
        "Missing component: " + ", ".join(names)
    )


def resolve_tokenizer_path(value):
    if isinstance(value, Path):
        value = str(value)
    """Resolve a tokenizer file or tokenizer directory."""

    if isinstance(value, str):
        if os.path.isdir(value):
            value = os.path.join(value, "tokenizer.json")

        if not os.path.isfile(value):
            raise ChitraAdapterError(
                "Tokenizer file not found: " + value
            )

        return value

    raise ChitraAdapterError(
        "Tokenizer must be a filesystem path."
    )


def load_tokenizer(path):
    """Load the Hugging Face Tokenizers JSON tokenizer."""

    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise ChitraAdapterError(
            "Missing dependency: tokenizers. "
            "Install it with: pip install tokenizers"
        ) from exc

    path = resolve_tokenizer_path(path)

    try:
        return Tokenizer.from_file(path)
    except Exception as exc:
        raise ChitraAdapterError(
            "Could not load tokenizer: " + str(exc)
        ) from exc


def run_network(net, inputs):
    """Execute a loaded OpenCV ONNX component."""
    if isinstance(net, dict):
        net = net.get("net", net.get("model", net.get("network")))
    if net is None or not hasattr(net, "setInput"):
        raise ChitraAdapterError("Could not find OpenCV Net in component dictionary.")
    try:
        for name, value in inputs.items():
            net.setInput(np.ascontiguousarray(value), name)
        output = net.forward()
        if isinstance(output, (list, tuple)):
            output = output[0]
        return np.asarray(output)
    except Exception as exc:
        raise ChitraAdapterError("OpenCV DNN execution failed: " + str(exc)) from exc

def encode_prompt(tokenizer, text_encoder, prompt):
    """Tokenize and encode one prompt."""

    encoded = tokenizer.encode(prompt)

    ids = list(encoded.ids)
    mask = list(encoded.attention_mask)

    if len(ids) > TEXT_LENGTH:
        ids = ids[:TEXT_LENGTH]
        mask = mask[:TEXT_LENGTH]

    padding = TEXT_LENGTH - len(ids)

    ids.extend([0] * padding)
    mask.extend([0] * padding)

    input_ids = np.asarray(
        [ids],
        dtype=np.int64
    )

    attention_mask = np.asarray(
        [mask],
        dtype=np.int64
    )

    hidden_states = run_network(
        text_encoder,
        {
            "input_ids": input_ids,
            "attention_mask": attention_mask
        }
    )

    hidden_states = np.asarray(
        hidden_states,
        dtype=np.float32
    )

    if hidden_states.shape != (1, TEXT_LENGTH, TEXT_DIMENSION):
        raise ChitraAdapterError(
            "Unexpected text encoder output shape: "
            + str(hidden_states.shape)
        )

    return hidden_states, attention_mask.astype(bool)


def encode_prompts(tokenizer, text_encoder, prompt, negative_prompt):
    """Encode positive and negative prompts."""

    positive, positive_mask = encode_prompt(
        tokenizer,
        text_encoder,
        prompt
    )

    negative, negative_mask = encode_prompt(
        tokenizer,
        text_encoder,
        negative_prompt
    )

    embeddings = np.concatenate(
        [positive, negative],
        axis=0
    )

    masks = np.concatenate(
        [positive_mask, negative_mask],
        axis=0
    )

    return embeddings, masks


def report_progress(progress, current, total):
    """Report generation progress to imgonnx.py."""

    if progress is None:
        return

    fraction = current / total

    if callable(progress):
        try:
            progress(current, total)
            return
        except TypeError:
            try:
                progress(fraction)
                return
            except TypeError:
                pass

    if hasattr(progress, "update"):
        try:
            progress.update(current, total)
            return
        except TypeError:
            try:
                progress.update(fraction)
                return
            except TypeError:
                pass

    if hasattr(progress, "set_progress"):
        progress.set_progress(fraction)


def denoise(
    transformer,
    embeddings,
    masks,
    steps,
    guidance,
    progress
):
    """Run Chitra's classifier-free guidance denoising loop."""

    if steps < 1:
        raise ChitraAdapterError(
            "Steps must be greater than zero."
        )

    rng = np.random.default_rng()

    latent = rng.standard_normal(
        (1, LATENT_CHANNELS, LATENT_SIZE, LATENT_SIZE)
    ).astype(np.float32)

    timesteps = np.linspace(
        1.0,
        0.0,
        steps + 1,
        dtype=np.float32
    )

    for index in range(steps):

        model_input = np.concatenate(
            [latent, latent],
            axis=0
        )

        timestep_input = np.full(
            (2,),
            timesteps[index],
            dtype=np.float32
        )

        velocity = run_network(
            transformer,
            {
                "x": model_input,
                "t": timestep_input,
                "txt": embeddings,
                "txt_mask": masks
            }
        )

        velocity = np.asarray(
            velocity,
            dtype=np.float32
        )

        expected_shape = (
            2,
            LATENT_CHANNELS,
            LATENT_SIZE,
            LATENT_SIZE
        )

        if velocity.shape != expected_shape:
            raise ChitraAdapterError(
                "Unexpected transformer output shape: "
                + str(velocity.shape)
            )

        positive_velocity = velocity[:1]
        negative_velocity = velocity[1:]

        guided_velocity = (
            negative_velocity
            + guidance * (
                positive_velocity - negative_velocity
            )
        )

        delta = (
            timesteps[index + 1] - timesteps[index]
        )

        latent = latent + delta * guided_velocity

        report_progress(
            progress,
            index + 1,
            steps
        )

    return latent


def decode_latent(vae, latent):
    """Decode the final latent into an image."""

    scaled_latent = latent / LATENT_SCALE

    image = run_network(
        vae,
        {
            "latent": scaled_latent.astype(np.float32)
        }
    )

    image = np.asarray(
        image,
        dtype=np.float32
    )

    if image.shape != (1, 3, OUTPUT_SIZE, OUTPUT_SIZE):
        raise ChitraAdapterError(
            "Unexpected VAE output shape: "
            + str(image.shape)
        )

    image = image[0]

    image = np.clip(
        image,
        -1.0,
        1.0
    )

    image = (
        (image + 1.0) * 127.5
    ).round().astype(np.uint8)

    image = image.transpose(1, 2, 0)

    return np.ascontiguousarray(image)


def generate(
    components,
    prompt,
    width,
    height,
    steps,
    progress
):
    """
    Main entry point called by imgonnx.py.

    Returns:
        RGB uint8 NumPy array (256, 256, 3).
    """

    if not isinstance(prompt, str) or not prompt.strip():
        raise ChitraAdapterError(
            "Image prompt cannot be empty."
        )

    if width <= 0 or height <= 0:
        raise ChitraAdapterError("Image dimensions must be positive.")

    transformer = get_component(
        components,
        "transformer"
    )

    text_encoder = get_component(
        components,
        "text_encoder",
        "textencoder"
    )

    vae = get_component(
        components,
        "vae",
        "vae_decoder",
        "decoder"
    )

    tokenizer_path = get_component(
        components,
        "tokenizer"
    )

    print("[Chitra] Loading tokenizer...")

    tokenizer = load_tokenizer(tokenizer_path)

    print("[Chitra] Encoding prompts...")

    embeddings, masks = encode_prompts(
        tokenizer,
        text_encoder,
        prompt,
        DEFAULT_NEGATIVE_PROMPT
    )

    print("[Chitra] Starting denoising...")

    latent = denoise(
        transformer,
        embeddings,
        masks,
        steps,
        DEFAULT_GUIDANCE,
        progress
    )

    print("[Chitra] Decoding image...")

    image = decode_latent(
        vae,
        latent
    )

    if (width, height) != (OUTPUT_SIZE, OUTPUT_SIZE):
        import cv2
        image = cv2.resize(
            image,
            (width, height),
            interpolation=cv2.INTER_CUBIC
        )

    print("[Chitra] Generation completed.")
    return np.ascontiguousarray(image, dtype=np.uint8)
