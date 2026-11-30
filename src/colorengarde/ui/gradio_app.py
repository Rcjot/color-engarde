"""Optional Gradio application for the conditional FiveK model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def color_grade_image(image, expert, exposure, contrast, temperature, tint, shadows, vibrance, saturation, predictor=None):
    if predictor is None:
        raise RuntimeError("A checkpoint-backed predictor is required")
    preferences = {
        "pref_exposure": exposure,
        "pref_contrast": contrast,
        "pref_temperature": temperature,
        "pref_tint": tint,
        "pref_shadows": shadows,
        "pref_vibrance": vibrance,
        "pref_saturation": saturation,
    }
    try:
        output = predictor.predict(image, preferences, expert)
        status = "Valid RGB output; preferences and expert resolved."
    except Exception as exc:
        status = f"Validation error: {exc}"
        output = np.asarray(image) if image is not None else None
    metadata = getattr(predictor, "last_metadata", {})
    return output, json.dumps(metadata, indent=2), status


def build_ui(checkpoint_path: str | Path):
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError("Install the 'ui' extra to use Gradio") from exc

    from ..inference.predictor import ColorGrader

    predictor = None
    try:
        predictor = ColorGrader(checkpoint_path)
    except Exception as exc:
        warning = f"Checkpoint unavailable: {exc}"
    else:
        warning = f"Loaded checkpoint: {Path(checkpoint_path)}"

    def callback(image, expert, exposure, contrast, temperature, tint, shadows, vibrance, saturation):
        return color_grade_image(
            image, expert, exposure, contrast, temperature, tint, shadows, vibrance, saturation,
            predictor=predictor,
        )

    with gr.Blocks(title="Color En Garde") as interface:
        gr.Markdown("# FiveK conditional photo enhancement")
        gr.Markdown(warning)
        with gr.Row():
            image = gr.Image(type="pil", label="Input RGB image")
            generated = gr.Image(type="numpy", label="Generated RGB image")
        expert = gr.Dropdown(["A", "B", "C", "D", "E"], value="A", label="Expert profile")
        exposure = gr.Number(value=0.0, label="Exposure")
        contrast = gr.Number(value=0.0, label="Contrast")
        temperature = gr.Number(value=0.0, label="Temperature")
        tint = gr.Number(value=0.0, label="Tint")
        shadows = gr.Number(value=0.0, label="Shadows")
        vibrance = gr.Number(value=0.0, label="Vibrance")
        saturation = gr.Number(value=0.0, label="Saturation")
        run = gr.Button("Generate")
        metadata = gr.JSON(label="Resolved settings")
        status = gr.Textbox(label="Status")
        run.click(
            callback,
            [image, expert, exposure, contrast, temperature, tint, shadows, vibrance, saturation],
            [generated, metadata, status],
        )
    return interface


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build_ui(args.checkpoint).launch(server_name=args.host, server_port=args.port)


if __name__ == "__main__":
    main()
