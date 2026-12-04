"""Optional Gradio application for the conditional FiveK model."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


EXPERT_LABELS = ["A", "B", "C", "D", "E"]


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


def color_grade_all_experts(image, exposure, contrast, temperature, tint, shadows, vibrance, saturation, predictor=None):
    """Generate one result for every supported expert profile."""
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
    gallery = []
    for expert in EXPERT_LABELS:
        try:
            output = predictor.predict(image, preferences, expert)
            gallery.append((output, f"Expert {expert}"))
        except Exception as exc:
            return gallery, f"Validation error for Expert {expert}: {exc}"
    return gallery, "Generated all five expert renditions."


def build_ui(checkpoint_path: str | Path, semantic_checkpoint_path: str | Path | None = None):
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError("Install the 'ui' extra to use Gradio") from exc

    from ..inference.predictor import ColorGrader

    model_options = {}
    warnings = []

    def add_model(label, path):
        if path is None:
            return
        path = Path(path)
        try:
            model_options[label] = ColorGrader(path)
            warnings.append(f"Loaded {label}: {path}")
        except Exception as exc:
            warnings.append(f"{label} unavailable: {exc}")

    add_model("Standard", checkpoint_path)
    add_model("Semantic", semantic_checkpoint_path)

    if not model_options:
        active_predictor = None
        default_model = None
        warning = "; ".join(warnings) if warnings else "No checkpoint could be loaded"
    else:
        default_model = next(iter(model_options))
        active_predictor = model_options[default_model]
        warning = "\n".join(warnings)

    def callback(model_name, image, expert, exposure, contrast, temperature, tint, shadows, vibrance, saturation):
        predictor = model_options.get(model_name)
        return color_grade_image(
            image, expert, exposure, contrast, temperature, tint, shadows, vibrance, saturation,
            predictor=predictor,
        )

    def all_experts_callback(model_name, image, exposure, contrast, temperature, tint, shadows, vibrance, saturation):
        predictor = model_options.get(model_name)
        return color_grade_all_experts(
            image, exposure, contrast, temperature, tint, shadows, vibrance, saturation,
            predictor=predictor,
        )

    with gr.Blocks(title="Color En Garde") as interface:
        gr.Markdown("# FiveK conditional photo enhancement")
        gr.Markdown(warning)
        model_selector = gr.Dropdown(
            list(model_options),
            value=default_model,
            label="Model",
            interactive=len(model_options) > 1,
        )
        with gr.Row():
            image = gr.Image(type="pil", label="Input RGB image")
            generated = gr.Image(type="numpy", label="Generated RGB image")
        expert = gr.Dropdown(EXPERT_LABELS, value="A", label="Expert profile")
        exposure = gr.Number(value=0.0, label="Exposure")
        contrast = gr.Number(value=0.0, label="Contrast")
        temperature = gr.Number(value=0.0, label="Temperature")
        tint = gr.Number(value=0.0, label="Tint")
        shadows = gr.Number(value=0.0, label="Shadows")
        vibrance = gr.Number(value=0.0, label="Vibrance")
        saturation = gr.Number(value=0.0, label="Saturation")
        run = gr.Button("Generate selected expert")
        all_experts = gr.Button("Generate all expert renditions")
        metadata = gr.JSON(label="Resolved settings")
        status = gr.Textbox(label="Status")
        expert_gallery = gr.Gallery(
            label="A–E expert renditions",
            columns=5,
            object_fit="contain",
            height="auto",
        )

        run.click(
            callback,
            [model_selector, image, expert, exposure, contrast, temperature, tint, shadows, vibrance, saturation],
            [generated, metadata, status],
        )
        all_experts.click(
            all_experts_callback,
            [model_selector, image, exposure, contrast, temperature, tint, shadows, vibrance, saturation],
            [expert_gallery, status],
        )
    return interface


def main():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--semantic-checkpoint")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build_ui(args.checkpoint, args.semantic_checkpoint).launch(server_name=args.host, server_port=args.port)


if __name__ == "__main__":
    main()
