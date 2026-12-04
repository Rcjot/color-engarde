"""Optional Gradio application for the conditional FiveK model."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

EXPERT_LABELS = ["A", "B", "C", "D", "E"]

# Absolute Lightroom Develop controls in the fixed training order
# (PREFERENCE_COLUMNS). The minimum/maximum/step values cover the ranges
# observed in the full-catalog survey; defaults sit near the training-split
# means recorded in preference_normalization_v1.json.
PREFERENCE_CONTROLS = (
    {
        "key": "pref_exposure",
        "label": "Exposure",
        "minimum": -4.0,
        "maximum": 4.0,
        "step": 0.05,
        "value": 0.5,
    },
    {
        "key": "pref_contrast",
        "label": "Contrast",
        "minimum": -50.0,
        "maximum": 100.0,
        "step": 1.0,
        "value": 10.0,
    },
    {
        "key": "pref_temperature",
        "label": "Temperature",
        "minimum": 2000.0,
        "maximum": 10000.0,
        "step": 10.0,
        "value": 5500.0,
    },
    {
        "key": "pref_tint",
        "label": "Tint",
        "minimum": -150.0,
        "maximum": 150.0,
        "step": 1.0,
        "value": 0.0,
    },
    {
        "key": "pref_shadows",
        "label": "Shadows",
        "minimum": 0.0,
        "maximum": 100.0,
        "step": 1.0,
        "value": 10.0,
    },
    {
        "key": "pref_vibrance",
        "label": "Vibrance",
        "minimum": -65.0,
        "maximum": 100.0,
        "step": 1.0,
        "value": 10.0,
    },
    {
        "key": "pref_saturation",
        "label": "Saturation",
        "minimum": -52.0,
        "maximum": 100.0,
        "step": 1.0,
        "value": 0.0,
    },
)
PREFERENCE_KEYS = tuple(control["key"] for control in PREFERENCE_CONTROLS)

_CSS = """
#app-header { text-align: center; }
#app-header h1 { font-size: 1.6rem; margin-bottom: 0.1rem; }
#app-header p { color: var(--body-text-color-subdued, #6b7280); margin-top: 0; }
.load-warning { color: var(--error-color, #b91c1c); }
.top-bar { max-width: 340px; }
"""

_LOGGER = logging.getLogger(__name__)


def _preferences_from_values(values) -> dict:
    return dict(zip(PREFERENCE_KEYS, values))


def color_grade_image(image, preferences, expert, predictor=None):
    """Grade one image for one expert profile.

    Returns ``(output, metadata_json, status)``.
    """
    if predictor is None:
        raise RuntimeError("A checkpoint-backed predictor is required")
    if image is None:
        return None, "{}", "Upload an image first."
    try:
        output = predictor.predict(image, preferences, expert)
        status = "Valid RGB output; preferences and expert resolved."
    except Exception as exc:  # surface any validation failure to the user
        status = f"Validation error: {exc}"
        output = np.asarray(image)
    metadata = getattr(predictor, "last_metadata", {})
    return output, json.dumps(metadata, indent=2), status


def color_grade_all_experts(image, preferences, predictor=None):
    """Generate one rendition for every supported expert profile."""
    if predictor is None:
        raise RuntimeError("A checkpoint-backed predictor is required")
    if image is None:
        return [], "Upload an image first."
    gallery = []
    for expert in EXPERT_LABELS:
        try:
            output = predictor.predict(image, preferences, expert)
        except Exception as exc:  # surface any validation failure to the user
            return gallery, f"Validation error for Expert {expert}: {exc}"
        gallery.append((output, f"Expert {expert}"))
    return gallery, "Generated all five expert renditions."


def build_ui(checkpoint_path: str | Path, semantic_checkpoint_path: str | Path | None = None):
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError("Install the 'ui' extra to use Gradio") from exc

    from ..inference.predictor import ColorGrader

    model_options = {}
    failures = []

    def add_model(label, path):
        if path is None:
            return
        path = Path(path)
        try:
            model_options[label] = ColorGrader(path)
            _LOGGER.info("Loaded %s model from %s", label, path)
        except Exception as exc:  # a broken checkpoint must not crash the UI
            failures.append(f"**{label} checkpoint unavailable:** {exc}")

    add_model("Standard", checkpoint_path)
    add_model("Semantic", semantic_checkpoint_path)

    if model_options:
        default_model = next(iter(model_options))
    else:
        default_model = None
        failures.append(
            "**No usable checkpoint was loaded.** Generation is disabled until a "
            "valid checkpoint is supplied."
        )
    notice = "\n\n".join(failures)

    def callback(model_name, image, expert, *values):
        predictor = model_options.get(model_name)
        if predictor is None:
            return None, "{}", "No model checkpoint is loaded."
        return color_grade_image(
            image, _preferences_from_values(values), expert, predictor=predictor,
        )

    def all_experts_callback(model_name, image, *values):
        predictor = model_options.get(model_name)
        if predictor is None:
            return [], "No model checkpoint is loaded."
        preferences = _preferences_from_values(values)
        gallery, status = color_grade_all_experts(image, preferences, predictor=predictor)
        if gallery and image is not None:
            gallery.insert(0, (image, "Original"))
        return gallery, status

    with gr.Blocks(title="Color En Garde") as interface:
        gr.Markdown(
            "# FiveK Conditional Photo Enhancement\n\n"
            "Upload a photograph, choose the requested Develop preferences and expert "
            "profile, then generate the edited rendition.",
            elem_id="app-header",
        )
        if notice:
            gr.Markdown(notice, elem_classes=["load-warning"])

        with gr.Row(elem_classes=["top-bar"]):
            model_selector = gr.Dropdown(
                choices=list(model_options),
                value=default_model,
                label="Model",
                interactive=len(model_options) > 1,
            )

        with gr.Row():
            image = gr.Image(type="pil", label="Original", height=420)
            generated = gr.Image(type="numpy", label="Generated rendition", height=420)

        with gr.Row():
            expert = gr.Dropdown(EXPERT_LABELS, value="A", label="Expert profile", scale=2)
            run = gr.Button("Generate", variant="primary", scale=2)
            all_experts = gr.Button("All experts", scale=3)
            status = gr.Textbox(
                value="",
                interactive=False,
                show_label=False,
                scale=7,
                lines=1,
            )

        sliders = {}
        with gr.Accordion("Develop preferences", open=False):
            gr.Markdown(
                "Absolute Lightroom Develop values, in the same order and units as "
                "the training records."
            )
            with gr.Row():
                for control in PREFERENCE_CONTROLS[:4]:
                    sliders[control["key"]] = gr.Slider(
                        minimum=control["minimum"],
                        maximum=control["maximum"],
                        step=control["step"],
                        value=control["value"],
                        label=control["label"],
                        scale=1,
                    )
            with gr.Row():
                for control in PREFERENCE_CONTROLS[4:]:
                    sliders[control["key"]] = gr.Slider(
                        minimum=control["minimum"],
                        maximum=control["maximum"],
                        step=control["step"],
                        value=control["value"],
                        label=control["label"],
                        scale=1,
                    )

        with gr.Accordion("Resolved settings", open=False):
            metadata = gr.JSON(label="Resolved preferences and expert")

        expert_gallery = gr.Gallery(
            label="Expert renditions",
            columns=6,
            object_fit="contain",
            height=380,
        )

        slider_components = [sliders[key] for key in PREFERENCE_KEYS]

        run.click(
            callback,
            [model_selector, image, expert] + slider_components,
            [generated, metadata, status],
        )
        all_experts.click(
            all_experts_callback,
            [model_selector, image] + slider_components,
            [expert_gallery, status],
        )
    return interface


def main():
    import argparse

    import gradio as gr

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--semantic-checkpoint")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    # Gradio 6 applies presentation (theme/css) at launch time, not on Blocks.
    build_ui(args.checkpoint, args.semantic_checkpoint).launch(
        server_name=args.host,
        server_port=args.port,
        theme=gr.themes.Soft(primary_hue="indigo"),
        css=_CSS,
    )


if __name__ == "__main__":
    main()