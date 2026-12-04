"""Optional Gradio application for the conditional FiveK model.

Layout: a compact row of the five expert renditions. Clicking a rendition opens a
full-screen before/after viewer (drag divider, zoom/pan, switch experts with the
chips or the arrow keys).
"""

from __future__ import annotations

import base64
import html
import io
import logging
from pathlib import Path

import numpy as np
from PIL import Image as PILImage

EXPERT_LABELS = ["A", "B", "C", "D", "E"]

# Packages whose model never receives preferences or an expert ID (the image-only
# baseline from Notebook 07.5). Such a model produces one rendition, not five, and
# the sliders/expert selector are meaningless for it.
IMAGE_ONLY_LABEL = "Image-only baseline"
IMAGE_ONLY_SLIDER_NOTE = (
    "**Disabled for the image-only baseline.** This model receives only the photograph: "
    "preferences and expert identity are not inputs, so changing them cannot change the "
    "output."
)
IMAGE_ONLY_RESULT_NOTE = (
    "Generated one rendition with the image-only baseline. It ignores the Develop "
    "preferences and the expert profile, so those controls had no effect."
)

EXPERT_ONLY_LABEL = "Expert-only baseline"
EXPERT_ONLY_SLIDER_NOTE = (
    "**Develop preferences are disabled for the expert-only baseline.** This model "
    "receives the photograph and the expert profile only: the sliders cannot change the "
    "output, but switching expert does."
)
EXPERT_ONLY_RESULT_NOTE = (
    "Generated one rendition per expert with the expert-only baseline. The Develop "
    "preferences are not model inputs, so they had no effect."
)

# Same (X, E) contract as the expert-only baseline, plus the frozen SegFormer prior
# fused into encoder stage 1 (M6). The sliders stay disabled, the five expert
# renditions stay available.
EXPERT_SEMANTIC_LABEL = "Expert-only semantic"
EXPERT_SEMANTIC_SLIDER_NOTE = (
    "**Develop preferences are disabled for the expert-only semantic model.** It "
    "combines the photograph, the expert profile and a frozen ADE20K segmentation "
    "prior; the sliders cannot change the output, but switching expert does."
)
EXPERT_SEMANTIC_RESULT_NOTE = (
    "Generated one rendition per expert with the expert-only semantic model. The "
    "Develop preferences are not model inputs, so they had no effect."
)

# Longest side of the images embedded for the comparison viewer. Keeps the page
# payload reasonable for very large photographs while still allowing deep zoom.
_LIGHTBOX_MAX_SIDE = 2048
_LIGHTBOX_JPEG_QUALITY = 92

# Absolute Lightroom Develop controls in the fixed training order
# (PREFERENCE_COLUMNS). The minimum/maximum/step values cover the ranges
# observed in the full-catalog survey; defaults sit near the training-split
# means recorded in preference_normalization_v1.json.
PREFERENCE_CONTROLS = (
    {"key": "pref_exposure", "label": "Exposure", "minimum": -4.0, "maximum": 4.0, "step": 0.05, "value": 0.5},
    {"key": "pref_contrast", "label": "Contrast", "minimum": -50.0, "maximum": 100.0, "step": 1.0, "value": 10.0},
    {"key": "pref_temperature", "label": "Temperature", "minimum": 2000.0, "maximum": 10000.0, "step": 10.0, "value": 5500.0},
    {"key": "pref_tint", "label": "Tint", "minimum": -150.0, "maximum": 150.0, "step": 1.0, "value": 0.0},
    {"key": "pref_shadows", "label": "Shadows", "minimum": 0.0, "maximum": 100.0, "step": 1.0, "value": 10.0},
    {"key": "pref_vibrance", "label": "Vibrance", "minimum": -65.0, "maximum": 100.0, "step": 1.0, "value": 10.0},
    {"key": "pref_saturation", "label": "Saturation", "minimum": -52.0, "maximum": 100.0, "step": 1.0, "value": 0.0},
)
PREFERENCE_KEYS = tuple(control["key"] for control in PREFERENCE_CONTROLS)

_CSS = """
#app-header { text-align: center; }
#app-header h1 { font-size: 1.6rem; margin-bottom: 0.1rem; }
#app-header p { color: var(--body-text-color-subdued, #6b7280); margin-top: 0; }
.load-warning { color: var(--error-color, #b91c1c); }
.semantic-note { color: var(--body-text-color-subdued, #6b7280); font-size: 0.9rem; margin-top: -0.4rem; }
.top-bar { max-width: 340px; }
.gallery-hint { color: var(--body-text-color-subdued, #6b7280); font-size: 0.85rem; margin: -0.3rem 0 0 0; }
#expert-gallery .thumbnail-item, #expert-gallery button { cursor: zoom-in; }

/* Hidden carrier for the comparison images (read by the lightbox script). */
.ceg-payload-mount { display: none !important; }

/* ---- Full-screen comparison viewer (appended to <body> by the head script) ---- */
.ceg-lb { position: fixed; inset: 0; z-index: 10000; display: none; flex-direction: column; gap: 0.5rem;
  padding: 0.6rem; background: rgba(8, 10, 18, 0.96); color: #f1f5f9;
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif; }
.ceg-lb.open { display: flex; }
.ceg-bar { display: flex; align-items: center; gap: 0.35rem; flex-wrap: wrap; }
.ceg-bar .ceg-sep { width: 1px; align-self: stretch; background: #334155; margin: 0 0.25rem; }
.ceg-bar button { border: 1px solid #475569; background: #1e293b; color: #f1f5f9; border-radius: 0.4rem;
  padding: 0.3rem 0.6rem; font-size: 0.85rem; line-height: 1.2; cursor: pointer; }
.ceg-bar button:hover { background: #334155; }
.ceg-bar button.active { background: #4f46e5; border-color: #818cf8; }
.ceg-bar button:disabled { opacity: 0.35; cursor: default; }
.ceg-bar .ceg-zoom-label { min-width: 3.2rem; text-align: center; font-size: 0.8rem; color: #94a3b8; }
.ceg-bar .ceg-close { margin-left: auto; background: #7f1d1d; border-color: #ef4444; }
.ceg-vp { position: relative; flex: 1; min-height: 0; overflow: hidden; border-radius: 0.5rem; background: #0b1020;
  touch-action: none; user-select: none; cursor: ew-resize; }
.ceg-vp.zoomed { cursor: grab; }
.ceg-vp.panning { cursor: grabbing; }
.ceg-layer { position: absolute; inset: 0; transform-origin: 0 0; --pos: 50%; --inv: 1; }
.ceg-img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; pointer-events: none; }
.ceg-orig { clip-path: inset(0 calc(100% - var(--pos)) 0 0); }
.ceg-divider { position: absolute; top: 0; bottom: 0; left: var(--pos); width: calc(2px * var(--inv));
  transform: translateX(-50%); background: #fff; box-shadow: 0 0 6px rgba(0, 0, 0, 0.7); pointer-events: none; }
.ceg-handle { position: absolute; top: 50%; left: 50%; width: calc(30px * var(--inv)); height: calc(30px * var(--inv));
  transform: translate(-50%, -50%); border-radius: 50%; background: #fff; color: #111827;
  display: flex; align-items: center; justify-content: center; font-size: calc(14px * var(--inv));
  box-shadow: 0 1px 6px rgba(0, 0, 0, 0.6); pointer-events: auto; cursor: ew-resize; }
.ceg-tag { position: absolute; top: 0.5rem; z-index: 3; padding: 0.15rem 0.55rem; border-radius: 999px;
  background: rgba(15, 23, 42, 0.78); font-size: 0.8rem; pointer-events: none; }
.ceg-tag-l { left: 0.5rem; }
.ceg-tag-r { right: 0.5rem; }
.ceg-hint { font-size: 0.75rem; color: #94a3b8; text-align: center; }
@media (max-width: 700px) {
  .ceg-lb { padding: 0.3rem; }
  .ceg-bar button { padding: 0.28rem 0.45rem; }
  .ceg-hint { display: none; }
}
"""

_SEMANTIC_NOTE = (
    "The ADE20k panel is illustrative: it shows the frozen, pretrained SegFormer "
    "branch's view of the photograph. It is not FiveK ground truth, and it does not "
    "show which regions the enhancement model edits."
)
_SEMANTIC_MISSING_NOTE = (
    "The ADE20k panel is unavailable because no semantic checkpoint was loaded. "
    "Start the app with `--semantic-checkpoint` to show it."
)

_LOGGER = logging.getLogger(__name__)


# --------------------------------------------------------------------------- #
# Image helpers
# --------------------------------------------------------------------------- #
def _to_rgb_pil(image) -> PILImage.Image:
    if isinstance(image, PILImage.Image):
        return image.convert("RGB")
    if isinstance(image, np.ndarray):
        array = np.asarray(image)
        if array.dtype != np.uint8:
            if np.issubdtype(array.dtype, np.floating) and array.size and array.max() <= 1.0:
                array = array * 255.0
            array = np.clip(array, 0, 255).astype(np.uint8)
        if array.ndim == 2:
            return PILImage.fromarray(array).convert("RGB")
        if array.ndim == 3 and array.shape[2] >= 3:
            return PILImage.fromarray(array[..., :3])
    raise ValueError("The image must be a PIL image or an RGB/RGBA NumPy array")


def _jpeg_data_url(pil: PILImage.Image) -> str:
    buffer = io.BytesIO()
    pil.save(buffer, format="JPEG", quality=_LIGHTBOX_JPEG_QUALITY, subsampling=0)
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{encoded}"


_EMPTY_PAYLOAD = '<div class="ceg-payload" data-ceg-payload hidden></div>'


def _lightbox_payload_html(original, expert_outputs, single: bool = False, label: str | None = None) -> str:
    """Hidden element carrying size-matched original/expert images for the viewer.

    ``single`` marks a model that produces one rendition (image-only baseline): the
    payload then exposes only ``data-src-a`` plus ``data-ceg-single="1"`` so the
    viewer hides the A–E chips and shows the correct tag.
    """
    if original is None:
        return _EMPTY_PAYLOAD
    original_pil = _to_rgb_pil(original)
    shrink = min(1.0, _LIGHTBOX_MAX_SIDE / max(original_pil.size))
    target = (max(1, round(original_pil.width * shrink)), max(1, round(original_pil.height * shrink)))

    def prepare(img) -> PILImage.Image:
        pil = _to_rgb_pil(img)
        if pil.size != target:
            pil = pil.resize(target, PILImage.Resampling.LANCZOS)
        return pil

    attrs = [f' data-original="{_jpeg_data_url(prepare(original_pil))}"']
    if single:
        output = next((item for item in expert_outputs if item is not None), None)
        if output is not None:
            attrs.append(f' data-src-a="{_jpeg_data_url(prepare(output))}"')
            attrs.append(' data-ceg-single="1"')
            attrs.append(f' data-ceg-label="{html.escape(label or IMAGE_ONLY_LABEL)}"')
        return f'<div class="ceg-payload" data-ceg-payload{"".join(attrs)} hidden></div>'

    for expert, output in zip(EXPERT_LABELS, expert_outputs):
        if output is not None:
            attrs.append(f' data-src-{expert.lower()}="{_jpeg_data_url(prepare(output))}"')
    return f'<div class="ceg-payload" data-ceg-payload{"".join(attrs)} hidden></div>'


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
def _preferences_from_values(values) -> dict:
    return dict(zip(PREFERENCE_KEYS, values))


def _conditioning_inputs(predictor) -> tuple[str, ...]:
    """Which tensors the predictor's model consumes (mirrors the registry helper)."""
    model = getattr(predictor, "model", None)
    declared = getattr(model, "conditioning_inputs", None)
    if declared is not None:
        return tuple(declared)
    if getattr(model, "accepts_conditions", True) is False:
        return ("image",)
    return ("image", "preferences", "expert_ids")


def _uses_preferences(predictor) -> bool:
    return "preferences" in _conditioning_inputs(predictor)


def _uses_expert(predictor) -> bool:
    return "expert_ids" in _conditioning_inputs(predictor)


def _is_conditional(predictor) -> bool:
    """True when the model consumes the Develop preferences."""
    return _uses_preferences(predictor)


def _is_semantic(predictor) -> bool:
    """True when the package fuses a SegFormer prior (M4, M6)."""
    package = getattr(predictor, "package", {}) or {}
    return "semantic" in str(package.get("architecture_name", ""))


def color_grade_all_experts(image, preferences, predictor=None):
    """Generate one rendition for every supported expert profile.

    Rendition count follows what the model actually consumes:

    - ``(X, P, E)`` / ``(X, E)``: five renditions, one per expert.
    - ``(X)``: one rendition, because the expert id is not an input.

    ``preferences`` is passed only when the model uses it, so a slider move cannot
    silently reach a model that would ignore it.

    Returns ``(gallery, status)`` where ``gallery`` holds ``(rgb, caption)`` pairs.
    """
    if predictor is None:
        raise RuntimeError("A checkpoint-backed predictor is required")
    if image is None:
        return [], "Upload an image first."

    if not _uses_expert(predictor):
        try:
            output = predictor.predict(image, preferences, EXPERT_LABELS[0])
        except Exception as exc:  # noqa: BLE001 - surface failures in the UI
            return [], f"Validation error for the image-only baseline: {exc}"
        return [(output, IMAGE_ONLY_LABEL)], IMAGE_ONLY_RESULT_NOTE

    model_preferences = preferences if _uses_preferences(predictor) else None
    gallery = []
    for expert in EXPERT_LABELS:
        try:
            output = predictor.predict(image, model_preferences, expert)
        except Exception as exc:  # noqa: BLE001 - surface failures in the UI
            return gallery, f"Validation error for Expert {expert}: {exc}"
        gallery.append((output, f"Expert {expert}"))

    if not _uses_preferences(predictor):
        return gallery, (
            EXPERT_SEMANTIC_RESULT_NOTE if _is_semantic(predictor) else EXPERT_ONLY_RESULT_NOTE
        )
    return gallery, "Generated all five expert renditions. Click one to compare with the original."


# --------------------------------------------------------------------------- #
# UI
# --------------------------------------------------------------------------- #
def build_ui(
    checkpoint_path: str | Path | None,
    semantic_checkpoint_path: str | Path | None = None,
    image_only_checkpoint_path: str | Path | None = None,
    expert_only_checkpoint_path: str | Path | None = None,
    expert_semantic_checkpoint_path: str | Path | None = None,
):
    """Build the Gradio interface.

    Any of the five checkpoints may be omitted. The variants are labelled and
    driven by what their model consumes:

    - ``image_only_checkpoint_path`` — (X): sliders disabled, one rendition.
    - ``expert_only_checkpoint_path`` — (X, E): sliders disabled, five renditions
      (switching expert changes the output).
    - ``expert_semantic_checkpoint_path`` — (X, E) + SegFormer prior: same as above,
      labelled "Expert-only semantic".
    - ``checkpoint_path`` / ``semantic_checkpoint_path`` — (X, P, E): everything live.
    """
    try:
        import gradio as gr
    except ImportError as exc:
        raise RuntimeError("Install the 'ui' extra to use Gradio") from exc

    from ..inference.predictor import ColorGrader
    from ..inference.semantic_preview import (
        render_semantic_preview,
        supports_semantic_preview,
    )

    model_options = {}
    failures = []

    def add_model(label, path):
        if path is None:
            return
        path = Path(path)
        try:
            predictor = ColorGrader(path)
        except Exception as exc:  # noqa: BLE001 - a broken checkpoint must not crash the UI
            failures.append(f"**{label} checkpoint unavailable:** {exc}")
            # Also say it on stderr: a single notice in the page is easy to miss when
            # the reason is a typo'd path, and the dropdown then looks like a bug.
            _LOGGER.error("%s checkpoint unavailable (%s): %s", label, path, exc)
            return
        # Never advertise a package under a label its model does not honour.
        inputs = _conditioning_inputs(predictor)
        architecture = str(predictor.package.get("architecture_name", ""))
        if "expert_ids" in inputs and "preferences" not in inputs:
            resolved = EXPERT_SEMANTIC_LABEL if "semantic" in architecture else EXPERT_ONLY_LABEL
        elif "preferences" not in inputs:
            resolved = IMAGE_ONLY_LABEL
        else:
            resolved = label
        model_options[resolved] = predictor
        _LOGGER.info("Loaded %s model from %s", resolved, path)

    add_model("Standard", checkpoint_path)
    add_model("Semantic", semantic_checkpoint_path)
    add_model(IMAGE_ONLY_LABEL, image_only_checkpoint_path)
    add_model(EXPERT_ONLY_LABEL, expert_only_checkpoint_path)
    add_model(EXPERT_SEMANTIC_LABEL, expert_semantic_checkpoint_path)

    if model_options:
        default_model = "Standard" if "Standard" in model_options else next(iter(model_options))
    else:
        default_model = None
        failures.append(
            "**No usable checkpoint was loaded.** Generation is disabled until a "
            "valid checkpoint is supplied."
        )

    # The illustration only needs the frozen SegFormer branch, so it works with any
    # generator selection once a semantic checkpoint has been loaded.
    semantic_predictor = next(
        (predictor for predictor in model_options.values()
         if supports_semantic_preview(predictor.model)),
        None,
    )
    if semantic_predictor is None:
        failures.append(_SEMANTIC_MISSING_NOTE)
    notice = "\n\n".join(failures)
    initial_preferences = (
        True if default_model is None else _uses_preferences(model_options[default_model])
    )
    initial_expert = (
        True if default_model is None else _uses_expert(model_options[default_model])
    )

    def update_conditioning_controls(model_name):
        """Enable/disable the conditioning controls for the selected model."""
        predictor = model_options.get(model_name)
        uses_preferences = True if predictor is None else _uses_preferences(predictor)
        uses_expert = True if predictor is None else _uses_expert(predictor)

        if uses_preferences:
            note = ""
        elif uses_expert:
            note = EXPERT_SEMANTIC_SLIDER_NOTE if _is_semantic(predictor) else EXPERT_ONLY_SLIDER_NOTE
        else:
            note = IMAGE_ONLY_SLIDER_NOTE

        return (
            *[gr.update(interactive=uses_preferences) for _ in PREFERENCE_KEYS],
            note,
            gr.update(label=(
                "Expert renditions (A–E)" if uses_expert else "Image-only baseline rendition"
            )),
            gr.update(value=(
                "Generate all expert renditions" if uses_expert else "Generate rendition"
            )),
        )

    def generate_callback(model_name, image, *values):
        predictor = model_options.get(model_name)
        if predictor is None:
            return [], _EMPTY_PAYLOAD, "No model checkpoint is loaded."
        uses_expert = _uses_expert(predictor)
        gallery, status = color_grade_all_experts(
            image, _preferences_from_values(values), predictor=predictor,
        )
        expected = len(EXPERT_LABELS) if uses_expert else 1
        if len(gallery) != expected:
            return gallery, _EMPTY_PAYLOAD, status
        try:
            payload = _lightbox_payload_html(
                image,
                [output for output, _ in gallery],
                single=not uses_expert,
                label=gallery[0][1] if gallery else None,
            )
        except Exception as exc:  # noqa: BLE001 - the gallery is still useful without the viewer
            _LOGGER.exception("Could not prepare comparison viewer")
            return gallery, _EMPTY_PAYLOAD, f"{status} (Comparison viewer unavailable: {exc})"
        return gallery, payload, status

    def clear_callback(image):
        # A new/removed photo makes the previous renditions stale.
        return [], _EMPTY_PAYLOAD, ""

    def select_callback(evt):
        index = evt.index
        if isinstance(index, (list, tuple)):
            index = index[0]
        return index

    # Gradio detects SelectData through the parameter annotation. The module uses
    # postponed annotations and `gr` is imported lazily here, so set it explicitly.
    select_callback.__annotations__ = {"evt": gr.SelectData}

    def semantic_callback(image):
        if image is None or semantic_predictor is None:
            return None, ""
        try:
            preview = render_semantic_preview(semantic_predictor.model, image)
        except Exception as exc:  # never let the illustration break generation
            _LOGGER.exception("Semantic preview failed")
            return None, f"**Semantic preview failed:** {exc}"
        return preview.rgb, f"**Largest ADE20k segments:** {preview.summary}"

    with gr.Blocks(title="Color En Garde") as interface:
        gr.Markdown(
            "# FiveK Conditional Photo Enhancement\n\n"
            "Upload a photograph and set the requested Develop preferences. Generation "
            "produces all five expert renditions (A–E) side by side. Selecting the "
            "image-only baseline produces a single rendition instead, because that model "
            "receives neither preferences nor an expert profile; the expert-only baseline "
            "keeps the five renditions but ignores the Develop sliders.",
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
            image = gr.Image(
                type="pil",
                label="Original photograph",
                height=420,
                sources=["upload", "clipboard"],
            )
            semantic_image = gr.Image(
                type="numpy",
                label="ADE20k segments (illustrative)",
                height=420,
                interactive=False,
                buttons=["download", "fullscreen"],
            )

        gr.Markdown(_SEMANTIC_NOTE, elem_classes=["semantic-note"])
        semantic_summary = gr.Markdown("", elem_classes=["semantic-note"])

        sliders = {}
        with gr.Accordion("Develop preferences", open=False):
            gr.Markdown(
                "Absolute Lightroom Develop values, in the same order and units as "
                "the training records."
            )
            preferences_note = gr.Markdown(
                "" if initial_preferences
                else (EXPERT_ONLY_SLIDER_NOTE if initial_expert else IMAGE_ONLY_SLIDER_NOTE),
                elem_classes=["semantic-note"],
            )
            for row_controls in (PREFERENCE_CONTROLS[:4], PREFERENCE_CONTROLS[4:]):
                with gr.Row():
                    for control in row_controls:
                        sliders[control["key"]] = gr.Slider(
                            minimum=control["minimum"],
                            maximum=control["maximum"],
                            step=control["step"],
                            value=control["value"],
                            label=control["label"],
                            scale=1,
                            interactive=initial_preferences,
                        )

        with gr.Row():
            run = gr.Button(
                "Generate all expert renditions" if initial_expert else "Generate rendition",
                variant="primary",
                scale=2,
            )
            status = gr.Textbox(
                value="",
                interactive=False,
                show_label=False,
                scale=6,
                lines=1,
            )

        # Compact 5-up strip. Built-in preview is off so a click opens our
        # before/after viewer instead.
        expert_gallery = gr.Gallery(
            label=(
                "Expert renditions (A–E)" if initial_expert
                else "Image-only baseline rendition"
            ),
            elem_id="expert-gallery",
            columns=5,
            rows=1,
            object_fit="contain",
            height=300,
            allow_preview=False,
        )
        gr.Markdown(
            "Click a rendition to compare it with the original (drag the divider, scroll to zoom).",
            elem_classes=["gallery-hint"],
        )

        # Hidden plumbing: image payload for the viewer + the clicked index.
        payload_mount = gr.HTML(value=_EMPTY_PAYLOAD, elem_classes=["ceg-payload-mount"])
        selected_index = gr.Number(value=0, visible=False)

        slider_components = [sliders[key] for key in PREFERENCE_KEYS]

        image.change(
            semantic_callback,
            [image],
            [semantic_image, semantic_summary],
        )
        image.change(
            clear_callback,
            [image],
            [expert_gallery, payload_mount, status],
        )
        run.click(
            generate_callback,
            [model_selector, image] + slider_components,
            [expert_gallery, payload_mount, status],
        )
        model_selector.change(
            update_conditioning_controls,
            [model_selector],
            slider_components + [preferences_note, expert_gallery, run],
        )
        expert_gallery.select(
            select_callback,
            None,
            selected_index,
            show_progress="hidden",
        ).then(
            None,
            selected_index,
            None,
            js="(i) => window.openCegLightbox(i)",
        )
    return interface


_LIGHTBOX_HEAD = r"""
<script>
(function () {
  var EXPERTS = ['A', 'B', 'C', 'D', 'E'];
  var MAX_SCALE = 10;
  var root = null, vp, layer, expertImg, origImg, tag, zoomLabel, chips = {};
  var scale = 1, panX = 0, panY = 0, expert = 'A';
  var mode = null, startX = 0, startY = 0, startPanX = 0, startPanY = 0;

  function payload() { return document.querySelector('[data-ceg-payload]'); }
  function isOpen() { return root && root.classList.contains('open'); }

  function clampPan() {
    if (scale <= 1.0001) { scale = 1; panX = 0; panY = 0; return; }
    var w = vp.clientWidth, h = vp.clientHeight;
    panX = Math.min(0, Math.max(panX, w - w * scale));
    panY = Math.min(0, Math.max(panY, h - h * scale));
  }
  function apply() {
    clampPan();
    layer.style.transform = 'translate(' + panX + 'px,' + panY + 'px) scale(' + scale + ')';
    layer.style.setProperty('--inv', String(1 / scale));
    zoomLabel.textContent = Math.round(scale * 100) + '%';
    vp.classList.toggle('zoomed', scale > 1.0001);
  }
  function setPos(pct) {
    pct = Math.max(0, Math.min(100, pct));
    layer.style.setProperty('--pos', pct + '%');
  }
  function posFromEvent(e) {
    var r = layer.getBoundingClientRect();
    return ((e.clientX - r.left) / r.width) * 100;
  }
  function zoomAt(factor, cx, cy) {
    var ns = Math.max(1, Math.min(MAX_SCALE, scale * factor));
    if (ns === scale) return;
    panX = cx - (cx - panX) * (ns / scale);
    panY = cy - (cy - panY) * (ns / scale);
    scale = ns;
    apply();
  }
  function zoomCenter(factor) { zoomAt(factor, vp.clientWidth / 2, vp.clientHeight / 2); }
  function resetZoom() { scale = 1; panX = 0; panY = 0; apply(); }

  function selectExpert(letter) {
    var p = payload();
    if (!p) return;
    var src = p.dataset['src' + letter];
    if (!src) return;
    expert = letter;
    expertImg.src = src;
    tag.textContent = p.dataset.cegSingle === '1'
      ? (p.dataset.cegLabel || 'Baseline')
      : 'Expert ' + letter;
    EXPERTS.forEach(function (l) { chips[l].classList.toggle('active', l === letter); });
  }
  function step(delta) {
    var p = payload();
    if (!p) return;
    var i = EXPERTS.indexOf(expert);
    for (var n = 0; n < EXPERTS.length; n++) {
      i = (i + delta + EXPERTS.length) % EXPERTS.length;
      if (p.dataset['src' + EXPERTS[i]]) { selectExpert(EXPERTS[i]); return; }
    }
  }

  function build() {
    if (root) return;
    root = document.createElement('div');
    root.className = 'ceg-lb';
    root.setAttribute('aria-hidden', 'true');
    root.setAttribute('role', 'dialog');
    root.innerHTML =
      '<div class="ceg-bar">' +
        EXPERTS.map(function (l) { return '<button type="button" data-e="' + l + '">' + l + '</button>'; }).join('') +
        '<span class="ceg-sep"></span>' +
        '<button type="button" data-act="out" title="Zoom out (-)">−</button>' +
        '<span class="ceg-zoom-label" data-zoom>100%</span>' +
        '<button type="button" data-act="in" title="Zoom in (+)">+</button>' +
        '<button type="button" data-act="fit" title="Fit to screen (0)">Fit</button>' +
        '<button type="button" data-act="close" class="ceg-close" title="Close (Esc)">✕ Close</button>' +
      '</div>' +
      '<div class="ceg-vp" data-vp>' +
        '<div class="ceg-layer" data-layer>' +
          '<img class="ceg-img" data-expert-img draggable="false" alt="Expert rendition">' +
          '<img class="ceg-img ceg-orig" data-orig-img draggable="false" alt="Original photograph">' +
          '<div class="ceg-divider"><div class="ceg-handle" data-handle>⇆</div></div>' +
        '</div>' +
        '<span class="ceg-tag ceg-tag-l">Original</span>' +
        '<span class="ceg-tag ceg-tag-r" data-tag>Expert A</span>' +
      '</div>' +
      '<div class="ceg-hint">Drag to compare · scroll or double-click to zoom · drag to pan when zoomed · ←/→ switch expert · Esc to close</div>';
    document.body.appendChild(root);

    vp = root.querySelector('[data-vp]');
    layer = root.querySelector('[data-layer]');
    expertImg = root.querySelector('[data-expert-img]');
    origImg = root.querySelector('[data-orig-img]');
    tag = root.querySelector('[data-tag]');
    zoomLabel = root.querySelector('[data-zoom]');
    EXPERTS.forEach(function (l) { chips[l] = root.querySelector('[data-e="' + l + '"]'); });

    root.querySelector('.ceg-bar').addEventListener('click', function (e) {
      var btn = e.target.closest('button');
      if (!btn) return;
      if (btn.dataset.e) { selectExpert(btn.dataset.e); return; }
      var act = btn.dataset.act;
      if (act === 'in') zoomCenter(1.5);
      else if (act === 'out') zoomCenter(1 / 1.5);
      else if (act === 'fit') resetZoom();
      else if (act === 'close') window.closeCegLightbox();
    });

    vp.addEventListener('wheel', function (e) {
      e.preventDefault();
      var r = vp.getBoundingClientRect();
      zoomAt(e.deltaY < 0 ? 1.15 : 1 / 1.15, e.clientX - r.left, e.clientY - r.top);
    }, { passive: false });

    vp.addEventListener('dblclick', function (e) {
      var r = vp.getBoundingClientRect();
      if (scale > 1.0001) resetZoom();
      else zoomAt(3, e.clientX - r.left, e.clientY - r.top);
    });

    vp.addEventListener('pointerdown', function (e) {
      var onHandle = !!e.target.closest('[data-handle]');
      mode = (onHandle || scale <= 1.0001) ? 'divider' : 'pan';
      startX = e.clientX; startY = e.clientY; startPanX = panX; startPanY = panY;
      if (mode === 'divider') setPos(posFromEvent(e));
      else vp.classList.add('panning');
      vp.setPointerCapture(e.pointerId);
    });
    vp.addEventListener('pointermove', function (e) {
      if (!mode) return;
      if (mode === 'divider') setPos(posFromEvent(e));
      else { panX = startPanX + e.clientX - startX; panY = startPanY + e.clientY - startY; apply(); }
    });
    function endPointer() { mode = null; vp.classList.remove('panning'); }
    vp.addEventListener('pointerup', endPointer);
    vp.addEventListener('pointercancel', endPointer);

    document.addEventListener('keydown', function (e) {
      if (!isOpen()) return;
      if (e.key === 'Escape') window.closeCegLightbox();
      else if (e.key === 'ArrowLeft') { e.preventDefault(); step(-1); }
      else if (e.key === 'ArrowRight') { e.preventDefault(); step(1); }
      else if (e.key === '+' || e.key === '=') zoomCenter(1.5);
      else if (e.key === '-') zoomCenter(1 / 1.5);
      else if (e.key === '0') resetZoom();
    });
    window.addEventListener('resize', function () { if (isOpen()) apply(); });
  }

  window.openCegLightbox = function (index) {
    var p = payload();
    if (!p || !p.dataset.original) return;
    build();
    var i = Number(index);
    var letter = EXPERTS[Number.isFinite(i) && i >= 0 && i < EXPERTS.length ? i : 0];
    if (origImg.getAttribute('src') !== p.dataset.original) origImg.src = p.dataset.original;
    var single = p.dataset.cegSingle === '1';
    EXPERTS.forEach(function (l) {
      chips[l].style.display = single ? 'none' : '';
      chips[l].disabled = !p.dataset['src' + l];
    });
    root.classList.add('open');
    root.setAttribute('aria-hidden', 'false');
    document.body.style.overflow = 'hidden';
    scale = 1; panX = 0; panY = 0;
    setPos(50);
    apply();
    selectExpert(letter);
  };

  window.closeCegLightbox = function () {
    if (!root) return;
    root.classList.remove('open');
    root.setAttribute('aria-hidden', 'true');
    document.body.style.overflow = '';
  };
})();
</script>
"""


def main():
    import argparse

    import gradio as gr

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", help="Conditioned model package")
    parser.add_argument("--semantic-checkpoint", help="Semantic-conditioned model package")
    parser.add_argument(
        "--image-only-checkpoint",
        help=(
            "Image-only baseline package (Notebook 07.5). It has no preference or expert "
            "inputs: selecting it disables the sliders and produces one rendition."
        ),
    )
    parser.add_argument(
        "--expert-only-checkpoint",
        help=(
            "Expert-only baseline package (Notebook 07.6, X + E). It has no preference "
            "input: selecting it disables the sliders but keeps the five expert renditions."
        ),
    )
    parser.add_argument(
        "--expert-semantic-checkpoint",
        help=(
            "Expert-only semantic package (Notebook 08.1, M6: X + E + frozen SegFormer "
            "prior). Same controls as --expert-only-checkpoint, labelled 'Expert-only semantic'."
        ),
    )
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    if not (
        args.checkpoint
        or args.semantic_checkpoint
        or args.image_only_checkpoint
        or args.expert_only_checkpoint
        or args.expert_semantic_checkpoint
    ):
        parser.error(
            "provide at least one of --checkpoint, --semantic-checkpoint, "
            "--image-only-checkpoint, --expert-only-checkpoint, --expert-semantic-checkpoint"
        )
    # Gradio 6 applies presentation (theme/css/head) at launch time, not on Blocks.
    build_ui(
        args.checkpoint,
        args.semantic_checkpoint,
        args.image_only_checkpoint,
        args.expert_only_checkpoint,
        args.expert_semantic_checkpoint,
    ).launch(
        server_name=args.host,
        server_port=args.port,
        theme=gr.themes.Soft(primary_hue="indigo"),
        css=_CSS,
        head=_LIGHTBOX_HEAD,
    )


if __name__ == "__main__":
    main()