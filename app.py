"""Local Gradio demo: RGB → synthetic HSI → CASSI measurement → MST model zoo."""

import argparse
import getpass
import logging
import os
import socket
import tempfile
from base64 import b64encode
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
os.environ.setdefault("GRADIO_TEMP_DIR", str(ROOT / ".local/gradio-cache"))

import gradio as gr
import numpy as np
import torch

from mst_demo.artifacts import cleanup_result, export_result, spectrum_figure
from mst_demo.engine import Reconstructor
from mst_demo.models import MODELS
from mst_demo.spectral import (
    DEFAULT_CHANNEL,
    DEFAULT_WAVELENGTH_TEXT,
    WAVELENGTHS,
    band_image,
    channel_gallery,
    parse_wavelengths,
)

LOG = logging.getLogger(__name__)


def project_badges():
    """Embed the badge art so visitors don't have to contact a badge service."""

    def icon(name):
        data = b64encode((ROOT / "figure/badges" / f"{name}.svg").read_bytes()).decode("ascii")
        return f'<img src="data:image/svg+xml;base64,{data}" alt="">'

    def hub_badge(prefix, text, short):
        return (
            f"<span>{logo}<span>{prefix}</span></span>"
            f'<span class="hub"><span>{text}</span><span class="short">{short}</span></span>'
        )

    zhihu = icon("zhihu-label")
    logo = icon("huggingface")
    resources = (
        (
            "GitHub code",
            "https://github.com/caiyuanhao1998/MST",
            f'<span class="brand">{icon("github")}</span><span class="code">Code</span>',
        ),
        (
            "MST paper on arXiv",
            "https://arxiv.org/abs/2111.07910",
            '<span>arXiv</span><span class="paper">MST</span>',
        ),
        (
            "MST++ · NTIRE 2022 winner",
            "https://github.com/caiyuanhao1998/MST-plus-plus/",
            '<span>NTIRE<span>&nbsp;2022</span></span><span class="award">Winner</span>',
        ),
        (
            "MST on Zhihu",
            "https://zhuanlan.zhihu.com/p/501101943",
            f'<span class="brand">{zhihu}</span><span class="zhihu">MST</span>',
        ),
        (
            "CST on Zhihu",
            "https://zhuanlan.zhihu.com/p/544979161",
            f'<span class="brand">{zhihu}</span><span class="zhihu">CST</span>',
        ),
        (
            "DAUHST on Zhihu",
            "https://zhuanlan.zhihu.com/p/576280023",
            f'<span class="brand">{zhihu}</span><span class="zhihu">DAUHST</span>',
        ),
        (
            "Hugging Face Dataset",
            "https://huggingface.co/datasets/CaiYuanhao/MST",
            hub_badge("Hugging Face", "Dataset", "Data"),
        ),
        (
            "Hugging Face Model",
            "https://huggingface.co/CaiYuanhao/MST",
            hub_badge("Hugging Face", "Model", "Model"),
        ),
        (
            "Online Demo (RGB-to-HSI)",
            "https://huggingface.co/spaces/CaiYuanhao/MST-plus-plus",
            hub_badge("Online", "Demo (RGB-to-HSI)", "RGB"),
        ),
        (
            "Online Demo (SCI Reconstruction)",
            "https://huggingface.co/spaces/CaiYuanhao/MST",
            hub_badge("Online", "Demo (SCI Reconstruction)", "SCI"),
        ),
    )
    links = (
        f'<a href="{url}" aria-label="{label}" title="{label}" target="_blank" '
        f'rel="noopener noreferrer">{badge}</a>'
        for label, url, badge in resources
    )
    return '<nav aria-label="Project resources">' + "".join(links) + "</nav>"


INIT_UI = r"""() => {
    // Gradio resets its initial gallery selection when the first results arrive.
    // Mark the active band from the preview label and expose full wavelengths.
    const preview = document.querySelector("#reconstruction-preview");
    const bands = document.querySelector("#spectral-gallery");
    function markBand() {
        const label = preview?.querySelector("label")?.textContent || "";
        const current = label.trim().replace(/\s+/g, " ");
        bands?.querySelectorAll("button.thumbnail-item").forEach(button => {
            const description = button.querySelector("img")?.alt;
            if (description) {
                button.title = description;
                button.setAttribute("aria-label", description);
            }
            const wavelength = description?.split("·").pop().trim();
            button.setAttribute("aria-pressed", String(wavelength === current));
        });
    }
    const observer = new MutationObserver(markBand);
    if (preview) observer.observe(preview, {subtree: true, childList: true, characterData: true});
    if (bands) observer.observe(bands, {subtree: true, childList: true, characterData: true});
    markBand();
    // The coded measurement is wider than a square band. Limit all three images
    // to the height that fits the widest aspect ratio in its own column.
    const comparison = document.querySelector("#comparison-row");
    const views = comparison.querySelectorAll(".mst-image");
    function alignImages() {
        let limit = Infinity;
        for (const view of views) {
            const image = view.querySelector(".image-frame img");
            if (!image?.naturalWidth) continue;
            const width = image.closest(".image-frame").getBoundingClientRect().width;
            if (width) limit = Math.min(limit, width * image.naturalHeight / image.naturalWidth);
        }
        if (Number.isFinite(limit)) comparison.style.setProperty("--photo-limit", limit + "px");
    }
    const imageSizes = new ResizeObserver(alignImages);
    views.forEach(view => imageSizes.observe(view));
    comparison.addEventListener("load", event => {
        if (event.target.matches(".mst-image .image-frame img")) alignImages();
    }, true);

    // Keep the curve readable even on small phones without a separate analysis tab.
    const plot = document.querySelector("#spectrum-plot");
    const zoom = document.querySelector("#spectrum-zoom");
    function expandSpectrum() {
        const image = plot.querySelector("img");
        if (!image || zoom.open || comparison.hasAttribute("data-running")) return;
        zoom.querySelector("img").src = image.src;
        zoom.showModal();
    }
    document.querySelector("#expand-spectrum").addEventListener("click", expandSpectrum);
    plot.addEventListener("click", expandSpectrum);
    zoom.addEventListener("click", () => zoom.close());

    // Include time waiting in the local inference queue.
    const run = document.querySelector("#reconstruct");
    const runLabel = run.textContent;
    run.setAttribute("aria-live", "polite");
    const measurement = document.querySelector("#measurement-image");
    const panels = [measurement, preview, plot, bands];
    const clocks = panels.map(panel => {
        const indicator = document.createElement("div");
        indicator.className = "mst-activity";
        indicator.setAttribute("aria-hidden", "true");
        indicator.innerHTML = [
            '<svg class="mst-hourglass" viewBox="0 0 32 32" fill="none" aria-hidden="true">',
            '<path stroke="currentColor" stroke-width="2.2" stroke-linecap="round" ',
            'd="M6 3H26 M6 29H26 M8 3V7C8 15 24 17 24 25V29 M24 3V7C24 15 8 17 8 25V29"/>',
            '<g fill="#e9a22d">',
            '<path class="mst-sand-top" d="M10.5 7H21.5Q21.5 10.5 16 13.5Q10.5 10.5 10.5 7Z"/>',
            '<path class="mst-sand-bottom" d="M10.5 25H21.5Q21.5 21.5 16 18.5Q10.5 21.5 10.5 25Z"/>',
            '</g></svg><span></span>',
        ].join("");
        panel.append(indicator);
        return indicator.querySelector("span");
    });
    let timer = null;
    run.addEventListener("click", event => {
        if (timer !== null) {
            event.stopImmediatePropagation();
            return;
        }
        const started = performance.now();
        function tick() {
            const totalSeconds = Math.floor((performance.now() - started) / 1000);
            const minutes = String(Math.floor(totalSeconds / 60)).padStart(2, "0");
            const seconds = String(totalSeconds % 60).padStart(2, "0");
            const elapsed = minutes + ":" + seconds;
            for (const clock of clocks) clock.textContent = elapsed;
        }
        for (const panel of panels) panel.setAttribute("aria-busy", "true");
        comparison.setAttribute("data-running", "");
        run.textContent = "Running…";
        tick();
        timer = setInterval(tick, 1000);
    }, true);
    run.addEventListener("mst-finished", () => {
        clearInterval(timer);
        timer = null;
        comparison.removeAttribute("data-running");
        for (const panel of panels) panel.removeAttribute("aria-busy");
        run.textContent = runLabel;
    });

    const root = document.querySelector("#mst-app");
    // Reserve the height of the single badge row as its labels adapt to the viewport.
    new ResizeObserver(([entry]) => {
        root.style.setProperty("--badges-h", entry.contentRect.height + "px");
    }).observe(document.querySelector("#mst-badges"));
    function fit() {
        root.toggleAttribute("data-short", window.innerHeight < 655);
        root.toggleAttribute("data-mini", window.innerHeight < 575);
    }
    window.addEventListener("resize", fit);
    fit();
}"""


def build_demo(engine):
    native_channels = list(range(1, 29))
    default_wavelength = float(WAVELENGTHS[DEFAULT_CHANNEL - 1])
    choices = engine.available_models()
    initial = (
        "mst_s"
        if any(key == "mst_s" for _, key in choices)
        else (choices[0][1] if choices else None)
    )
    output_root = ROOT / ".local/outputs"
    output_root.mkdir(parents=True, exist_ok=True)
    examples = sorted((ROOT / "demo/examples/simulation").glob("scene_*.png"))
    theme = gr.themes.Base(
        primary_hue="indigo",
        neutral_hue="slate",
        font=("Inter", "system-ui", "sans-serif"),
        font_mono=("Consolas", "monospace"),
    ).set(
        body_background_fill="#f5f7fb",
        border_color_primary="#d6deea",
        body_text_color_subdued="#475870",
        body_text_color_subdued_dark="*neutral_300",
        button_primary_background_fill="#3659a1",
        button_primary_background_fill_hover="#294783",
        button_primary_text_color="white",
        button_primary_text_color_dark="white",
        button_primary_background_fill_dark="#425fa6",
        block_shadow="none",
        layout_gap="12px",
        button_large_radius="7px",
        button_small_radius="6px",
        block_radius="7px",
    )
    gallery_options = dict(
        show_label=False,
        height="auto",
        format="png",
        interactive=False,
        allow_preview=False,
        preview=False,
        show_share_button=False,
        show_download_button=False,
        show_fullscreen_button=False,
        min_width=0,
    )
    with gr.Blocks(
        title="MST · CVPR 2022", theme=theme, css_paths=ROOT / "demo.css", analytics_enabled=False
    ) as demo:
        state = gr.State(value=None, time_to_live=3600, delete_callback=cleanup_result)
        band = gr.State(value=DEFAULT_CHANNEL)
        # Keep the existing API inputs and outputs outside the visible workspace.
        brightness = gr.Number(value=1, minimum=0.1, maximum=5, label="Brightness", visible=False)
        color = gr.Checkbox(value=True, label="Pseudocolor", visible=False)
        mask_image = gr.Image(label="Mask", visible=False, interactive=False, format="png")
        status = gr.Markdown(visible=False)
        with gr.Column(elem_id="mst-app", min_width=0):
            with gr.Row(elem_id="mst-header"):
                gr.HTML("<h1>MST <span>· CVPR 2022</span></h1>", elem_id="mst-title", padding=False)
            gr.HTML(project_badges(), elem_id="mst-badges", padding=False)
            with gr.Row(elem_id="comparison-row"):
                with gr.Column(
                    min_width=0, elem_id="input-column", elem_classes="mst-pane"
                ):
                    source = gr.Image(
                        label="RGB",
                        placeholder="Upload image",
                        type="pil",
                        image_mode="RGB",
                        sources=["upload"],
                        height="var(--image-height)",
                        elem_id="rgb-input",
                        elem_classes="mst-image",
                        show_share_button=False,
                    )
                    example_gallery = None
                    if examples:
                        gr.Markdown("**SCI examples**", elem_id="example-strip-label")
                        example_gallery = gr.Gallery(
                            value=[
                                (str(path), f"Scene {i:02d}")
                                for i, path in enumerate(examples, 1)
                            ],
                            label="Official SCI RGB examples",
                            columns=5,
                            rows=2,
                            object_fit="cover",
                            elem_id="sci-examples",
                            **gallery_options,
                        )
                    with gr.Row(elem_id="model-controls"):
                        model = gr.Dropdown(
                            choices=choices,
                            value=initial,
                            label="Model",
                            min_width=0,
                            elem_id="model-dropdown",
                        )
                        refresh = gr.Button(
                            "Refresh weights",
                            size="sm",
                            min_width=0,
                            elem_id="refresh-weights",
                        )
                    with gr.Row(elem_id="action-row"):
                        run = gr.Button(
                            "Reconstruct", variant="primary", elem_id="reconstruct"
                        )
                        clear = gr.Button("Clear", elem_id="clear-images")
                with gr.Column(
                    min_width=0, elem_id="diagnostics-column", elem_classes="mst-pane"
                ):
                    measurement_image = gr.Image(
                        label="Measurement",
                        height="var(--image-height)",
                        interactive=False,
                        format="png",
                        show_share_button=False,
                        elem_id="measurement-image",
                        elem_classes="mst-image",
                        min_width=0,
                    )
                    gr.HTML(
                        '<strong>Spectrum</strong>'
                        '<button id="expand-spectrum" aria-label="Enlarge spectrum" '
                        'title="Enlarge spectrum" type="button">'
                        '<svg viewBox="0 0 16 16" width="14" height="14" fill="none" '
                        'stroke="currentColor" stroke-width="1.4" aria-hidden="true">'
                        '<path d="M6 2H2V6 M10 2H14V6 M2 10V14H6 M10 14H14V10"/>'
                        '</svg></button>'
                        '<dialog id="spectrum-zoom" aria-label="Enlarged spectrum">'
                        '<button type="button" aria-label="Close spectrum">×</button>'
                        '<img alt="Synthetic and reconstructed spectra"></dialog>',
                        elem_id="spectrum-title",
                        padding=False,
                    )
                    spectrum = gr.Plot(
                        label="Synthetic and reconstructed spectra",
                        show_label=False,
                        elem_id="spectrum-plot",
                    )
                with gr.Column(
                    min_width=0, elem_id="result-column", elem_classes="mst-pane"
                ):
                    overview = gr.Image(
                        label=f"{default_wavelength:g}\u00a0nm",
                        elem_id="reconstruction-preview",
                        elem_classes="mst-image",
                        interactive=False,
                        height="var(--image-height)",
                        format="png",
                        show_share_button=False,
                    )
                    gr.HTML(
                        "<strong>Spectral channels</strong>"
                        "<span>Click a pixel to view its spectrum.</span>",
                        elem_id="channel-strip-label",
                        padding=False,
                    )
                    gallery = gr.Gallery(
                        label="Reconstructed spectral channels",
                        columns=7,
                        rows=4,
                        object_fit="contain",
                        elem_id="spectral-gallery",
                        **gallery_options,
                    )

        # Retain the public API signatures without rendering additional screens.
        export_channels = gr.CheckboxGroup(
            choices=[(f"Ch {i:02d}", i) for i in native_channels],
            value=native_channels,
            label="Channels to export",
            visible=False,
        )
        wavelength_text = gr.Textbox(
            value=DEFAULT_WAVELENGTH_TEXT, label="Wavelength labels (nm)", visible=False
        )
        mat_file = gr.File(label="Full HSI cube (MAT)", interactive=False, visible=False)
        zip_file = gr.File(label="Selected PNG channels (ZIP)", interactive=False, visible=False)
        export_help = gr.Markdown(visible=False)
        export_button = gr.Button("Export selected channels", visible=False, interactive=False)
        apply_settings = gr.Button("Apply wavelength labels", visible=False)

        outputs = [
            overview,
            gallery,
            measurement_image,
            mask_image,
            spectrum,
            mat_file,
            zip_file,
            export_help,
            export_button,
            status,
            state,
        ]
        view_outputs = [overview, gallery, spectrum, mat_file, zip_file, export_help, export_button]
        serial = {"concurrency_id": "inference", "concurrency_limit": 1}

        def export_indices(selected):
            values = sorted({int(i) for i in (selected or [])})
            if any(i < 1 or i > 28 for i in values):
                raise ValueError("Export channels must be between 1 and 28.")
            return [i - 1 for i in values]

        def export_summary(record, selected):
            indices = export_indices(selected)
            if record is None:
                return "Reconstruct an image first to enable export."
            if not indices:
                return "No channels selected."
            noun = "channel" if len(indices) == 1 else "channels"
            return f"**{len(indices)} {noun} selected.**"

        def cleared(old):
            cleanup_result(old)
            return {
                overview: None,
                gallery: gr.update(value=[], selected_index=None),
                measurement_image: None,
                mask_image: None,
                spectrum: None,
                mat_file: None,
                zip_file: None,
                export_help: "Reconstruct an image first to enable export.",
                export_button: gr.update(interactive=False),
                state: None,
                status: "",
            }

        def channel_view(record, channel, gain, pseudocolor, wave):
            channel = int(channel)
            if not 1 <= channel <= 28:
                raise ValueError("Choose a channel between 1 and 28.")
            preview = (
                None
                if record is None
                else band_image(record["cube"], channel - 1, wave, gain, pseudocolor)
            )
            return gr.update(value=preview, label=f"{wave[channel - 1]:g}\u00a0nm")

        def render(record, channel, gain, pseudocolor, labels, selected):
            wave = parse_wavelengths(labels)
            preview = channel_view(record, channel, gain, pseudocolor, wave)
            indices = export_indices(selected)
            if record is None:
                return {
                    overview: preview,
                    gallery: gr.update(value=[], selected_index=None),
                    spectrum: None,
                    mat_file: None,
                    zip_file: None,
                    export_help: export_summary(None, selected),
                    export_button: gr.update(interactive=False),
                }
            mat, _ = export_result(
                record, wave, range(28), gain, pseudocolor, include_channels=False
            )
            return {
                overview: preview,
                gallery: gr.update(
                    value=channel_gallery(record["cube"], range(28), wave, gain, pseudocolor),
                    selected_index=int(channel) - 1,
                ),
                spectrum: spectrum_figure(record, wave),
                mat_file: mat,
                zip_file: None,
                export_help: export_summary(record, selected),
                export_button: gr.update(interactive=bool(indices)),
            }

        def update_view(*args):
            try:
                return render(*args)
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc

        def reconstruct(image, key, channel, gain, pseudocolor, labels, selected, old):
            record = None
            try:
                parse_wavelengths(labels)
                export_indices(selected)
                if key not in MODELS:
                    raise ValueError(
                        "No model selected. Run python scripts/download_demo_assets.py."
                    )
                prepared = engine.prepare(image)
                record = engine.reconstruct(prepared, key)
                record["artifact_dir"] = tempfile.mkdtemp(prefix="run-", dir=output_root)
                result = render(record, channel, gain, pseudocolor, labels, selected)
                y = prepared["measurement"]
                measurement_preview = np.rint(
                    np.clip(y / max(float(y.max()), 1e-8), 0, 1) * 255
                ).astype(np.uint8)
                h, w, _ = record["cube"].shape
                elapsed = record["synthesis_seconds"] + record["inference_seconds"]
                message = f"**{MODELS[key].label}** · {w} × {h} × 28 bands · {elapsed:.2f} s"
                if record["range_warning"]:
                    gr.Warning(record["range_warning"])
                    message += "\n\n**Output range warning:** " + record["range_warning"]
                result.update(
                    {
                        measurement_image: measurement_preview,
                        mask_image: np.rint(prepared["mask"] * 255).astype(np.uint8),
                        state: record,
                        status: message,
                    }
                )
                cleanup_result(old)
                return result
            except (ValueError, OSError) as exc:
                cleanup_result(record)
                raise gr.Error(str(exc)) from exc
            except Exception as exc:
                cleanup_result(record)
                LOG.exception("Reconstruction failed")
                raise gr.Error(f"Reconstruction failed: {exc}") from exc

        generation = run.click(
            cleared,
            [state],
            outputs,
            api_name=False,
            show_progress="hidden",
            **serial,
        ).then(
            reconstruct,
            [source, model, band, brightness, color, wavelength_text, export_channels, state],
            outputs,
            api_name="reconstruct",
            show_progress="hidden",
            **serial,
        )
        # A client-only .then runs after errors too, without another server request.
        generation.then(
            fn=None,
            js='() => { document.querySelector("#reconstruct").dispatchEvent(new Event("mst-finished")); }',
            queue=False,
            show_progress="hidden",
            api_name=False,
        )
        if example_gallery is not None:

            def select_example(event: gr.SelectData):
                return str(examples[int(event.index)])

            example_gallery.select(
                select_example,
                outputs=source,
                api_name=False,
                show_progress="hidden",
                trigger_mode="always_last",
                **serial,
            )
            # Clearing or replacing the input must allow the same scene to be selected again.
            gr.on(
                [source.clear, source.upload, clear.click],
                lambda: gr.Gallery(selected_index=None),
                outputs=example_gallery,
                queue=False,
                show_progress="hidden",
                api_name=False,
            )
        source.change(cleared, [state], outputs, api_name=False, show_progress="hidden", **serial)
        clear.click(
            lambda old: {source: None, **cleared(old)},
            [state],
            [source] + outputs,
            api_name=False,
            show_progress="hidden",
            **serial,
        )
        refresh.click(
            lambda: gr.update(choices=engine.available_models()),
            outputs=model,
            api_name=False,
            show_progress="hidden",
        )

        def inspect_thumbnail(record, gain, pseudocolor, labels, event: gr.SelectData):
            if record is None:
                return {overview: gr.skip(), band: gr.skip()}
            try:
                channel = int(event.index) + 1
                wave = parse_wavelengths(labels)
                return {
                    overview: channel_view(record, channel, gain, pseudocolor, wave),
                    band: channel,
                }
            except (ValueError, TypeError) as exc:
                raise gr.Error(str(exc)) from exc

        gallery.select(
            inspect_thumbnail,
            [state, brightness, color, wavelength_text],
            [overview, band],
            api_name=False,
            show_progress="hidden",
            trigger_mode="always_last",
            **serial,
        )
        view_inputs = [state, band, brightness, color, wavelength_text, export_channels]
        apply_settings.click(
            update_view,
            view_inputs,
            view_outputs,
            api_name="update_wavelengths",
            show_progress="hidden",
            **serial,
        )

        def export_selected(record, selected, labels, gain, pseudocolor):
            if record is None:
                raise gr.Error("Reconstruct an image first.")
            try:
                indices = export_indices(selected)
                if not indices:
                    raise ValueError("Select at least one channel before exporting.")
                wave = parse_wavelengths(labels)
                _, zipped = export_result(
                    record, wave, indices, gain, pseudocolor, include_cube=False
                )
                noun = "channel" if len(indices) == 1 else "channels"
                return (
                    zipped,
                    f"**ZIP ready** · {len(indices)} {noun} exported.",
                )
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc

        export_button.click(
            export_selected,
            [state, export_channels, wavelength_text, brightness, color],
            [zip_file, export_help],
            api_name="export_selected_channels",
            show_progress="hidden",
            **serial,
        )

        def select_pixel(record, labels, event: gr.SelectData):
            if record is None:
                return gr.skip()
            try:
                wave = parse_wavelengths(labels)
            except ValueError as exc:
                raise gr.Error(str(exc)) from exc
            x, y = map(int, event.index)
            h, w, _ = record["cube"].shape
            point = (min(max(x, 0), w - 1), min(max(y, 0), h - 1))
            return spectrum_figure(record, wave, point)

        overview.select(
            select_pixel,
            [state, wavelength_text],
            spectrum,
            api_name=False,
            show_progress="hidden",
            **serial,
        )
        demo.load(fn=None, js=INIT_UI, api_name=False)
    return demo.queue(max_size=16, default_concurrency_limit=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument(
        "--weights-dir",
        type=Path,
        help="Model zoo directory; auto-detects simulation/test_code/model_zoo or pretrained_weights",
    )
    parser.add_argument("--mask", type=Path, default=ROOT / "datasets/TSA_simu_data/mask.mat")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7876)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    torch.set_num_threads(max(1, args.threads))
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    logging.basicConfig(level=logging.WARNING)
    try:
        engine = Reconstructor(args.device, args.weights_dir, args.mask)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    print(f"Local demo: http://127.0.0.1:{args.port}", flush=True)
    print(
        f"If this is a remote server, run on YOUR computer:\n"
        f"  ssh -N -L {args.port}:127.0.0.1:{args.port} "
        f"{getpass.getuser()}@{socket.gethostname()}",
        flush=True,
    )
    build_demo(engine).launch(
        server_name=args.host, server_port=args.port, share=False, show_error=True
    )


if __name__ == "__main__":
    main()
