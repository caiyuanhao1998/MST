"""Check the local Gradio layout, reconstruction workflow and export API."""

import argparse
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import scipy.io as sio
from gradio_client import Client, handle_file
from PIL import Image
from playwright.sync_api import expect, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "demo/examples/simulation"
SPACE = "https://huggingface.co/spaces/CaiYuanhao/MST"
BANDS = "#spectral-gallery .thumbnail-item"


def check_layout(page, width, height):
    page.set_viewport_size({"width": width, "height": height})
    # Let the ResizeObserver apply the common height before measuring the images.
    page.evaluate(
        "() => new Promise(done => requestAnimationFrame(() => requestAnimationFrame(done)))"
    )
    geometry = page.evaluate("""() => {
        const rect = selector => document.querySelector(selector).getBoundingClientRect();
        const images = [...document.querySelectorAll('.mst-image .image-frame img')];
        const boxes = images.map(img => img.getBoundingClientRect());
        const grids = [...document.querySelectorAll('.grid-wrap')];
        const doc = document.documentElement;
        return {
            page: [doc.scrollWidth, doc.scrollHeight],
            heights: boxes.map(box => box.height),
            tops: boxes.map(box => box.top),
            bottom: ['#action-row', '#spectrum-plot', '#spectral-gallery'].map(s => rect(s).bottom),
            badgeGap: rect('#comparison-row').top - rect('#mst-badges nav').bottom,
            galleryOverflow: grids.some(g => g.scrollWidth > g.clientWidth ||
                                             g.scrollHeight > g.clientHeight),
            clipped: [...document.querySelectorAll('.thumbnail-item')].some(item => {
                const tile = item.getBoundingClientRect();
                const grid = item.closest('.grid-wrap').getBoundingClientRect();
                return tile.width <= 0 || tile.height <= 0 || tile.left < grid.left - 1 ||
                    tile.right > grid.right + 1 || tile.top < grid.top - 1 || tile.bottom > grid.bottom + 1;
            })
        };
    }""")
    assert geometry["page"] == [width, height], geometry
    assert not geometry["galleryOverflow"] and not geometry["clipped"], geometry
    assert geometry["badgeGap"] >= 8, geometry
    assert len(geometry["heights"]) == 3 and min(geometry["heights"]) > 0, geometry
    alignment = ("heights", "tops", "bottom") if width >= 1024 else ("heights", "tops")
    for key in alignment:
        values = geometry[key]
        assert max(values) - min(values) <= 1, geometry
    return geometry


def reconstruct(page):
    # Capture the busy state synchronously, even on a fast GPU.
    page.evaluate("""() => {
        document.querySelector('#reconstruct').addEventListener('click', () => {
            const panels = document.querySelectorAll('#comparison-row[data-running] [aria-busy=true] .mst-activity');
            window.busy = [...panels].map(el => ({
                clock: el.textContent,
                animated: getComputedStyle(el.querySelector('svg')).animationName !== 'none',
                visible: el.getBoundingClientRect().height > 0
            }));
        }, {once:true});
    }""")
    page.locator("#reconstruct").click()
    busy = page.evaluate("window.busy")
    assert len(busy) == 4 and all(
        p["clock"] == "00:00" and p["visible"] and p["animated"] for p in busy
    ), busy
    expect(page.locator("#reconstruct")).to_have_text("Reconstruct", timeout=120000)
    expect(page.locator(".mst-activity:visible")).to_have_count(0)
    expect(page.locator(BANDS)).to_have_count(28)
    expect(page.locator(BANDS + "[aria-pressed=true]")).to_have_count(1)
    page.wait_for_function("""() => {
        const images = document.querySelectorAll('.mst-image .image-frame img, #spectrum-plot img, .thumbnail-item img');
        return images.length === 3 + 1 + 10 + 28 &&
            [...images].every(img => img.complete && img.naturalWidth);
    }""")


def check_browser(page, url, output):
    page.goto(url, wait_until="domcontentloaded")
    expect(page).to_have_title("MST · CVPR 2022")
    expect(page.locator("#mst-title h1")).to_have_text("MST · CVPR 2022")
    expect(page.locator("#mst-badges a")).to_have_count(10)
    link = page.get_by_role("link", name="Online Demo | SCI Reconstruction", exact=True)
    expect(link).to_have_attribute("href", SPACE)
    expect(link).to_have_attribute("target", "_blank")
    expect(page.locator("#mst-counts, #run-status, [role=tab]:visible")).to_have_count(0)
    for label in ("Mask", "Brightness", "Pseudocolor", "Daily success history"):
        expect(page.get_by_text(label, exact=True)).not_to_be_visible()
    expect(page.locator("#diagnostics-column #measurement-image")).to_be_visible()
    expect(page.locator("#diagnostics-column #spectrum-plot")).to_be_visible()
    examples = page.locator("#sci-examples .thumbnail-item")
    expect(examples).to_have_count(10)
    expect(page.locator(".mst-activity")).to_have_count(4)
    page.evaluate("document.fonts.ready")
    examples.last.click()
    source = page.locator("#rgb-input .image-frame img")
    source.wait_for()
    response = page.request.get(source.evaluate("img => img.currentSrc || img.src"))
    assert response.ok
    with Image.open(EXAMPLES / "scene_10.png") as original:
        np.testing.assert_array_equal(
            np.asarray(Image.open(io.BytesIO(response.body())).convert("RGB")),
            np.asarray(original.convert("RGB")),
        )

    examples.nth(3).click()
    page.wait_for_function(
        "document.querySelector('#rgb-input .image-frame img')?.naturalWidth === 297"
    )
    reconstruct(page)
    reconstruct(page)
    preview = page.locator("#reconstruction-preview")
    expect(preview.locator("label")).to_have_text("584.5 nm")
    expect(page.locator(BANDS).nth(21)).to_have_attribute("aria-pressed", "true")
    page.mouse.move(0, 0)
    sizes = {}
    for width, height in [
        (1366, 768),
        (1280, 720),
        (1024, 768),
        (768, 1024),
        (568, 320),
        (667, 375),
        (320, 568),
        (375, 667),
        (390, 844),
    ]:
        sizes[f"{width}x{height}"] = check_layout(page, width, height)
        if width in (1366, 390):
            name = "desktop" if width == 1366 else "mobile"
            page.screenshot(path=str(output / f"{name}.png"), full_page=True)

    page.locator(BANDS).last.click()
    expect(preview.locator("label")).to_have_text("648 nm")
    expect(page.locator(BANDS).last).to_have_attribute("aria-pressed", "true")
    expect(page.locator("#spectral-gallery .preview")).to_have_count(0)
    plot = page.locator("#spectrum-plot img")
    previous = plot.get_attribute("src")
    preview.locator(".image-frame img").click()
    page.wait_for_function(
        """old => {
        const plot = document.querySelector('#spectrum-plot img');
        return plot?.naturalWidth && plot.src !== old;
    }""",
        arg=previous,
    )
    page.locator("#expand-spectrum").click()
    dialog = page.locator("#spectrum-zoom")
    expect(dialog).to_be_visible()
    assert dialog.locator("img").get_attribute("src") == plot.get_attribute("src")
    page.keyboard.press("Escape")
    expect(dialog).not_to_be_visible()
    page.locator("#clear-images").click()
    expect(page.locator(BANDS)).to_have_count(0)
    expect(page.locator(".mst-image .image-frame img, #spectrum-plot img")).to_have_count(0)
    examples.nth(3).click()
    expect(source).to_be_visible()
    return sizes


def check_api(url, output):
    """Exercise the file and wavelength controls now exposed only through the API."""
    client = Client(url, verbose=False, download_files=output)
    result = client.predict(handle_file(str(EXAMPLES / "scene_04.png")), api_name="/reconstruct")
    raw = sio.loadmat(result[5])
    assert raw["cube"].shape == (256, 256, 28)
    assert raw["wavelengths_nm"].ravel()[0] == 453.5
    selected = [1, 7, 14, 28]
    archive_path, _ = client.predict(selected, api_name="/export_selected_channels")
    with zipfile.ZipFile(archive_path) as archive:
        assert len([p for p in archive.namelist() if p.endswith(".png")]) == 2 * len(selected)
        assert json.loads(archive.read("metadata.json"))["export_channels_1based"] == selected
        png = archive.read("display/ch_14_522.5nm.png")
        with Image.open(result[1]["value"][13]["image"]) as thumbnail:
            np.testing.assert_array_equal(
                np.asarray(Image.open(io.BytesIO(png))), np.asarray(thumbnail)
            )
    labels = ", ".join(str(x + 1) for x in raw["wavelengths_nm"].ravel())
    updated = client.predict(2, True, labels, selected, api_name="/update_wavelengths")
    data = sio.loadmat(updated[3])
    assert data["display_wavelengths_nm"].ravel()[0] == 454.5
    np.testing.assert_array_equal(data["wavelengths_nm"], raw["wavelengths_nm"])
    np.testing.assert_array_equal(data["cube"], raw["cube"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:7876")
    parser.add_argument("--output", type=Path, default=ROOT / ".local/browser-validation")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1366, "height": 768}, device_scale_factor=2)
        errors = []
        page.on("pageerror", lambda error: errors.append(error.stack))
        sizes = check_browser(page, args.url, args.output)
        assert not errors, errors
        browser.close()
    check_api(args.url, args.output)
    result = {"url": args.url, "passed": True, "browser_errors": errors, "layouts": sizes}
    (ROOT / "docs/browser_validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
