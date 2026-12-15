# Gradio demo

Install the shared environment with `pip install -r requirements.txt`, then follow the README to prepare the model weights and masks. The demo uses `simulation/test_code/model_zoo/` and the two sensing masks in `datasets/TSA_simu_data/`. All 10 RGB examples are included.

For a demo-only setup, `python scripts/download_demo_assets.py` prepares the assets without downloading the full datasets. It skips existing files and supports the older `pretrained_weights/` directory.

From the repository root, run

```bash
python app.py
```

Open <http://127.0.0.1:7876>. To choose a device or port, use `python app.py --device cpu --port 7877`. The **Online Demo** badge opens the [MST Space](https://huggingface.co/spaces/CaiYuanhao/MST) in a new tab. Local reconstruction runs on your machine.

## Reconstruct an image

1. Upload an RGB image or choose an SCI example. Select a model and click **Reconstruct**. The hourglasses show elapsed time in minutes and seconds, including time in the queue.
2. Compare the RGB input, the coded measurement and the reconstructed band. Choose any of the 28 thumbnails to change the preview. Its heading shows the wavelength in nanometers.
3. **Spectrum** initially compares spatial averages. Click a pixel in the reconstructed image to inspect its spectrum. Click the plot to enlarge it and press Escape to close it.
4. Click **Clear** to reset the images and results.

The demo synthesizes a 28-band HSI from the RGB input and simulates a CASSI measurement before running the selected pretrained model. The reference curve therefore represents a synthetic spectrum. Native wavelengths follow `visualization/show_simulation.m`.

The Gradio API retains `/reconstruct`, `/update_wavelengths` and `/export_selected_channels` for programmatic access. The MAT file contains all 28 raw bands. The ZIP contains display and grayscale PNGs for the selected channels. Display adjustments leave the raw reconstruction unchanged.
