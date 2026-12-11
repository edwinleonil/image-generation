# image-generation
A repo for image editing and generation

## Ideogram 4.6 setup

- Official code is cloned in `ideogram4.6/` (git-ignored) and installed editable in `.venv/` (Python 3.12, PyTorch cu128).
- Weights are gated: accept the license on the model pages, then run `.venv/Scripts/hf auth login`.
- Hardware: RTX 3090 (24 GB), so use the nf4 weights (`--weights-repo ideogram-ai/Ideogram-4.6-dev-nf4`). The local Qwen3-VL magic prompt does not work with quantized weights, so pass `--no-magic-prompt` (or `--magic-prompt-url` with a vLLM server).

Run from `ideogram4.6/`:

```
# text to image
../.venv/Scripts/python run_inference.py --weights-repo ideogram-ai/Ideogram-4.6-dev-nf4 --no-magic-prompt --prompt "..." --width 1024 --height 1024 --output ../outputs/out.png

# edit an image (omit width/height to keep the input size)
../.venv/Scripts/python run_inference.py --weights-repo ideogram-ai/Ideogram-4.6-dev-nf4 --no-magic-prompt --prompt "change the coat to deep green, keep everything else the same" --reference-image in.png --output ../outputs/edited.png
```

## Web UI

```
.venv/Scripts/python app.py
```

Opens http://127.0.0.1:7860 with a **Create** tab and an **Edit** tab (optional extra reference images, keep-size and snapback options). Results are saved to `outputs/`. The model loads on the first generation and stays in memory.
