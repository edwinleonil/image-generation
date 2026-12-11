"""Gradio UI for Ideogram 4.6: create new images and edit existing ones.

Run with: .venv/Scripts/python app.py
"""

import argparse
import gc
import os
import random
import time
from pathlib import Path

# Must be set before transformers is imported: the hub kernels it would download
# (liger-kernels) need triton, which is not available on Windows.
os.environ.setdefault("USE_HUB_KERNELS", "0")

import gradio as gr
import torch
from PIL import Image
from ideogram4 import (
  PRESETS_4_6,
  Ideogram4_6Pipeline,
  Ideogram4_6PipelineConfig,
  check_sizes,
)

OUTPUT_DIR = Path(__file__).parent / "outputs"
WEIGHTS_REPOS = [
  "ideogram-ai/Ideogram-4.6-dev-nf4",
  "ideogram-ai/Ideogram-4.6-dev-fp8",
  "ideogram-ai/Ideogram-4.6-dev",
]
ASPECT_RATIOS = {
  "Square 1:1 (1024x1024)": (1024, 1024),
  "Landscape 3:2 (1536x1024)": (1536, 1024),
  "Portrait 2:3 (1024x1536)": (1024, 1536),
  "Widescreen 16:9 (1920x1088)": (1920, 1088),
  "Phone 9:16 (1024x1792)": (1024, 1792),
  "Ultrawide 21:9 (2048x768)": (2048, 768),
  "Custom": None,
}
MAX_SEED = 2**31 - 1
MIN_SIDE = 256

_pipeline: Ideogram4_6Pipeline | None = None
_loaded_repo: str | None = None


def get_pipeline(weights_repo: str, progress: gr.Progress) -> Ideogram4_6Pipeline:
  """Load the model on first use and keep it in memory between generations."""
  global _pipeline, _loaded_repo
  if _pipeline is None or _loaded_repo != weights_repo:
    _pipeline = None
    gc.collect()
    torch.cuda.empty_cache()
    progress(0, desc=f"Loading {weights_repo} (first run downloads the weights)...")
    config = Ideogram4_6PipelineConfig()
    config.weights_repo = weights_repo
    try:
      _pipeline = Ideogram4_6Pipeline.from_pretrained(
        config=config, dtype=torch.bfloat16
      )
    except Exception as error:
      if "gated" in str(error).lower() or "401" in str(error) or "403" in str(error):
        raise gr.Error(
          f"Access to {weights_repo} was denied. Accept the license on its Hugging "
          "Face page and run `.venv/Scripts/hf auth login`."
        ) from error
      raise
    _loaded_repo = weights_repo
  return _pipeline


def generate(
  prompt: str,
  weights_repo: str,
  seed: int,
  progress: gr.Progress,
  *,
  reference_images: list | None = None,
  width: int | None = None,
  height: int | None = None,
  snapback: bool = True,
):
  if not prompt or not prompt.strip():
    raise gr.Error("Please enter a prompt.")
  references = reference_images or []
  try:
    check_sizes([references], height=height, width=width)
  except ValueError as error:
    raise gr.Error(str(error)) from error

  seed = random.randint(0, MAX_SEED) if seed < 0 else int(seed)
  pipe = get_pipeline(weights_repo, progress)
  preset = PRESETS_4_6["V4_6_TURBO_12"]
  progress(0.5, desc="Generating...")
  try:
    images = pipe(
      prompt.strip(),
      reference_images=[references],
      height=height,
      width=width,
      num_steps=preset.num_steps,
      mu=preset.mu,
      std=preset.std,
      alpha=preset.alpha,
      seed=seed,
      snapback=snapback,
    )
  except ValueError as error:
    raise gr.Error(str(error)) from error
  except torch.cuda.OutOfMemoryError as error:
    gc.collect()
    torch.cuda.empty_cache()
    raise gr.Error(
      "Out of GPU memory. Try a smaller size or the nf4 weights."
    ) from error

  OUTPUT_DIR.mkdir(exist_ok=True)
  path = OUTPUT_DIR / f"{time.strftime('%Y%m%d-%H%M%S')}-seed{seed}.png"
  images[0].save(path)
  return images[0], seed


def on_aspect_change(choice: str):
  size = ASPECT_RATIOS[choice]
  if size is None:
    return gr.update(interactive=True), gr.update(interactive=True)
  return (
    gr.update(value=size[0], interactive=False),
    gr.update(value=size[1], interactive=False),
  )


def create_image(
  prompt, aspect, width, height, seed, weights_repo, progress=gr.Progress()
):
  return generate(
    prompt,
    weights_repo,
    seed,
    progress,
    width=int(width),
    height=int(height),
  )


def scale_image(image, scale: float):
  """Shrink an input image by `scale`, never below the model's minimum side."""
  if scale >= 1:
    return image
  scale = max(scale, MIN_SIDE / min(image.size))
  if scale >= 1:
    return image
  size = (max(1, round(image.width * scale)), max(1, round(image.height * scale)))
  return image.resize(size, Image.LANCZOS)


def edit_image(
  prompt,
  image,
  extra_images,
  input_scale,
  keep_size,
  width,
  height,
  snapback,
  seed,
  weights_repo,
  progress=gr.Progress(),
):
  if image is None:
    raise gr.Error("Please upload an image to edit.")
  references = [scale_image(image.convert("RGB"), input_scale)]
  for item in extra_images or []:
    # Gallery items arrive as (image, caption) pairs.
    extra = item[0] if isinstance(item, (tuple, list)) else item
    references.append(scale_image(extra.convert("RGB"), input_scale))
  return generate(
    prompt,
    weights_repo,
    seed,
    progress,
    reference_images=references,
    width=None if keep_size else int(width),
    height=None if keep_size else int(height),
    snapback=snapback,
  )


def build_ui() -> gr.Blocks:
  with gr.Blocks(title="Ideogram 4.6") as demo:
    gr.Markdown(
      "# Ideogram 4.6\n"
      "Create new images or edit existing ones. Images are also saved to `outputs/`. "
      "The first generation loads the model and takes a while."
    )
    with gr.Accordion("Model settings", open=False):
      weights_repo = gr.Dropdown(
        WEIGHTS_REPOS,
        value=WEIGHTS_REPOS[0],
        label="Weights",
        info="nf4 (14 GB) fits a 24 GB GPU. bf16 (38 GB) needs far more VRAM.",
      )

    with gr.Tabs():
      with gr.Tab("Create"):
        with gr.Row():
          with gr.Column():
            create_prompt = gr.Textbox(
              label="Prompt",
              lines=4,
              placeholder="a ginger cat wearing a tiny wizard hat reading a spellbook",
            )
            aspect = gr.Dropdown(
              list(ASPECT_RATIOS), value=next(iter(ASPECT_RATIOS)), label="Size"
            )
            with gr.Row():
              create_width = gr.Slider(
                256, 4096, value=1024, step=16, label="Width", interactive=False
              )
              create_height = gr.Slider(
                256, 4096, value=1024, step=16, label="Height", interactive=False
              )
            create_seed = gr.Number(
              value=-1, precision=0, label="Seed (-1 = random)"
            )
            create_button = gr.Button("Create", variant="primary")
          with gr.Column():
            create_output = gr.Image(label="Result", format="png")
            create_used_seed = gr.Number(label="Seed used", precision=0)
        aspect.change(on_aspect_change, aspect, [create_width, create_height])
        create_button.click(
          create_image,
          [create_prompt, aspect, create_width, create_height, create_seed, weights_repo],
          [create_output, create_used_seed],
        )

      with gr.Tab("Edit"):
        with gr.Row():
          with gr.Column():
            edit_input = gr.Image(label="Image to edit", type="pil", format="png")
            edit_prompt = gr.Textbox(
              label="What should change?",
              lines=3,
              placeholder="change the coat to deep green, keep everything else the same",
            )
            with gr.Accordion("Extra reference images (optional)", open=False):
              gr.Markdown(
                "Refer to images by position in the prompt: the image above is "
                "image 1, the first one here is image 2, and so on."
              )
              edit_extra = gr.Gallery(
                label="Extra references", type="pil", columns=4, height=160
              )
            input_scale = gr.Slider(
              0.1,
              1.0,
              value=1 / 3,
              step=0.01,
              label="Shrink input first (scale)",
              info="1/3 by default: faster and uses less memory. 1.0 keeps the original size.",
            )
            with gr.Accordion("Advanced", open=False):
              keep_size = gr.Checkbox(value=True, label="Keep the input image's size")
              with gr.Row():
                edit_width = gr.Slider(
                  256, 4096, value=1024, step=16, label="Width", visible=False
                )
                edit_height = gr.Slider(
                  256, 4096, value=1024, step=16, label="Height", visible=False
                )
              snapback = gr.Checkbox(
                value=True,
                label="Keep unedited pixels exact (snapback)",
                info="Turn off for subtle whole-image changes such as restyling.",
              )
              edit_seed = gr.Number(
                value=-1, precision=0, label="Seed (-1 = random)"
              )
            edit_button = gr.Button("Edit", variant="primary")
          with gr.Column():
            edit_output = gr.Image(label="Result", format="png")
            edit_used_seed = gr.Number(label="Seed used", precision=0)
        keep_size.change(
          lambda keep: (gr.update(visible=not keep), gr.update(visible=not keep)),
          keep_size,
          [edit_width, edit_height],
        )
        edit_button.click(
          edit_image,
          [
            edit_prompt,
            edit_input,
            edit_extra,
            input_scale,
            keep_size,
            edit_width,
            edit_height,
            snapback,
            edit_seed,
            weights_repo,
          ],
          [edit_output, edit_used_seed],
        )
  return demo


if __name__ == "__main__":
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--port", type=int, default=7860)
  parser.add_argument(
    "--share", action="store_true", help="Create a public gradio.live link."
  )
  args = parser.parse_args()
  build_ui().queue().launch(server_port=args.port, share=args.share, inbrowser=True)
