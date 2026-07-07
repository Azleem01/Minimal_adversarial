# clip-immunize

A minimal, honest research/portfolio artifact: a single-surrogate PGD attack that
nudges an image's CLIP ViT-L/14 embedding away from its original value, plus a
robustness study showing how easily that shift is undone by ordinary image
purification (JPEG recompression, Gaussian blur, downscale/upscale).

## What it does

1. Loads an image, strips EXIF/metadata, resizes so the long side is `<=512px`.
2. Runs untargeted PGD (`src/immunize/attack.py`) in `[0,1]` pixel space: it perturbs
   the image, within an `epsilon`/255 L-infinity budget, to minimize the cosine
   similarity between the CLIP embedding of the perturbed image and the original —
   i.e. it pushes the embedding away from where it started.
3. Reports SSIM, PSNR, and `embedding_shift` (`1 - cosine_similarity`) between the
   original and protected image.
4. Sweeps JPEG quality, blur sigma, and downscale/upscale factor over the protected
   image and measures how much `embedding_shift` survives each purification —
   this is the honest part: the sweep is designed to show the protection degrading
   under mild, standard purification.

## Setup

```
python -m venv .venv
.venv/Scripts/activate   # or `source .venv/bin/activate` on macOS/Linux
pip install -r requirements.txt
```

CUDA users: install the matching CUDA build of `torch`/`torchvision` from
https://pytorch.org/get-started/locally/ before installing `requirements.txt`.
The first run of anything that loads `CLIPSurrogate` downloads the OpenAI
CLIP ViT-L/14 weights (~890MB) via `open_clip_torch`/`huggingface_hub`.

## Run

Tests:
```
pytest tests/ -v
```

Purification robustness sweep (CLI, produces a plot):
```
python scripts/run_purification.py --input path/to/image.jpg --output out/
```

Streamlit app:
```
streamlit run app.py
```

## Decisions

Design choices not pinned by the original spec, made by picking the simplest
correct option:

- **Resize filter**: `PIL.Image.LANCZOS` for the load-time long-side resize.
- **EXIF stripping**: `ImageOps.exif_transpose` + `.convert("RGB")` on load (drops
  metadata before it ever reaches the tensor); `save_png` always builds a fresh
  `Image.fromarray` with no metadata, so exports are metadata-free regardless.
- **JPEG purification**: implemented as an in-memory PIL encode/decode round-trip
  (non-differentiable — this is a post-hoc purification, not part of the attack).
- **Gaussian blur kernel size**: derived from sigma as `2 * round(3*sigma) + 1`
  (odd, ~3-sigma radius), via `torchvision.transforms.functional.gaussian_blur`.
- **Model loading in the UI**: `st.cache_resource` on `CLIPSurrogate()` construction,
  since the weight load is the slow part and the model is stateless/frozen.
- **Purification sweep plot layout**: one PNG, three subplots (one per purifier)
  sharing a y-axis, rather than overlaying differently-scaled x-axes on one plot.
- **Default purification sweep budgets**: JPEG quality `{90,70,50,30,10}`, blur sigma
  `{0.5,1,2,3,4}`, downscale factor `{1.5,2,3,4}` — mild-to-moderate, chosen to show
  the collapse curve rather than only extremes.

## Threat model

This is a **white-box, single-surrogate** study: the attack has full gradient access
to one specific, known, frozen CLIP ViT-L/14 (OpenAI weights) model and optimizes
directly against it. It does not use an ensemble of surrogates, does not attack a
generative pipeline (VAE/diffusion) end-to-end, and does not train anything.

Two things follow directly from that framing, and the `run_purification.py` /
Streamlit sweep exists specifically to demonstrate the first:

- **The protection measurably degrades under standard purification, and collapses
  under moderate purification.** A real run of `scripts/run_purification.py`
  (`epsilon=8, alpha=2, iters=40`) on a sample photo gave an unpurified
  `embedding_shift` of **1.277**. Surviving shift after each purifier:

  | JPEG quality | shift | | blur sigma | shift | | downscale factor | shift |
  |---|---|---|---|---|---|---|---|
  | 90 | 1.168 | | 0.5 | 1.278 | | 1.5 | 1.248 |
  | 70 | 1.058 | | 1.0 | 1.229 | | 2.0 | 1.142 |
  | 50 | 0.975 | | 2.0 | 0.660 | | 3.0 | 0.794 |
  | 30 | 0.792 | | 3.0 | 0.248 | | 4.0 | 0.380 |
  | 10 | 0.191 | | 4.0 | 0.243 | | | |

  Mild purification (JPEG 90, blur 0.5-1, downscale 1.5-2) leaves most of the
  protection intact; moderate-to-aggressive purification that any real image
  pipeline could apply without any attacker awareness of this tool (JPEG quality
  <=30, blur sigma >=2, downscale factor >=3) collapses `embedding_shift` to a
  fraction of its unpurified value. This is a single sample image, single PGD
  budget — re-run the script on your own image to see how much it varies; the
  qualitative conclusion (moderate purification defeats it) is the point, not
  these exact numbers.
- **It does not transfer to black-box commercial models.** There is no ensemble, no
  transferability testing, and no reason to expect a perturbation crafted against
  one open-weight CLIP variant to survive contact with an unrelated, likely
  differently-trained or differently-preprocessed production embedding model.

This repository is a research/portfolio artifact demonstrating and honestly
evaluating a specific, narrow attack — **it is not a real protection product**, and
should not be relied on to prevent scraping, style transfer, or embedding-based
misuse of an image in practice.
