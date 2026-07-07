import io as io_lib
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from immunize.attack import pgd_untargeted  # noqa: E402
from immunize.io import load_image, save_png  # noqa: E402
from immunize.metrics import embedding_shift, psnr, ssim  # noqa: E402
from immunize.purify import robustness_sweep  # noqa: E402
from immunize.surrogate import CLIPSurrogate  # noqa: E402


@st.cache_resource
def get_surrogate():
    return CLIPSurrogate()


def tensor_to_png_bytes(tensor) -> bytes:
    buffer = io_lib.BytesIO()
    save_png(tensor, buffer)
    return buffer.getvalue()


def plot_sweep(results: dict):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    baseline = results["baseline"]

    panels = [
        (axes[0], results["jpeg"], "JPEG quality", "o"),
        (axes[1], results["blur"], "Gaussian blur sigma", "^"),
        (axes[2], results["downscale"], "Downscale/upscale factor", "s"),
    ]
    for ax, series, xlabel, marker in panels:
        xs = [x for x, _ in series]
        ys = [y for _, y in series]
        ax.plot(xs, ys, marker=marker)
        ax.axhline(baseline, color="gray", linestyle="--", label="unpurified baseline")
        ax.set_xlabel(xlabel)
        ax.legend()

    axes[0].set_ylabel("embedding_shift surviving purification")
    fig.suptitle("Protection strength vs. purification budget")
    fig.tight_layout()
    return fig


st.set_page_config(page_title="CLIP-PGD Image Immunizer", layout="wide")
st.title("CLIP-PGD Image Immunizer")
st.caption(
    "White-box, single-surrogate (CLIP ViT-L/14) PGD attack on an image's embedding. "
    "Research/portfolio artifact — see README for the threat model."
)

uploaded = st.file_uploader("Upload an image", type=["png", "jpg", "jpeg"])

epsilon = st.slider("epsilon (x/255)", min_value=1, max_value=16, value=8)
alpha = st.slider("alpha (x/255)", min_value=1, max_value=8, value=2)
iters = st.slider("iterations", min_value=1, max_value=100, value=40)

if uploaded is not None:
    clean = load_image(uploaded)

    if st.button("Run protection"):
        with st.spinner("Loading CLIP surrogate and running PGD..."):
            surrogate = get_surrogate()
            adv = pgd_untargeted(clean, surrogate, epsilon=epsilon, alpha=alpha, iters=iters)
            shift = embedding_shift(surrogate, clean, adv).item()
            ssim_val = ssim(clean, adv.cpu()).item()
            psnr_val = psnr(clean, adv.cpu()).item()

        st.session_state["clean"] = clean
        st.session_state["adv"] = adv
        st.session_state["metrics"] = (shift, ssim_val, psnr_val)

    if "adv" in st.session_state:
        clean = st.session_state["clean"]
        adv = st.session_state["adv"]
        shift, ssim_val, psnr_val = st.session_state["metrics"]

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Original")
            st.image(clean.permute(1, 2, 0).numpy())
        with col2:
            st.subheader("Protected")
            st.image(adv.cpu().permute(1, 2, 0).numpy())

        m1, m2, m3 = st.columns(3)
        m1.metric("SSIM", f"{ssim_val:.4f}")
        m2.metric("PSNR (dB)", f"{psnr_val:.2f}")
        m3.metric("embedding_shift", f"{shift:.4f}")

        st.download_button(
            "Download protected PNG",
            data=tensor_to_png_bytes(adv),
            file_name="protected.png",
            mime="image/png",
        )

        st.divider()
        st.subheader("Purification robustness sweep")
        st.caption(
            "Runs JPEG recompression, Gaussian blur, and downscale/upscale at several "
            "budgets and measures how much embedding_shift survives each."
        )
        if st.button("Run purification sweep"):
            with st.spinner("Sweeping purifications..."):
                surrogate = get_surrogate()
                results = robustness_sweep(surrogate, clean, adv)
                fig = plot_sweep(results)
            st.pyplot(fig)
else:
    st.info("Upload an image to begin.")
