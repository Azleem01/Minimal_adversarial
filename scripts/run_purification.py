import argparse
import sys
from pathlib import Path

import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from immunize.attack import pgd_untargeted  # noqa: E402
from immunize.io import load_image, save_png  # noqa: E402
from immunize.purify import robustness_sweep  # noqa: E402
from immunize.surrogate import CLIPSurrogate  # noqa: E402


def plot_sweep(results: dict, out_path: Path) -> None:
    """Render all three purifiers' sweeps as one PNG: one subplot each, shared y-axis."""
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
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Protect an image and sweep purification budgets.")
    parser.add_argument("--input", required=True, help="Path to input image")
    parser.add_argument("--output", default="out", help="Output directory")
    parser.add_argument("--epsilon", type=float, default=8, help="PGD epsilon in x/255 units")
    parser.add_argument("--alpha", type=float, default=2, help="PGD step size in x/255 units")
    parser.add_argument("--iters", type=int, default=40, help="Number of PGD iterations")
    args = parser.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading surrogate (CLIP ViT-L/14)...")
    surrogate = CLIPSurrogate()

    print(f"Loading image: {args.input}")
    clean = load_image(args.input)

    print(f"Running PGD (epsilon={args.epsilon}, alpha={args.alpha}, iters={args.iters})...")
    adv = pgd_untargeted(clean, surrogate, epsilon=args.epsilon, alpha=args.alpha, iters=args.iters)

    save_png(adv, out_dir / "protected.png")
    print(f"Saved protected image to {out_dir / 'protected.png'}")

    print("Running purification robustness sweep...")
    results = robustness_sweep(surrogate, clean, adv)

    print(f"Unpurified embedding_shift: {results['baseline']:.4f}")
    print("JPEG sweep (quality, surviving shift):", results["jpeg"])
    print("Blur sweep (sigma, surviving shift):", results["blur"])
    print("Downscale sweep (factor, surviving shift):", results["downscale"])

    plot_path = out_dir / "purification_sweep.png"
    plot_sweep(results, plot_path)
    print(f"Saved plot to {plot_path}")


if __name__ == "__main__":
    main()
