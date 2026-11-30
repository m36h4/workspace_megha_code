"""How different is dataset B (e.g. the Roboflow generalization set) from dataset A (your own
test set)? Measures the same properties on both, on the 320x480 letterboxed canvas the model sees,
and gives a difference score per property.

    python compare_datasets.py --a dataset_eval.yaml --b gen_eval/gen_eval.yaml \
        --a-name "Our test set" --b-name "Roboflow" --out dataset_comparison

Properties
  per ball : size (px on the canvas), aspect ratio (w/h), position (x, y of the centre, 0..1)
  per image: balls per image, original short side (px), brightness, contrast, saturation,
             sharpness (Laplacian variance), noise (sigma)
Difference score = two-sample Kolmogorov-Smirnov statistic: 0 = same distribution, 1 = no overlap.
  < 0.1 similar  |  0.1-0.3 moderately different  |  > 0.3 very different
Outputs: comparison.md (table to paste), comparison.csv, comparison.png (overlaid histograms).
"""
import argparse
import os

import numpy as np
from scipy.stats import ks_2samp

from accuracy_analysis import load_canvases
from measure_conditions import stats
from picodet_eval import load_ground_truth

PROPS = [  # key, label, per, log-scale histogram
    ("ball_size", "Ball size (px on 320x480)", "ball", True),
    ("ball_aspect", "Ball box aspect (w/h)", "ball", False),
    ("ball_x", "Ball centre x (0-1)", "ball", False),
    ("ball_y", "Ball centre y (0-1)", "ball", False),
    ("balls_per_image", "Balls per image", "image", False),
    ("short_side", "Original image short side (px)", "image", True),
    ("brightness", "Brightness (0-255)", "image", False),
    ("contrast", "Contrast (0-255)", "image", False),
    ("saturation", "Saturation (0-255)", "image", False),
    ("sharpness", "Sharpness (Laplacian var.)", "image", True),
    ("noise", "Noise sigma", "image", False),
]


def measure(data, split, imgsz):
    images, gts, _ = load_ground_truth(data, split)
    canv = load_canvases(images, imgsz)
    out = {k: [] for k, *_ in PROPS}
    for i, g in gts.items():
        canvas, r, (h, w), (ch, cw) = canv[i]
        s = stats(np.ascontiguousarray(canvas[:ch, :cw]))
        for k in ("brightness", "contrast", "saturation", "sharpness", "noise"):
            out[k].append(s[k])
        out["balls_per_image"].append(len(g))
        out["short_side"].append(min(h, w))
        for x1, y1, x2, y2, *_ in g:
            bw, bh = max(x2 - x1, 1e-6), max(y2 - y1, 1e-6)
            out["ball_size"].append(np.sqrt(bw * bh) * r)
            out["ball_aspect"].append(bw / bh)
            out["ball_x"].append((x1 + x2) / 2 / w)
            out["ball_y"].append((y1 + y2) / 2 / h)
    return {k: np.array(v, float) for k, v in out.items()}, len(images)


def verdict(d):
    return "similar" if d < 0.1 else ("moderately different" if d < 0.3 else "very different")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--a", required=True, help="data yaml of the reference set (your test set)")
    ap.add_argument("--b", required=True, help="data yaml of the set to compare")
    ap.add_argument("--a-split", default="val")
    ap.add_argument("--b-split", default="val")
    ap.add_argument("--a-name", default="A")
    ap.add_argument("--b-name", default="B")
    ap.add_argument("--imgsz", type=int, nargs=2, default=[320, 480])
    ap.add_argument("--out", default="dataset_comparison")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    A, na = measure(a.a, a.a_split, tuple(a.imgsz))
    B, nb = measure(a.b, a.b_split, tuple(a.imgsz))
    q = lambda x: " / ".join(f"{np.percentile(x, p):.3g}" for p in (5, 50, 95)) if len(x) else "-"
    rows = []
    for k, label, per, _ in PROPS:
        d = ks_2samp(A[k], B[k]).statistic if len(A[k]) and len(B[k]) else float("nan")
        rows.append([label, q(A[k]), q(B[k]), f"{d:.2f}", verdict(d)])
    small = lambda X: 100 * np.mean(X["ball_size"] < 16) if len(X["ball_size"]) else 0
    header = ["Property", f"{a.a_name} (p5 / median / p95)", f"{a.b_name} (p5 / median / p95)",
              "Difference (0-1)", "Verdict"]
    md = [f"# Dataset comparison: {a.a_name} vs {a.b_name}\n",
          f"{a.a_name}: {na} images, {len(A['ball_size'])} balls. {a.b_name}: {nb} images, {len(B['ball_size'])} balls. "
          f"Balls under 16 px: {small(A):.0f}% vs {small(B):.0f}%.\n",
          "Difference = Kolmogorov-Smirnov statistic (0 = same distribution, 1 = no overlap; "
          "<0.1 similar, 0.1-0.3 moderately different, >0.3 very different).\n",
          "| " + " | ".join(header) + " |", "|" + "|".join(["---"] * len(header)) + "|"]
    md += ["| " + " | ".join(r) + " |" for r in rows]
    with open(os.path.join(a.out, "comparison.md"), "w") as f:
        f.write("\n".join(md) + "\n")
    import csv
    with open(os.path.join(a.out, "comparison.csv"), "w", newline="") as f:
        csv.writer(f).writerows([header] + rows)
    _plot(a.out, A, B, a.a_name, a.b_name)
    print("\n".join(md))
    print(f"\nwrote {a.out}/comparison.md, comparison.csv, comparison.png")


def _plot(out, A, B, na, nb):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 4, figsize=(16, 10))
    for ax, (k, label, _, logx) in zip(axes.ravel(), PROPS):
        both = np.concatenate([A[k], B[k]])
        if not len(both):
            ax.axis("off"); continue
        if logx and both.min() > 0:
            bins = np.logspace(np.log10(both.min()), np.log10(both.max() + 1e-9), 30); ax.set_xscale("log")
        else:
            bins = np.linspace(both.min(), both.max() + 1e-9, 30)
        ax.hist(A[k], bins=bins, density=True, alpha=0.55, color="#7F7F7F", label=na)
        ax.hist(B[k], bins=bins, density=True, alpha=0.55, color="#C55A11", label=nb)
        ax.set_title(label, fontsize=9); ax.tick_params(labelsize=7)
    axes.ravel()[0].legend(fontsize=8)
    for ax in axes.ravel()[len(PROPS):]:
        ax.axis("off")
    fig.tight_layout(); fig.savefig(os.path.join(out, "comparison.png"), dpi=120); plt.close(fig)


if __name__ == "__main__":
    main()
