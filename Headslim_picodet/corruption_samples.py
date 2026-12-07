"""Sample images for every corruption level used in accuracy_analysis.py -- so the report can show
what "blur sigma 2" or "brightness x0.5" actually looks like.

Uses the SAME corruption functions and levels as accuracy_analysis.py, applied the same way: on the
320x480 letterboxed canvas the model sees.

    python corruption_samples.py --data dataset_eval.yaml --levels levels.json --out corruption_samples
    python corruption_samples.py --data dataset_eval.yaml --sweep     # also the breaking-point sweeps

Picks --n images (default 3) with a small, a medium and a large ball, so the effect on small balls is
visible. Each cell shows the full canvas plus a zoomed crop of the ball (in a corner with no ball); the ball
box is drawn green. Use --no-box for clean images.

Outputs (in --out):
  <family>.png         one grid per corruption: rows = images, columns = original + each level
  images/<family>/...  every single sample as its own image (img1_level.png ...), for slides
"""
import argparse
import os
import re

import cv2
import numpy as np

from accuracy_analysis import FAMILIES, build_corruptions, load_canvases, sweeps
from picodet_eval import load_ground_truth


def _slug(s):
    return re.sub(r"[^a-z0-9]+", "_", s.lower()).strip("_")


def pick_images(gts, canv, n, seed):
    """images whose largest ball (on the canvas) spans small -> large, deterministic."""
    cand = []
    for i, g in gts.items():
        if len(g) == 0:
            continue
        r = canv[i][1]
        sizes = [np.sqrt(max(b[2] - b[0], 1) * max(b[3] - b[1], 1)) * r for b in g]
        cand.append((max(sizes), i))
    cand.sort()
    if not cand:
        raise SystemExit("no image with a ball found")
    if len(cand) <= n:
        return [i for _, i in cand]
    qs = np.linspace(0.15, 0.85, n)                           # skip the extreme tails
    rng = np.random.default_rng(seed)
    out = []
    for q in qs:
        k = int(q * (len(cand) - 1))
        k = int(np.clip(k + rng.integers(-2, 3), 0, len(cand) - 1))
        while cand[k][1] in out and k + 1 < len(cand):
            k += 1
        out.append(cand[k][1])
    return out


def render(canvas, boxes, draw_box, crop=40):
    """canvas (RGB) with ball boxes and a zoomed crop of the largest ball, placed in the corner
    that covers no ball."""
    im = canvas.copy()
    H, W = im.shape[:2]
    if draw_box:
        for x1, y1, x2, y2 in boxes:
            cv2.rectangle(im, (int(x1) - 2, int(y1) - 2), (int(x2) + 2, int(y2) + 2), (0, 220, 0), 1)
    if len(boxes):
        x1, y1, x2, y2 = max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        half = max(crop / 2, max(x2 - x1, y2 - y1) * 0.9)
        a, b = int(max(cx - half, 0)), int(max(cy - half, 0))
        c, d = int(min(cx + half, W)), int(min(cy + half, H))
        patch = canvas[b:d, a:c]
        if patch.size:
            side = min(int(H * 0.45), 150)
            patch = cv2.resize(patch, (side, side), interpolation=cv2.INTER_NEAREST)
            corners = [(W - side - 2, 2), (2, 2), (W - side - 2, H - side - 2), (2, H - side - 2)]

            def covered(corner):
                px, py = corner
                return sum(1 for bx1, by1, bx2, by2 in boxes
                           if bx2 > px - 4 and bx1 < px + side + 4 and by2 > py - 4 and by1 < py + side + 4)
            px, py = min(corners, key=covered)
            im[py:py + side, px:px + side] = patch
            cv2.rectangle(im, (px - 1, py - 1), (px + side, py + side), (255, 255, 255), 1)
    return im


def grid(rows, col_titles, title):
    """rows: list of lists of RGB images (same size). Returns one RGB image with titles."""
    h, w = rows[0][0].shape[:2]
    pad, top, head = 6, 34, 22
    G = np.full((top + len(rows) * (h + head + pad), len(col_titles) * (w + pad) + pad, 3), 255, np.uint8)
    cv2.putText(G, title, (pad, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    for r, row in enumerate(rows):
        y = top + r * (h + head + pad)
        for c, img in enumerate(row):
            x = pad + c * (w + pad)
            cv2.putText(G, col_titles[c], (x, y + 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (40, 40, 40), 1, cv2.LINE_AA)
            G[y + head:y + head + h, x:x + w] = img
    return G


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="data yaml (same as accuracy_analysis.py)")
    ap.add_argument("--split", default="val")
    ap.add_argument("--levels", default=None, help="levels.json used for the report (default: built-in levels)")
    ap.add_argument("--sweep", action="store_true", help="also write the breaking-point sweep levels")
    ap.add_argument("--n", type=int, default=3, help="images per corruption")
    ap.add_argument("--images", nargs="*", default=None, help="pick these file names instead (basename match)")
    ap.add_argument("--imgsz", type=int, nargs=2, default=[320, 480])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-box", action="store_true", help="do not draw the ball box")
    ap.add_argument("--out", default="corruption_samples")
    a = ap.parse_args()

    images, gts, _ = load_ground_truth(a.data, a.split)
    canv = load_canvases(images, tuple(a.imgsz))
    if a.images:
        want = set(a.images)
        ids = [i for i, p in images.items() if os.path.basename(p) in want]
        if not ids:
            raise SystemExit("none of --images found in the split")
    else:
        ids = pick_images(gts, canv, a.n, a.seed)
    print("images:", [os.path.basename(images[i]) for i in ids])

    sets = [(title, levels) for title, levels in build_corruptions(a.levels).items()]
    if a.sweep:
        sets += [(f"Sweep - {title}", [(f"{v:g}", fn) for v, fn in lv]) for title, lv in sweeps()]

    os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    for title, levels in sets:
        fam = _slug(title)
        os.makedirs(os.path.join(a.out, "images", fam), exist_ok=True)
        rows = []
        for n, i in enumerate(ids, 1):
            canvas, r, _, (ch, cw) = canv[i]
            boxes = [(b[0] * r, b[1] * r, b[2] * r, b[3] * r) for b in gts[i]]
            row = []
            for lab, fn in [("original", None)] + list(levels):
                c = canvas.copy()
                if fn is not None:   # same call as accuracy_analysis.predict (same seed -> same noise)
                    c[:ch, :cw] = fn(np.ascontiguousarray(c[:ch, :cw]), int(i) % (2 ** 31))
                cell = render(c, boxes, not a.no_box)
                row.append(cell)
                cv2.imwrite(os.path.join(a.out, "images", fam, f"img{n}_{_slug(lab) or 'level'}.png"),
                            cv2.cvtColor(cell, cv2.COLOR_RGB2BGR))
            rows.append(row)
        cols = ["Original"] + [lab for lab, _ in levels]
        G = grid(rows, cols, title)
        cv2.imwrite(os.path.join(a.out, f"{fam}.png"), cv2.cvtColor(G, cv2.COLOR_RGB2BGR))
        print(f"wrote {a.out}/{fam}.png  ({len(ids)} images x {len(cols)} columns)")


if __name__ == "__main__":
    main()
