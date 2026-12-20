"""Detailed accuracy analysis of ONNX ball detectors on the eval set, with extended augmentations.

For each model it reports where and why balls are missed and where false positives appear,
on the clean eval set and under augmented versions of it (geometry, occlusion, camera,
weather, scene content, Nikon-like conditions). It does not rank or select models.

    python detailed_accuracy_analysis.py --data dataset_eval.yaml \
        --model "Exp-2.1.1=ONNX/picodet_exp2_1_1.onnx:picodet" \
        --model "Exp-2.15=ONNX/nanodet_exp2_15.onnx:nanodetplus" \
        --out detailed_analysis

    --quick            3 levels per augmentation (mild / medium / severe) instead of all
    --groups G [G ..]  run only some augmentation groups, e.g. --groups geometry occlusion
    --extra-data NAME=YAML[:SPLIT]   also evaluate the models (clean) on another labelled set
    --list-conditions  print every augmentation and level, then exit

--model NAME=PATH:PREPROC  PREPROC is picodet | nanodetplus | nanodetplus_bgr (same as accuracy_analysis.py)

Metrics (IoU=0.4, the same greedy matching and recall@FPPI interpolation as picodet_eval.py):
  * Operating threshold of each model = its clean recall@FPPI=0.05 threshold (one threshold, as deployed).
  * Every augmentation is scored at that fixed threshold (recall, FP/image) AND with the threshold
    re-tuned to FPPI=0.05 on the augmented set (best reachable recall), plus the re-tuned threshold.
  * 95% confidence intervals: Wilson interval for recall at the fixed threshold, image bootstrap for
    recall@FPPI on the clean set.
  * Geometric augmentations move the labels with the image. Balls cut by the image border keep a
    label only if >= 50% is still visible; less visible ones become "ignore" regions (a detection
    there is neither TP nor FP).
  * Pasted balls (multi-ball / small-ball augmentations) are labelled and also reported separately.
  * Photometric augmentations are applied to the image region of the 320x480 canvas, so their
    strength is the same for every source resolution. Every random augmentation is seeded per
    image, so all models see exactly the same augmented images.

Outputs in --out: summary.md, CSV per table, charts (PNG), aug_samples/ (what every augmentation
looks like), galleries/ (missed balls and false positives per model). Finished predictions are
cached in --out/cache, so a stopped run resumes.
"""
import argparse
import contextlib
import io
import json
import math
import os
import zlib
from collections import OrderedDict, defaultdict

import cv2
import numpy as np

from accuracy_analysis import (DEFAULT_SPORTS, FAMILIES, SIZE_BINS, EDGE_PX, OnnxModel, PredictionCache,
                               load_images, make_canvases, md_table, predict, sport_of, size_bin, write_csv,
                               _slug)
from picodet_eval import iou_matrix, load_ground_truth, recall_at_fppi
import accuracy_analysis as _aa
from picodet_eval_onnx import decode_onnx_output as _decode_ref

IOU = 0.4
FPPI = 0.05
FROC_POINTS = (0.01, 0.02, 0.05, 0.1, 0.2, 0.5)
LOC_IOUS = (0.3, 0.4, 0.5, 0.6, 0.7)

# Measured differences between the Nikon dataset and our eval set (median ball size 12.2 vs 27.5 px,
# saturation 49.5 vs 96.7, brightness 115 vs 106, Laplacian sharpness 1790 vs 1340).
NIKON_LIKE = {"scale": 12.2 / 27.5, "saturation": 49.5 / 96.7, "brightness": 115 / 106, "sharpen": 0.3}


NMS_TOPK = 2000


def _fast_decode(raw, conf_thres, nms_iou, max_det):
    """Same result as picodet_eval_onnx.decode_onnx_output for the top-scoring detections: NMS runs on the
    NMS_TOPK best candidates only and stops once max_det boxes are kept (single class). With hundreds of
    anchors above the 0.001 floor this is many times faster; detections far below any operating point
    may differ."""
    if raw.shape[1] != 5 or not NMS_TOPK:
        return _decode_ref(raw, conf_thres, nms_iou, max_det)
    s = raw[:, 4]
    idx = np.where(s >= conf_thres)[0]
    if not len(idx):
        return np.zeros((0, 6), np.float32)
    idx = idx[np.argsort(-s[idx], kind="stable")][:NMS_TOPK]
    b, sc = raw[idx, :4], s[idx]
    area = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    order, keep = np.arange(len(idx)), []
    while len(order) and len(keep) < max_det:
        i = order[0]
        keep.append(i)
        o = order[1:]
        tl = np.maximum(b[i, :2], b[o, :2])
        br = np.minimum(b[i, 2:], b[o, 2:])
        inter = np.prod(np.clip(br - tl, 0, None), 1)
        order = o[inter / (area[i] + area[o] - inter + 1e-10) < nms_iou]
    k = np.array(keep, int)
    return np.concatenate([b[k], sc[k, None], np.zeros((len(k), 1))], 1).astype(np.float32)


_aa.decode_onnx_output = _fast_decode


# ====================================================================== photometric augmentations
# fn(region_rgb_uint8, rng, value) -> region; applied to the image region of the canvas
def _lut(im, table):
    return cv2.LUT(im, np.clip(table, 0, 255).astype(np.uint8))


def p_family(key):
    fn = FAMILIES[key][1]
    return lambda im, rng, v: fn(im, int(rng.integers(2 ** 31)), v)


def p_defocus(im, rng, r):
    k = 2 * int(r) + 1
    ker = np.zeros((k, k), np.float32)
    cv2.circle(ker, (int(r), int(r)), int(r), 1.0, -1, lineType=cv2.LINE_AA)
    return cv2.filter2D(im, -1, ker / ker.sum())


def p_jpeg(im, rng, q):
    ok, buf = cv2.imencode(".jpg", np.ascontiguousarray(im[:, :, ::-1]), [cv2.IMWRITE_JPEG_QUALITY, int(q)])
    return np.ascontiguousarray(cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1])


def p_sharpen(im, rng, a):
    return cv2.addWeighted(im, 1 + a, cv2.GaussianBlur(im, (0, 0), 1.0), -a, 0)


def p_resolution(im, rng, f):
    h, w = im.shape[:2]
    small = cv2.resize(im, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
    return cv2.resize(small, (w, h), interpolation=cv2.INTER_LINEAR)


def p_gamma(im, rng, g):
    return _lut(im, 255.0 * (np.arange(256) / 255.0) ** g)


def p_white_balance(im, rng, t):          # t > 0 warmer (more red, less blue), t < 0 cooler
    out = im.astype(np.float32) * np.array([1 + t, 1.0, 1 - t], np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def p_vignette(im, rng, s):
    h, w = im.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    r2 = ((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2
    m = (1 - s * np.clip(r2 / 2, 0, 1)).astype(np.float32)
    return np.clip(im.astype(np.float32) * m[..., None], 0, 255).astype(np.uint8)


def p_low_light(im, rng, v):              # dark + sensor noise together, as in real low light
    f, n = v
    out = im.astype(np.float32) * f + rng.normal(0, n, im.shape)
    return np.clip(out, 0, 255).astype(np.uint8)


def _smooth_field(rng, h, w, cell=24):
    f = rng.random((h // cell + 2, w // cell + 2)).astype(np.float32)
    return cv2.resize(f, (w, h), interpolation=cv2.INTER_CUBIC)


def p_fog(im, rng, t):
    h, w = im.shape[:2]
    a = (t * (0.85 + 0.15 * _smooth_field(rng, h, w, 120)))[..., None]
    return np.clip(im.astype(np.float32) * (1 - a) + 210.0 * a, 0, 255).astype(np.uint8)


def p_rain(im, rng, density):
    h, w = im.shape[:2]
    layer = np.zeros((h, w), np.uint8)
    for _ in range(int(density * h * w / 900)):
        x, y = int(rng.integers(w)), int(rng.integers(h))
        L = int(rng.integers(8, 20))
        ang = np.deg2rad(rng.uniform(70, 80))
        cv2.line(layer, (x, y), (int(x + L * np.cos(ang)), int(y + L * np.sin(ang))), 255, 1, cv2.LINE_AA)
    a = (cv2.GaussianBlur(layer, (0, 0), 0.6).astype(np.float32) / 255.0 * 0.55)[..., None]
    out = im.astype(np.float32) * 0.92 * (1 - a) + 215.0 * a
    return np.clip(out, 0, 255).astype(np.uint8)


def p_shadow(im, rng, dark):              # a hard-edged shadow (stand, player, building) over part of the field
    h, w = im.shape[:2]
    pts = np.array([[rng.uniform(-0.2, 0.6) * w, -1], [rng.uniform(0.4, 1.2) * w, -1],
                    [rng.uniform(0.4, 1.2) * w, rng.uniform(0.3, 0.8) * h],
                    [rng.uniform(-0.2, 0.6) * w, rng.uniform(0.3, 0.8) * h]], np.int32)
    if rng.random() < 0.5:                 # shadow from the bottom instead
        pts[:, 1] = h - pts[:, 1]
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [pts], 255)
    m = cv2.GaussianBlur(m, (0, 0), 2.0).astype(np.float32) / 255.0
    return np.clip(im.astype(np.float32) * (1 - (1 - dark) * m)[..., None], 0, 255).astype(np.uint8)


def p_glare(im, rng, s):                  # sun / floodlight glare
    h, w = im.shape[:2]
    cx, cy = rng.uniform(0, w), rng.uniform(0, h * 0.6)
    sig = rng.uniform(0.15, 0.3) * min(h, w)
    yy, xx = np.ogrid[:h, :w]
    g = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * sig ** 2)).astype(np.float32)
    return np.clip(im.astype(np.float32) + 255.0 * s * g[..., None], 0, 255).astype(np.uint8)


def p_chain(*steps):
    def fn(im, rng, _):
        for f, v in steps:
            im = f(im, rng, v)
        return im
    return fn


# ====================================================================== geometric / content augmentations
# fn(img, gt(N,5), rng, ctx, value) -> (img, gt, ignore(M,4), pasted(N,) bool); same output size as input
E4 = np.zeros((0, 4), np.float32)


def _ret(img, gt, ign=None, pasted=None):
    gt = np.asarray(gt, np.float32).reshape(-1, 5)
    return (img, gt, E4 if ign is None else np.asarray(ign, np.float32).reshape(-1, 4),
            np.zeros(len(gt), bool) if pasted is None else pasted)


def _fill(img):
    return tuple(float(c) for c in img.reshape(-1, 3).mean(0))


def _clip_boxes(gt, h, w, pasted=None):
    """clip to the image; >= 50% visible stays a label, 0-50% visible becomes an ignore region"""
    if not len(gt):
        return gt, E4, (np.zeros(0, bool) if pasted is None else pasted)
    area = (gt[:, 2] - gt[:, 0]) * (gt[:, 3] - gt[:, 1])
    c = gt.copy()
    c[:, [0, 2]] = c[:, [0, 2]].clip(0, w)
    c[:, [1, 3]] = c[:, [1, 3]].clip(0, h)
    vis = np.clip(c[:, 2] - c[:, 0], 0, None) * np.clip(c[:, 3] - c[:, 1], 0, None) / np.maximum(area, 1e-6)
    keep, ign = vis >= 0.5, (vis > 0) & (vis < 0.5)
    p = np.zeros(len(gt), bool) if pasted is None else pasted
    return c[keep], c[ign, :4], p[keep]


def g_hflip(img, gt, rng, ctx, _):
    w = img.shape[1]
    g = gt.copy()
    g[:, 0], g[:, 2] = w - gt[:, 2], w - gt[:, 0]
    return _ret(np.ascontiguousarray(img[:, ::-1]), g)


def g_zoom_out(img, gt, rng, ctx, z):
    """whole scene shrunk by z (balls get smaller, as from a wider / farther camera), random position"""
    h, w = img.shape[:2]
    nh, nw = max(1, round(h * z)), max(1, round(w * z))
    out = np.empty_like(img)
    out[:] = np.array(_fill(img), np.float32).astype(np.uint8)
    x0, y0 = int(rng.integers(0, w - nw + 1)), int(rng.integers(0, h - nh + 1))
    out[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    g = gt.copy()
    g[:, :4] = gt[:, :4] * np.array([nw / w, nh / h, nw / w, nh / h]) + np.array([x0, y0, x0, y0])
    return _ret(out, g)


def g_mosaic(img, gt, rng, ctx, n):
    """n x n grid of different eval images: smaller balls, several balls and sports in one frame"""
    h, w = img.shape[:2]
    ch, cw = h // n, w // n
    others = [i for i in ctx["ids"] if i != ctx["id"]]
    src = [ctx["id"]] + list(rng.choice(others, n * n - 1, replace=len(others) < n * n - 1))
    order = rng.permutation(n * n)
    out = np.empty_like(img)
    out[:] = np.array(_fill(img), np.float32).astype(np.uint8)
    boxes = []
    for cell, sid in zip(order, src):
        sim, sg = ctx["imgs"][sid], ctx["gts"][sid]
        sh, sw = sim.shape[:2]
        r = min(ch / sh, cw / sw)
        rh, rw = max(1, round(sh * r)), max(1, round(sw * r))
        y0 = (cell // n) * ch + (ch - rh) // 2
        x0 = (cell % n) * cw + (cw - rw) // 2
        out[y0:y0 + rh, x0:x0 + rw] = cv2.resize(sim, (rw, rh), interpolation=cv2.INTER_AREA)
        if len(sg):
            b = sg.copy()
            b[:, :4] = sg[:, :4] * r + np.array([x0, y0, x0, y0])
            boxes.append(b)
    return _ret(out, np.concatenate(boxes) if boxes else np.zeros((0, 5), np.float32))


def g_edge(img, gt, rng, ctx, f):
    """shift the image so one ball sits at the nearest border with fraction f still visible"""
    if not len(gt):
        return _ret(img, gt)
    h, w = img.shape[:2]
    k = int(rng.integers(len(gt)))
    x1, y1, x2, y2 = gt[k, :4]
    bw, bh = x2 - x1, y2 - y1
    shifts = [(-(1 - f) * bw - x1, 0), (w + (1 - f) * bw - x2, 0), (0, -(1 - f) * bh - y1), (0, h + (1 - f) * bh - y2)]
    dx, dy = min(shifts, key=lambda s: abs(s[0]) + abs(s[1]))
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    out = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=_fill(img))
    g = gt.copy()
    g[:, :4] += np.array([dx, dy, dx, dy], np.float32)
    g, ign, p = _clip_boxes(g, h, w)
    return _ret(out, g, ign, p)


def g_rotate(img, gt, rng, ctx, deg):
    """camera tilt; ball labels move with their centre (a ball is round, so its box size is unchanged)"""
    h, w = img.shape[:2]
    ang = deg * (1 if rng.random() < 0.5 else -1)
    m = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    out = cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    g = gt.copy()
    if len(g):
        c = np.stack([(g[:, 0] + g[:, 2]) / 2, (g[:, 1] + g[:, 3]) / 2, np.ones(len(g))], 1) @ m.T
        hw, hh = (g[:, 2] - g[:, 0]) / 2, (g[:, 3] - g[:, 1]) / 2
        g[:, :4] = np.stack([c[:, 0] - hw, c[:, 1] - hh, c[:, 0] + hw, c[:, 1] + hh], 1)
    g, ign, p = _clip_boxes(g, h, w)
    return _ret(out, g, ign, p)


def _free_spot(rng, h, w, bh, bw, avoid, tries=30):
    for _ in range(tries):
        x, y = rng.uniform(0, max(1, w - bw)), rng.uniform(0, max(1, h - bh))
        b = np.array([[x, y, x + bw, y + bh]], np.float32)
        if not len(avoid) or iou_matrix(b, np.asarray(avoid, np.float32)[:, :4]).max() == 0:
            return x, y
    return None


def g_occlude(img, gt, rng, ctx, f):
    """cover fraction f of every ball from a random side with a patch of the same scene (player, line, etc.)"""
    out = img.copy()
    h, w = img.shape[:2]
    for b in gt:
        x1, y1, x2, y2 = [int(round(v)) for v in b[:4]]
        bw, bh = x2 - x1, y2 - y1
        if bw < 3 or bh < 3:
            continue
        side = int(rng.integers(4))
        if side == 0:
            r = (x1, y1, x1 + max(1, round(bw * f)), y2)
        elif side == 1:
            r = (x2 - max(1, round(bw * f)), y1, x2, y2)
        elif side == 2:
            r = (x1, y1, x2, y1 + max(1, round(bh * f)))
        else:
            r = (x1, y2 - max(1, round(bh * f)), x2, y2)
        rx1, ry1, rx2, ry2 = max(0, r[0]), max(0, r[1]), min(w, r[2]), min(h, r[3])
        ph, pw = ry2 - ry1, rx2 - rx1
        if ph <= 0 or pw <= 0:
            continue
        spot = _free_spot(rng, h, w, ph, pw, gt)
        if spot is None:
            out[ry1:ry2, rx1:rx2] = np.array(_fill(img), np.float32).astype(np.uint8)
        else:
            sx, sy = int(spot[0]), int(spot[1])
            out[ry1:ry2, rx1:rx2] = img[sy:sy + ph, sx:sx + pw]
    return _ret(out, gt)


def _soft_disc(s):
    big = np.zeros((4 * s, 4 * s), np.uint8)
    cv2.ellipse(big, (2 * s, 2 * s), (2 * s - 2, 2 * s - 2), 0, 0, 360, 255, -1, cv2.LINE_AA)
    return cv2.resize(big, (s, s), interpolation=cv2.INTER_AREA).astype(np.float32)[..., None] / 255.0


def g_paste_balls(img, gt, rng, ctx, v):
    """paste real ball crops from other eval images (labelled): v = (count, size on canvas px or None)"""
    count, size = v
    bank = ctx["bank"]
    if not bank:
        return _ret(img, gt)
    out, h, w, ratio = img.copy(), img.shape[0], img.shape[1], ctx["ratio"]
    boxes, pasted = [gt], [np.zeros(len(gt), bool)]
    for _ in range(count):
        crop, csize = bank[int(rng.integers(len(bank)))]
        s = max(2, int(round((size if size else csize) / ratio)))
        if s >= min(h, w) // 2:
            continue
        spot = _free_spot(rng, h, w, s * 1.5, s * 1.5, np.concatenate(boxes))
        if spot is None:
            continue
        x, y = int(spot[0] + s * 0.25), int(spot[1] + s * 0.25)
        if x + s > w or y + s > h:
            continue
        patch = cv2.resize(crop, (s, s), interpolation=cv2.INTER_AREA if s < crop.shape[0] else cv2.INTER_LINEAR)
        a = _soft_disc(s)
        out[y:y + s, x:x + s] = (patch * a + out[y:y + s, x:x + s] * (1 - a)).astype(np.uint8)
        boxes.append(np.array([[x, y, x + s, y + s, 0]], np.float32))
        pasted.append(np.ones(1, bool))
    return _ret(out, np.concatenate(boxes), None, np.concatenate(pasted))


DISC_COLOURS = [(224, 172, 140), (150, 105, 80), (60, 40, 30), (200, 60, 50), (40, 40, 40), (70, 100, 190)]   # skin, hair, red, black, blue: round but not ball-coloured


def g_distractors(img, gt, rng, ctx, count):
    """unlabelled round objects (heads, lights, logos, cones seen from above): a false-positive stress test"""
    out, h, w, ratio = img.copy(), img.shape[0], img.shape[1], ctx["ratio"]
    avoid = list(gt[:, :4]) if len(gt) else []
    for _ in range(count):
        s = max(3, int(round(rng.uniform(10, 40) / ratio)))
        if s >= min(h, w) // 2:
            continue
        spot = _free_spot(rng, h, w, s, s, np.array(avoid, np.float32).reshape(-1, 4))
        if spot is None:
            continue
        x, y = int(spot[0]), int(spot[1])
        if x + s > w or y + s > h:
            continue
        col = np.array(DISC_COLOURS[int(rng.integers(len(DISC_COLOURS)))], np.float32)
        yy, xx = np.mgrid[:s, :s].astype(np.float32)
        shade = 1.15 - 0.35 * np.hypot(xx - s * 0.35, yy - s * 0.35) / s
        disc = np.clip(col * shade[..., None], 0, 255)
        a = _soft_disc(s)
        out[y:y + s, x:x + s] = (disc * a + out[y:y + s, x:x + s] * (1 - a)).astype(np.uint8)
        avoid.append([x, y, x + s, y + s])
    return _ret(out, gt)


# ====================================================================== condition list
class Cond:
    def __init__(self, group, family, level, geo=None, pix=None, in_mean=True, note=""):
        self.group, self.family, self.level, self.geo, self.pix = group, family, str(level), geo, pix
        self.in_mean, self.note = in_mean, note
        self.id = f"{group} | {family} | {level}"
        self.seed = zlib.crc32(self.id.encode()) & 0x7FFFFFFF


def _levels(vals, quick):
    if not quick or len(vals) <= 3:
        return vals
    return [vals[0], vals[len(vals) // 2], vals[-1]]


def build_conditions(quick=False, groups=None):
    P, G = [], []          # (group, family, fn, levels, label fn, in_mean, note)
    P += [("blur_noise", "Gaussian blur (sigma px)", p_family("gaussian_blur"), [0.5, 1, 1.5, 2, 3]),
          ("blur_noise", "Motion blur (length px)", p_family("motion_blur"), [5, 9, 13, 17, 23]),
          ("blur_noise", "Defocus blur (radius px)", p_defocus, [1, 2, 3, 4, 5]),
          ("blur_noise", "Gaussian noise (std)", p_family("noise"), [5, 10, 15, 20, 30])]
    P += [("light_colour", "Darker (x)", p_family("brightness"), [0.8, 0.6, 0.5, 0.4, 0.3]),
          ("light_colour", "Brighter (x)", p_family("brightness"), [1.25, 1.5, 1.75, 2.0, 2.5]),
          ("light_colour", "Lower contrast (x)", p_family("contrast"), [0.75, 0.6, 0.5, 0.4, 0.3]),
          ("light_colour", "Higher contrast (x)", p_family("contrast"), [1.25, 1.5, 2.0, 2.5, 3.0]),
          ("light_colour", "Gamma", p_gamma, [0.5, 0.7, 1.4, 2.0]),
          ("light_colour", "Hue shift (deg)", p_family("hue"), [10, 20, 30, 45, 60]),
          ("light_colour", "Less saturated (x)", p_family("saturation"), [0.75, 0.5, 0.25, 0.1, 0.0]),
          ("light_colour", "More saturated (x)", p_family("saturation"), [1.25, 1.5, 2.0, 2.5, 3.0]),
          ("light_colour", "White balance warm", p_white_balance, [0.1, 0.2, 0.3, 0.4]),
          ("light_colour", "White balance cool", lambda im, r, t: p_white_balance(im, r, -t), [0.1, 0.2, 0.3, 0.4]),
          ("light_colour", "Low light (brightness x, noise std)", p_low_light, [(0.6, 6), (0.45, 10), (0.3, 14), (0.2, 18)])]
    P += [("camera", "JPEG compression (quality)", p_jpeg, [70, 50, 30, 20, 10]),
          ("camera", "Sharpening (amount)", p_sharpen, [0.5, 1.0, 1.5, 2.0, 3.0]),
          ("camera", "Resolution loss (scale)", p_resolution, [0.75, 0.5, 0.35, 0.25]),
          ("camera", "Vignetting (strength)", p_vignette, [0.3, 0.5, 0.7])]
    P += [("weather", "Fog / haze (strength)", p_fog, [0.15, 0.3, 0.45, 0.6]),
          ("weather", "Rain streaks (density)", p_rain, [1, 2, 3, 4]),
          ("weather", "Hard shadow (light kept)", p_shadow, [0.7, 0.55, 0.4]),
          ("weather", "Sun / floodlight glare (strength)", p_glare, [0.4, 0.7, 1.0])]
    G += [("geometry", "Zoom out (scene scale)", g_zoom_out, [0.75, 0.6, 0.5, 0.4, 0.3], True, ""),
          ("geometry", "Mosaic (n x n images)", g_mosaic, [2, 3], True, "image count unchanged, balls per image x n^2"),
          ("geometry", "Ball at image edge (visible fraction)", g_edge, [1.0, 0.8, 0.6], True, "one ball per image moved to the nearest border"),
          ("geometry", "Rotation (deg)", g_rotate, [5, 10, 15], True, ""),
          ("geometry", "Horizontal flip", g_hflip, [1], True, "recall should not change; see flip consistency"),
          ("occlusion", "Ball occluded (fraction covered)", g_occlude, [0.25, 0.4, 0.5, 0.6, 0.75], True, ""),
          ("scene", "Extra balls pasted (count)", g_paste_balls, [(1, None), (2, None), (4, None)], True, "native ball sizes"),
          ("scene", "Small ball pasted (canvas px)", g_paste_balls, [(2, 24), (2, 16), (2, 12), (2, 10), (2, 8)], True, "2 balls per image"),
          ("scene", "Ball-like distractors (count)", g_distractors, [1, 3, 6], False, "false-positive test; not in the mean")]
    out = []
    for group, fam, fn, vals in P:
        for v in _levels(vals, quick):
            lab = f"{v[0]:g}x / {v[1]:g}" if isinstance(v, tuple) else f"{v:g}"
            out.append(Cond(group, fam, lab, pix=(lambda im, rng, fn=fn, v=v: fn(im, rng, v))))
    for group, fam, fn, vals, in_mean, note in G:
        for v in _levels(vals, quick):
            lab = (f"{v[0]}" if v[1] is None else f"{v[1]} px") if isinstance(v, tuple) else f"{v:g}"
            out.append(Cond(group, fam, lab, geo=(lambda im, g, r, c, fn=fn, v=v: fn(im, g, r, c, v)), in_mean=in_mean, note=note))
    nk = NIKON_LIKE
    tone = p_chain((p_family("saturation"), nk["saturation"]), (p_family("brightness"), nk["brightness"]), (p_sharpen, nk["sharpen"]))
    size = lambda im, g, r, c: g_zoom_out(im, g, r, c, nk["scale"])
    out += [Cond("nikon_like", "Nikon-like conditions", "ball size", geo=size,
                 note=f"scene scale {nk['scale']:.2f} (median ball 27.5 -> 12.2 px)"),
            Cond("nikon_like", "Nikon-like conditions", "colour / tone", pix=lambda im, r: tone(im, r, None),
                 note=f"saturation x{nk['saturation']:.2f}, brightness x{nk['brightness']:.2f}, sharpen {nk['sharpen']}"),
            Cond("nikon_like", "Nikon-like conditions", "size + colour / tone", geo=size, pix=lambda im, r: tone(im, r, None))]
    if groups:
        out = [c for c in out if c.group in groups]
    return out


GROUP_TITLES = OrderedDict([("blur_noise", "Blur and noise"), ("light_colour", "Light and colour"),
                            ("camera", "Camera processing"), ("weather", "Weather and lighting"),
                            ("geometry", "Geometry"), ("occlusion", "Occlusion"), ("scene", "Scene content"),
                            ("nikon_like", "Nikon-like")])


# ====================================================================== evaluation
def _greedy(d, g, iou_thr):
    """same rule as picodet_eval.greedy_match, also returning the matched GT index and the IoU matrix"""
    dg = np.full(len(d), -1, int)
    if not len(d) or not len(g):
        return dg, np.zeros((len(d), len(g)), np.float32)
    iou = iou_matrix(d[:, :4], g[:, :4])
    iou[d[:, 5][:, None] != g[:, 4][None, :]] = 0
    matched = np.zeros(len(g), bool)
    for k in np.where(iou.max(1) >= iou_thr)[0]:         # rows below the IoU limit can never match
        cand = np.where(~matched)[0]
        if not len(cand):
            break
        b = cand[np.argmax(iou[k, cand])]
        if iou[k, b] >= iou_thr:
            matched[b] = True
            dg[k] = b
    return dg, iou


def _ioa(a, b):
    tl = np.maximum(a[:, None, :2], b[None, :, :2])
    br = np.minimum(a[:, None, 2:4], b[None, :, 2:4])
    inter = np.prod(np.clip(br - tl, 0, None), 2)
    return inter / np.maximum(np.prod(a[:, 2:4] - a[:, :2], 1)[:, None], 1e-6)


class Ev:
    """All detections of one model on one image set, matched once. Any threshold is then a mask."""

    def __init__(self, preds, gts, ids, ignores=None, pasted=None, iou_thr=IOU):
        S, IM, TP, FP, BIOU, GS, GI, GP, GIOU = [], [], [], [], [], [], [], [], []
        self.ids, self.n_img = list(ids), len(ids)
        self.gt_count = np.array([len(gts[i]) for i in ids], int)
        self.dets = {}
        for k, i in enumerate(ids):
            d = preds.get(i, np.zeros((0, 6), np.float32))
            d = d[np.argsort(-d[:, 4])] if len(d) else np.zeros((0, 6), np.float32)
            g = gts[i]
            dg, iou = _greedy(d, g, iou_thr)
            tp = dg >= 0
            fp = ~tp
            ign = ignores.get(i) if ignores else None
            if ign is not None and len(ign) and fp.any():
                f = np.where(fp)[0]
                fp[f[_ioa(d[f, :4], ign).max(1) >= 0.5]] = False
            gs = np.full(len(g), -1.0, np.float32)
            gs[dg[tp]] = d[tp, 4]
            self.dets[i] = (d, dg, iou)
            S.append(d[:, 4]); IM.append(np.full(len(d), k)); TP.append(tp); FP.append(fp)
            BIOU.append(iou.max(1) if iou.size else np.zeros(len(d), np.float32))
            GS.append(gs); GI.append(np.full(len(g), k))
            GP.append(pasted[i] if pasted and i in pasted else np.zeros(len(g), bool))
        cat = lambda x, t: np.concatenate(x).astype(t) if x else np.zeros(0, t)
        self.score, self.img, self.tp, self.fp = cat(S, np.float32), cat(IM, int), cat(TP, bool), cat(FP, bool)
        self.det_best_iou = cat(BIOU, np.float32)
        self.gt_score, self.gt_img, self.gt_pasted = cat(GS, np.float32), cat(GI, int), cat(GP, bool)
        order = np.argsort(-self.score, kind="stable")          # same order as recall_at_fppi
        self.o_score, self.o_tp, self.o_fp, self.o_img = self.score[order], self.tp[order], self.fp[order], self.img[order]

    def recall_at_fppi(self, target=FPPI, w=None):
        """picodet_eval.recall_at_fppi (same interpolation); w = per-image weights for the bootstrap"""
        n = len(self.o_score)
        if n == 0:
            return 0.0, 1.0
        if w is None:
            cfp = np.cumsum(self.o_fp) / self.n_img
            ctp = np.cumsum(self.o_tp) / (self.gt_count.sum() + 1e-10)
        else:
            wd = w[self.o_img]
            cfp = np.cumsum(wd * self.o_fp) / w.sum()
            ctp = np.cumsum(wd * self.o_tp) / ((w * self.gt_count).sum() + 1e-10)
        j = int(np.searchsorted(cfp, target))
        if j == 0:
            return float(ctp[0]), float(self.o_score[0])
        if j >= n:
            return float(ctp[-1]), float(self.o_score[-1])
        f0, f1, r0, r1 = cfp[j - 1], cfp[j], ctp[j - 1], ctp[j]
        frac = 0.0 if f1 == f0 else (target - f0) / (f1 - f0)
        return float(r0 + frac * (r1 - r0)), float(self.o_score[j])

    def at(self, thr, gt_mask=None):
        """fixed threshold: dict(tp, gt, recall, fp, fp_per_img)"""
        hit = self.gt_score >= thr
        m = np.ones(len(hit), bool) if gt_mask is None else gt_mask
        tp, gt = int((hit & m).sum()), int(m.sum())
        fp = int((self.fp & (self.score >= thr)).sum())
        return dict(tp=tp, gt=gt, recall=tp / gt if gt else float("nan"), fp=fp, fp_per_img=fp / max(1, self.n_img))


def wilson(k, n, z=1.96):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def pct(x):
    return "-" if x != x else f"{100 * x:.1f}%"


def pct_ci(k, n):
    lo, hi = wilson(k, n)
    return "-" if n == 0 else f"{100 * k / n:.1f}% [{100 * lo:.1f}-{100 * hi:.1f}]"


# ====================================================================== ball attributes (for slices)
def ball_attributes(canv, gts):
    """per ball on the canvas: size, contrast to the surrounding ring, sharpness, aspect; per image: brightness"""
    attrs, img_bright = {}, {}
    for i, (canvas, ratio, hw, (y0, y1, x0, x1), (dx, dy)) in canv.items():
        gray = cv2.cvtColor(canvas, cv2.COLOR_RGB2GRAY).astype(np.float32)
        img_bright[i] = float(gray[y0:y1, x0:x1].mean())
        lap = cv2.Laplacian(gray, cv2.CV_32F)
        rows = []
        for b in gts[i]:
            bx1, by1, bx2, by2 = b[0] * ratio + dx, b[1] * ratio + dy, b[2] * ratio + dx, b[3] * ratio + dy
            bw, bh = max(bx2 - bx1, 1e-3), max(by2 - by1, 1e-3)
            cx, cy = (bx1 + bx2) / 2, (by1 + by2) / 2
            r = max(bw, bh) / 2
            X1, Y1 = int(max(0, cx - 2 * r)), int(max(0, cy - 2 * r))
            X2, Y2 = int(min(canvas.shape[1], cx + 2 * r + 1)), int(min(canvas.shape[0], cy + 2 * r + 1))
            if X2 - X1 < 2 or Y2 - Y1 < 2:
                rows.append((math.sqrt(bw * bh), float("nan"), float("nan"), max(bw, bh) / min(bw, bh)))
                continue
            yy, xx = np.mgrid[Y1:Y2, X1:X2]
            dist = np.hypot((xx - cx) / (bw / 2), (yy - cy) / (bh / 2))
            patch, lp = gray[Y1:Y2, X1:X2], lap[Y1:Y2, X1:X2]
            inner, ring = patch[dist <= 0.8], patch[(dist >= 1.2) & (dist <= 2.0)]
            con = abs(float(inner.mean()) - float(ring.mean())) if len(inner) and len(ring) else float("nan")
            sharp = float(lp[dist <= 1.0].var()) if (dist <= 1.0).sum() > 2 else float("nan")
            rows.append((math.sqrt(bw * bh), con, sharp, max(bw, bh) / min(bw, bh)))
        attrs[i] = rows
    return attrs, img_bright


def tertile_labels(values, unit=""):
    v = np.array([x for x in values if x == x])
    if len(v) < 3:
        return lambda x: "all"
    q1, q2 = np.quantile(v, [1 / 3, 2 / 3])

    def lab(x):
        if x != x:
            return "n/a"
        if x < q1:
            return f"low (<{q1:.3g}{unit})"
        if x < q2:
            return f"mid ({q1:.3g}-{q2:.3g}{unit})"
        return f"high (>={q2:.3g}{unit})"
    return lab


# ====================================================================== images for the report
def _draw_boxes(canvas, boxes, ratio, off, colour, thick=1):
    out = canvas
    for b in boxes:
        p1 = (int(round(b[0] * ratio + off[0])), int(round(b[1] * ratio + off[1])))
        p2 = (int(round(b[2] * ratio + off[0])), int(round(b[3] * ratio + off[1])))
        cv2.rectangle(out, p1, p2, colour, thick)
    return out


def _label(im, text, h=16):
    bar = np.full((h, im.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, text[:48], (3, h - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 0, 0), 1, cv2.LINE_AA)
    return np.vstack([bar, im])


def _grid(tiles, cols, pad=4):
    if not tiles:
        return None
    th, tw = max(t.shape[0] for t in tiles), max(t.shape[1] for t in tiles)
    rows = int(math.ceil(len(tiles) / cols))
    sheet = np.full((rows * (th + pad) + pad, cols * (tw + pad) + pad, 3), 235, np.uint8)
    for k, t in enumerate(tiles):
        r, c = divmod(k, cols)
        sheet[pad + r * (th + pad):pad + r * (th + pad) + t.shape[0], pad + c * (tw + pad):pad + c * (tw + pad) + t.shape[1]] = t
    return sheet


def _save(path, rgb):
    cv2.imwrite(path, cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))


def _crop(canvas, box_c, size=96):
    """crop around a canvas box (3x its size, at least 40 px), resized to size x size"""
    x1, y1, x2, y2 = box_c
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(20.0, 1.5 * max(x2 - x1, y2 - y1))
    X1, Y1 = int(max(0, cx - half)), int(max(0, cy - half))
    X2, Y2 = int(min(canvas.shape[1], cx + half)), int(min(canvas.shape[0], cy + half))
    c = canvas[Y1:Y2, X1:X2].copy()
    if c.size == 0:
        return np.full((size, size, 3), 128, np.uint8)
    s = size / max(c.shape[:2])
    c = cv2.resize(c, (max(1, int(c.shape[1] * s)), max(1, int(c.shape[0] * s))), interpolation=cv2.INTER_NEAREST)
    cv2.rectangle(c, (int((x1 - X1) * s), int((y1 - Y1) * s)), (int((x2 - X1) * s), int((y2 - Y1) * s)), (255, 0, 0), 1)
    out = np.full((size, size, 3), 128, np.uint8)
    out[:c.shape[0], :c.shape[1]] = c
    return out


# ====================================================================== main
def main():
    global NMS_TOPK
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=False)
    ap.add_argument("--split", default="val")
    ap.add_argument("--model", action="append", default=[], metavar="NAME=PATH:PREPROC")
    ap.add_argument("--imgsz", type=int, nargs=2, default=[320, 480], metavar=("H", "W"))
    ap.add_argument("--group-by", default="name", choices=["name", "dir", "prefix", "csv", "none"])
    ap.add_argument("--sports", default=DEFAULT_SPORTS)
    ap.add_argument("--groups-csv", default=None)
    ap.add_argument("--nc", type=int, default=1)
    ap.add_argument("--nanodet-strides", type=int, nargs="+", default=None)
    ap.add_argument("--nanodet-center-offset", type=float, default=0.0)
    ap.add_argument("--groups", nargs="+", default=None, choices=list(GROUP_TITLES),
                    help="augmentation groups to run (default: all)")
    ap.add_argument("--quick", action="store_true", help="3 levels per augmentation (mild / medium / severe)")
    ap.add_argument("--no-augment", action="store_true", help="clean analysis only")
    ap.add_argument("--extra-data", action="append", default=[], metavar="NAME=YAML[:SPLIT]",
                    help="also evaluate (clean) on another labelled set, e.g. the filtered Nikon set")
    ap.add_argument("--boot", type=int, default=1000, help="bootstrap resamples for recall@FPPI confidence intervals")
    ap.add_argument("--sample-image", default=None, help="file name of the image used in aug_samples/ (default: auto)")
    ap.add_argument("--gallery", type=int, default=48, help="crops per gallery sheet")
    ap.add_argument("--nms-topk", type=int, default=NMS_TOPK,
                    help="NMS on the best K candidates per image (0 = all, exactly as accuracy_analysis.py; slower)")
    ap.add_argument("--list-conditions", action="store_true")
    ap.add_argument("--out", default="detailed_analysis")
    ap.add_argument("--no-cache", action="store_true")
    a = ap.parse_args()

    NMS_TOPK = a.nms_topk
    conds = [] if a.no_augment else build_conditions(a.quick, a.groups)
    if a.list_conditions:
        for c in build_conditions(a.quick, a.groups):
            print(f"{GROUP_TITLES[c.group]:<22} {c.family:<42} {c.level:<14} {c.note}")
        print(f"{len(build_conditions(a.quick, a.groups))} conditions")
        return
    if not a.data or not a.model:
        ap.error("--data and at least one --model are required")
    os.makedirs(a.out, exist_ok=True)
    for sub in ("aug_samples", "galleries", "charts"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    imgsz = tuple(a.imgsz)

    models, paths = OrderedDict(), {}
    for spec in a.model:
        name, rest = spec.split("=", 1)
        path, _, preproc = rest.rpartition(":")
        if not path:
            path, preproc = rest, "picodet"
        models[name] = OnnxModel(path, preproc, imgsz, nc=a.nc,
                                 nano_strides=tuple(a.nanodet_strides) if a.nanodet_strides else None,
                                 nano_offset=a.nanodet_center_offset, name=name)
        paths[name] = path
        print(f"model {name}: {path} (preproc {preproc})")
    names = list(models)
    lay_of = {n: (m.cfg["center"], m.cfg["pad"], m.cfg["loader"]) for n, m in models.items()}

    # ---------------------------------------------------------------- data
    images, gts, _ = load_ground_truth(a.data, a.split)
    ids = list(images)
    from pycocotools.coco import COCO
    from libreyolo.data import load_data_config
    with contextlib.redirect_stdout(io.StringIO()):
        coco = COCO(load_data_config(a.data)[f"{a.split}_annotation_file"])
    coco_names = {i: coco.loadImgs(i)[0]["file_name"] for i in ids}
    sport = sport_of(ids, coco_names, a.group_by, a.groups_csv, a.sports)
    n_balls = int(sum(len(g) for g in gts.values()))
    print(f"{len(ids)} images, {n_balls} balls, {len(conds)} augmentation conditions")

    loaders = sorted({l[2] for l in lay_of.values()})
    imgs = {l: load_images(images, l) for l in loaders}
    base_canv = {}
    for lay in set(lay_of.values()):
        base_canv[lay] = make_canvases(imgs[lay[2]], imgsz, lay[0], lay[1])
    ref_canv = base_canv[lay_of[names[0]]]
    ratio_of = {i: ref_canv[i][1] for i in ids}

    # ball bank for the paste augmentations: real, roughly round, fully visible balls >= 12 canvas px
    banks = {}
    for l in loaders:
        bank = []
        for i in ids:
            h, w = imgs[l][i].shape[:2]
            for b in gts[i]:
                x1, y1, x2, y2 = [int(round(v)) for v in b[:4]]
                bw, bh = x2 - x1, y2 - y1
                if min(bw, bh) <= 0 or max(bw, bh) / min(bw, bh) > 1.25 or x1 < 1 or y1 < 1 or x2 > w - 1 or y2 > h - 1:
                    continue
                if math.sqrt(bw * bh) * ratio_of[i] >= 12:
                    bank.append((imgs[l][i][y1:y2, x1:x2].copy(), math.sqrt(bw * bh) * ratio_of[i]))
        banks[l] = bank
    print(f"ball bank for paste augmentations: {len(banks[loaders[0]])} balls")

    cache = PredictionCache(os.path.join(a.out, "cache"), enabled=not a.no_cache)

    def apply_geo(cond, loader):
        out_i, out_g, out_ign, out_p = {}, {}, {}, {}
        ctx = {"ids": ids, "imgs": imgs[loader], "gts": gts, "bank": banks[loader]}
        for i in ids:
            ctx["id"], ctx["ratio"] = i, ratio_of[i]
            rng = np.random.default_rng([cond.seed, int(i) % (2 ** 31)])
            im, g, ign, p = cond.geo(imgs[loader][i], gts[i], rng, ctx)
            out_i[i], out_g[i], out_ign[i], out_p[i] = im, g, ign, p
        return out_i, out_g, out_ign, out_p

    def cond_inputs(cond):
        """labels + lazily built canvases per layout for one condition"""
        if cond.geo is None:
            return gts, {}, {}, {lay: (lambda lay=lay: base_canv[lay]) for lay in base_canv}
        geo_by_loader = {}

        def get(loader):
            if loader not in geo_by_loader:
                geo_by_loader[loader] = apply_geo(cond, loader)
            return geo_by_loader[loader]
        _, g, ign, p = get(loaders[0])
        memo = {}

        def canv(lay):
            if lay not in memo:
                memo[lay] = make_canvases(get(lay[2])[0], imgsz, lay[0], lay[1])
            return memo[lay]
        canv_fns = {lay: (lambda lay=lay: canv(lay)) for lay in base_canv}
        return g, ign, p, canv_fns

    def pix_fn(cond):
        if cond.pix is None:
            return None
        return lambda region, seed: cond.pix(region, np.random.default_rng([cond.seed, seed]))

    def run(name, key, canv_fn, pix=None):
        def compute():
            return predict(models[name], canv_fn(), pix)
        return cache.get(name, paths[name], imgsz, base_canv[lay_of[name]], key, compute, preproc=models[name].cfg)

    # ---------------------------------------------------------------- clean
    md = [f"# Detailed accuracy analysis\n",
          f"Eval set: {len(ids)} images, {n_balls} balls. IoU={IOU}. Operating threshold of each model = its clean "
          f"recall@FPPI={FPPI} threshold, kept fixed for every augmentation (as deployed); recall@FPPI re-tuned on "
          f"each augmented set is reported next to it. Brackets are 95% confidence intervals.\n"]
    clean_pred, clean_ev, thr_of, clean_r = {}, {}, {}, {}
    rng_b = np.random.default_rng(0)
    W = rng_b.multinomial(len(ids), np.full(len(ids), 1 / len(ids)), size=a.boot).astype(np.float64) if a.boot else None
    rows = []
    for n in names:
        print(f"[{n}] clean ...")
        p = run(n, "clean", lambda n=n: base_canv[lay_of[n]])
        ev = Ev(p, gts, ids)
        r, thr = ev.recall_at_fppi()
        with contextlib.redirect_stdout(io.StringIO()):
            r_ref, _ = recall_at_fppi(p, gts, IOU, FPPI)
        if abs(r_ref - r) > 1e-6:
            print(f"WARNING [{n}]: recall@FPPI {r:.4f} differs from picodet_eval {r_ref:.4f}")
        clean_pred[n], clean_ev[n], thr_of[n], clean_r[n] = p, ev, thr, r
        boots = np.array([ev.recall_at_fppi(w=w)[0] for w in W]) if W is not None else np.array([r])
        lo, hi = np.percentile(boots, [2.5, 97.5])
        st = ev.at(thr)
        rows.append([n, f"{100 * r:.2f}% [{100 * lo:.1f}-{100 * hi:.1f}]", f"{thr:.3f}", st["tp"], st["gt"] - st["tp"],
                     st["fp"], f"{st['fp_per_img']:.3f}"])
    hdr = ["Model", f"Recall@FPPI={FPPI} [95% CI]", "Operating threshold", "TP", "FN", "FP", "FP/img"]
    md.append("## 1. Clean eval set\n\n" + md_table(hdr, rows))
    write_csv(os.path.join(a.out, "clean.csv"), hdr, rows)

    # FROC
    rows = [[n] + [pct(clean_ev[n].recall_at_fppi(f)[0]) for f in FROC_POINTS] for n in names]
    hdr = ["Model"] + [f"FPPI={f:g}" for f in FROC_POINTS]
    md.append("## 2. Recall at other false-positive rates (clean)\n\nHow much recall is gained or lost if the "
              "operating point is moved.\n\n" + md_table(hdr, rows))
    write_csv(os.path.join(a.out, "froc.csv"), hdr, rows)

    # threshold sensitivity
    rows = []
    for n in names:
        row = [n]
        for f in (0.8, 0.9, 1.0, 1.1, 1.25):
            st = clean_ev[n].at(thr_of[n] * f)
            row.append(f"{pct(st['recall'])} / {st['fp_per_img']:.3f}")
        rows.append(row)
    hdr = ["Model"] + [f"thr x{f:g} (recall / FP/img)" for f in (0.8, 0.9, 1.0, 1.1, 1.25)]
    md.append("## 3. Threshold sensitivity (clean)\n\n" + md_table(hdr, rows))
    write_csv(os.path.join(a.out, "threshold_sensitivity.csv"), hdr, rows)

    # score separation
    rows = []
    for n in names:
        ev, t = clean_ev[n], thr_of[n]
        tps = ev.gt_score[ev.gt_score >= 0]
        fps = ev.score[ev.fp]
        q = lambda x, p: f"{np.percentile(x, p):.3f}" if len(x) else "-"
        rows.append([n, f"{t:.3f}", q(tps, 10), q(tps, 50), q(fps, 99), int((fps >= t).sum()),
                     int(((ev.gt_score >= 0) & (ev.gt_score < t)).sum())])
    hdr = ["Model", "Threshold", "Matched-ball score p10", "Matched-ball score median", "FP score p99", "FP above thr",
           "Balls found only below thr"]
    md.append("## 4. Score separation (clean)\n\nBalls that the model localises correctly but scores below the "
              "operating threshold are recoverable by calibration or threshold choice; FPs scoring high are not.\n\n"
              + md_table(hdr, rows))
    write_csv(os.path.join(a.out, "score_separation.csv"), hdr, rows)

    # localisation
    rows = []
    for n in names:
        row = [n]
        for t_iou in LOC_IOUS:
            ev_i = Ev(clean_pred[n], gts, ids, iou_thr=t_iou)
            row.append(pct(ev_i.at(thr_of[n])["recall"]))
        ev = clean_ev[n]
        ious, cerr, serr = [], [], []
        for i in ids:
            d, dg, iou = ev.dets[i]
            r = ratio_of[i]
            for k in np.where((dg >= 0) & (d[:, 4] >= thr_of[n]))[0]:
                g = gts[i][dg[k]]
                ious.append(iou[k, dg[k]])
                cerr.append(math.hypot((d[k, 0] + d[k, 2] - g[0] - g[2]) / 2, (d[k, 1] + d[k, 3] - g[1] - g[3]) / 2) * r)
                serr.append(math.sqrt(max((d[k, 2] - d[k, 0]) * (d[k, 3] - d[k, 1]), 1e-6) / max((g[2] - g[0]) * (g[3] - g[1]), 1e-6)))
        row += [f"{np.mean(ious):.3f}" if ious else "-", f"{np.median(cerr):.2f}" if cerr else "-",
                f"{np.median(serr):.2f}" if serr else "-"]
        rows.append(row)
    hdr = ["Model"] + [f"Recall IoU>={t:g}" for t in LOC_IOUS] + ["Mean IoU of TPs", "Median centre error (canvas px)",
                                                                  "Median size ratio pred/GT"]
    md.append("## 5. Localisation (clean, at operating threshold)\n\n" + md_table(hdr, rows))
    write_csv(os.path.join(a.out, "localisation.csv"), hdr, rows)

    # error taxonomy
    rows_m, rows_f = [], []
    for n in names:
        ev, t = clean_ev[n], thr_of[n]
        cm, cf = defaultdict(int), defaultdict(int)
        for i in ids:
            d, dg, iou = ev.dets[i]
            g = gts[i]
            above = d[:, 4] >= t
            matched_above = set(dg[(dg >= 0) & above].tolist())
            for j in range(len(g)):
                if j in matched_above:
                    continue
                if j in set(dg[dg >= 0].tolist()):
                    cm["found, score below threshold"] += 1
                    continue
                col = iou[above, j] if iou.size and above.any() else np.zeros(0)
                anyc = iou[:, j] if iou.size else np.zeros(0)
                if len(col) and col.max() >= IOU:
                    cm["box taken by a neighbouring ball"] += 1
                elif len(col) and col.max() >= 0.1:
                    cm["box too inaccurate (IoU 0.1-0.4)"] += 1
                elif len(anyc) and anyc.max() >= 0.1:
                    cm["weak, inaccurate box below threshold"] += 1
                else:
                    cm["not detected at all"] += 1
            for k in np.where(above & (dg < 0))[0]:
                b = iou[k].max() if iou.size else 0.0
                cf["duplicate on a found ball" if b >= IOU else ("poorly placed box on a ball" if b >= 0.1 else "background")] += 1
        tot_m, tot_f = max(1, sum(cm.values())), max(1, sum(cf.values()))
        for k in ["found, score below threshold", "weak, inaccurate box below threshold", "box too inaccurate (IoU 0.1-0.4)",
                  "box taken by a neighbouring ball", "not detected at all"]:
            rows_m.append([n, k, cm[k], pct(cm[k] / tot_m)])
        for k in ["background", "poorly placed box on a ball", "duplicate on a found ball"]:
            rows_f.append([n, k, cf[k], pct(cf[k] / tot_f)])
    md.append("## 6. Why balls are missed (clean, at operating threshold)\n\n" + md_table(["Model", "Reason", "Balls", "Share"], rows_m))
    md.append("## 7. What the false positives are (clean, at operating threshold)\n\n" + md_table(["Model", "Type", "FP", "Share"], rows_f))
    write_csv(os.path.join(a.out, "missed_reasons.csv"), ["Model", "Reason", "Balls", "Share"], rows_m)
    write_csv(os.path.join(a.out, "fp_types.csv"), ["Model", "Type", "FP", "Share"], rows_f)

    # slices
    attrs, img_bright = ball_attributes(ref_canv, gts)
    flat = lambda k: [r[k] for i in ids for r in attrs[i]]
    lab_con, lab_sharp = tertile_labels(flat(1)), tertile_labels(flat(2))
    lab_bri = tertile_labels([img_bright[i] for i in ids])
    at_edge = {i: ((g[:, 0] < EDGE_PX) | (g[:, 1] < EDGE_PX) | (g[:, 2] > ref_canv[i][2][1] - EDGE_PX)
                   | (g[:, 3] > ref_canv[i][2][0] - EDGE_PX)) if len(g) else np.zeros(0, bool) for i, g in gts.items()}
    ball_list = [(i, j) for i in ids for j in range(len(gts[i]))]
    slice_defs = [
        ("Sport", lambda i, j: sport[i], None),
        ("Ball size (canvas px)", lambda i, j: size_bin(attrs[i][j][0]), [size_bin((lo + min(hi, 1e4)) / 2) for lo, hi in SIZE_BINS]),
        ("Ball contrast to surroundings", lambda i, j: lab_con(attrs[i][j][1]), None),
        ("Ball sharpness (Laplacian var.)", lambda i, j: lab_sharp(attrs[i][j][2]), None),
        ("Ball shape", lambda i, j: "elongated (>1.3, e.g. motion)" if attrs[i][j][3] > 1.3 else "round", None),
        ("Image brightness", lambda i, j: lab_bri(img_bright[i]), None),
        ("Ball position", lambda i, j: "at image edge" if at_edge[i][j] else "inside", ["inside", "at image edge"]),
        ("Balls in image", lambda i, j: "1" if len(gts[i]) == 1 else "2+", ["1", "2+"]),
    ]
    md.append("## 8. Recall by ball and image properties (clean, at operating threshold)\n\n"
              "Contrast, sharpness and brightness are split into thirds of the eval set.")
    chart_slices = []
    for title, key, order in slice_defs:
        keys_ = [key(i, j) for i, j in ball_list]
        ks = order or sorted(set(keys_), key=lambda k: (["low", "mid", "high", "n/a"].index(k.split(" ")[0])
                                                       if k.split(" ")[0] in ("low", "mid", "high", "n/a") else 9, k))
        ks = [k for k in ks if k in set(keys_)]
        hits = {n: clean_ev[n].gt_score >= thr_of[n] for n in names}
        rows = []
        for k in ks:
            m = np.array([x == k for x in keys_])
            rows.append([k, int(m.sum())] + [pct_ci(int((hits[n] & m).sum()), int(m.sum())) for n in names])
        hdr = [title, "Balls"] + [f"{n} recall [95% CI]" for n in names]
        md.append(f"### {title}\n\n" + md_table(hdr, rows))
        write_csv(os.path.join(a.out, f"slice_{_slug(title)}.csv"), hdr, rows)
        chart_slices.append((title, ks, {n: [float((hits[n] & np.array([x == k for x in keys_])).sum()) /
                                            max(1, sum(x == k for x in keys_)) for k in ks] for n in names}))

    # FP per image by sport
    rows = []
    for s in sorted(set(sport.values())):
        im_idx = np.array([k for k, i in enumerate(ids) if sport[i] == s])
        row = [s, len(im_idx)]
        for n in names:
            ev = clean_ev[n]
            fpm = ev.fp & (ev.score >= thr_of[n]) & np.isin(ev.img, im_idx)
            row.append(f"{fpm.sum() / max(1, len(im_idx)):.3f}")
        rows.append(row)
    hdr = ["Sport", "Images"] + [f"{n} FP/img" for n in names]
    md.append("### False positives by sport\n\n" + md_table(hdr, rows))
    write_csv(os.path.join(a.out, "fp_by_sport.csv"), hdr, rows)

    # galleries
    for n in names:
        ev, t, cv = clean_ev[n], thr_of[n], base_canv[lay_of[n]]
        miss, fps = [], []
        gk = 0
        for k, i in enumerate(ids):
            canvas, ratio, _, _, off = cv[i]
            d, dg, iou = ev.dets[i]
            for j, g in enumerate(gts[i]):
                s = ev.gt_score[gk]
                gk += 1
                if s < t:
                    bc = (g[0] * ratio + off[0], g[1] * ratio + off[1], g[2] * ratio + off[0], g[3] * ratio + off[1])
                    best = d[iou[:, j] >= 0.1, 4].max() if iou.size and (iou[:, j] >= 0.1).any() else 0.0
                    miss.append((attrs[i][j][0], _label(_crop(canvas, bc), f"{attrs[i][j][0]:.0f}px s={best:.2f} {sport[i]}")))
            for kk in np.where((d[:, 4] >= t) & (dg < 0))[0]:
                b = d[kk]
                bc = (b[0] * ratio + off[0], b[1] * ratio + off[1], b[2] * ratio + off[0], b[3] * ratio + off[1])
                fps.append((-b[4], _label(_crop(canvas, bc), f"s={b[4]:.2f} {sport[i]}")))
        miss.sort(key=lambda x: -x[0])
        fps.sort(key=lambda x: x[0])
        for tag, lst in (("missed", miss), ("false_positives", fps)):
            sheet = _grid([x[1] for x in lst[:a.gallery]], 8)
            if sheet is not None:
                _save(os.path.join(a.out, "galleries", f"{_slug(n)}_{tag}.png"), sheet)
    all_miss = np.all([clean_ev[n].gt_score < thr_of[n] for n in names], axis=0)
    tiles, gk = [], 0
    cv = base_canv[lay_of[names[0]]]
    for i in ids:
        canvas, ratio, _, _, off = cv[i]
        for j, g in enumerate(gts[i]):
            if all_miss[gk] and len(tiles) < a.gallery:
                bc = (g[0] * ratio + off[0], g[1] * ratio + off[1], g[2] * ratio + off[0], g[3] * ratio + off[1])
                tiles.append(_label(_crop(canvas, bc), f"{attrs[i][j][0]:.0f}px {sport[i]}"))
            gk += 1
    if len(names) > 1:
        md.append(f"### Balls missed by every model\n\n{int(all_miss.sum())} of {n_balls} balls are missed by all "
                  f"models at their operating thresholds (crops: galleries/missed_by_all_models.png).")
        if tiles:
            _save(os.path.join(a.out, "galleries", "missed_by_all_models.png"), _grid(tiles, 8))

    # ---------------------------------------------------------------- augmentations
    res = OrderedDict()          # cond.id -> {model: dict}
    sample_id = None
    if conds:
        if a.sample_image:
            sample_id = next((i for i in ids if os.path.basename(coco_names[i]) == os.path.basename(a.sample_image)), None)
        if sample_id is None:
            cand = [i for i in ids if len(gts[i]) == 1 and 20 <= attrs[i][0][0] <= 40]
            sample_id = cand[len(cand) // 2] if cand else ids[0]
        samples = defaultdict(list)
        for ci, cond in enumerate(conds):
            print(f"[{ci + 1}/{len(conds)}] {cond.id}")
            g2, ign2, past2, canv_fns = cond_inputs(cond)
            pf = pix_fn(cond)
            res[cond.id] = {}
            for n in names:
                p = run(n, cond.id, canv_fns[lay_of[n]], pf)
                ev = Ev(p, g2, ids, ign2, past2)
                st = ev.at(thr_of[n])
                r2, t2 = ev.recall_at_fppi()
                pst = ev.at(thr_of[n], ev.gt_pasted) if ev.gt_pasted.any() else None
                orig = ev.at(thr_of[n], ~ev.gt_pasted) if ev.gt_pasted.any() else None
                res[cond.id][n] = dict(st=st, retuned=r2, thr2=t2, pasted=pst, orig=orig, ev=ev)
            # sample tile (first model's layout) with labels drawn
            lay = lay_of[names[0]]
            c = canv_fns[lay]()[sample_id]
            canvas = c[0].copy()
            y0, y1, x0, x1 = c[3]
            if pf is not None:
                canvas[y0:y1, x0:x1] = pf(np.ascontiguousarray(canvas[y0:y1, x0:x1]), int(sample_id) % (2 ** 31))
            _draw_boxes(canvas, g2[sample_id], c[1], c[4], (0, 255, 0))
            if len(ign2.get(sample_id, E4)):
                _draw_boxes(canvas, ign2[sample_id], c[1], c[4], (255, 200, 0))
            tile = cv2.resize(canvas, (240, 160), interpolation=cv2.INTER_AREA)
            samples[cond.group].append(_label(tile, f"{cond.family.split(' (')[0]}: {cond.level}"))
        clean_tile = ref_canv[sample_id][0].copy()
        _draw_boxes(clean_tile, gts[sample_id], ref_canv[sample_id][1], ref_canv[sample_id][4], (0, 255, 0))
        clean_tile = _label(cv2.resize(clean_tile, (240, 160), interpolation=cv2.INTER_AREA), "clean")
        for grp, tiles in samples.items():
            _save(os.path.join(a.out, "aug_samples", f"{grp}.png"), _grid([clean_tile] + tiles, 5))

        # tables
        md.append("## 9. Augmentations: summary by group\n\nMean over all augmentations and levels in the group. "
                  "'Fixed' = recall at the clean operating threshold (as deployed); 'Re-tuned' = recall@FPPI=0.05 with "
                  "the threshold re-tuned on the augmented set. Clean values are given for reference.")
        grp_rows = []
        hdr = ["Group", "Conditions"]
        for n in names:
            hdr += [f"{n} fixed recall", f"{n} fixed FP/img", f"{n} re-tuned recall"]
        clean_row = ["(clean)", "-"]
        for n in names:
            st = clean_ev[n].at(thr_of[n])
            clean_row += [pct(st["recall"]), f"{st['fp_per_img']:.3f}", pct(clean_r[n])]
        grp_rows.append(clean_row)
        for grp, title in GROUP_TITLES.items():
            cs = [c for c in conds if c.group == grp and c.in_mean]
            if not cs:
                continue
            row = [title, len(cs)]
            for n in names:
                row += [pct(np.mean([res[c.id][n]["st"]["recall"] for c in cs])),
                        f"{np.mean([res[c.id][n]['st']['fp_per_img'] for c in cs]):.3f}",
                        pct(np.mean([res[c.id][n]["retuned"] for c in cs]))]
            grp_rows.append(row)
        cs_all = [c for c in conds if c.in_mean]
        gm = [g for g in GROUP_TITLES if any(c.group == g for c in cs_all)]
        row = ["All groups (mean of group means)", len(cs_all)]
        for n in names:
            per = lambda key: np.mean([np.mean([res[c.id][n][key]["recall"] if key == "st" else res[c.id][n][key]
                                                for c in cs_all if c.group == g]) for g in gm])
            row += [pct(per("st")), f"{np.mean([np.mean([res[c.id][n]['st']['fp_per_img'] for c in cs_all if c.group == g]) for g in gm]):.3f}",
                    pct(per("retuned"))]
        grp_rows.append(row)
        md.append(md_table(hdr, grp_rows))
        write_csv(os.path.join(a.out, "augment_groups.csv"), hdr, grp_rows)

        hdr = ["Group", "Augmentation", "Level", "Balls"]
        for n in names:
            hdr += [f"{n} fixed recall [95% CI]", f"{n} fixed FP/img", f"{n} re-tuned recall", f"{n} re-tuned thr"]
        hdr.append("Note")
        rows = []
        for c in conds:
            ev0 = res[c.id][names[0]]["ev"]
            row = [GROUP_TITLES[c.group], c.family, c.level, int(ev0.gt_count.sum())]
            for n in names:
                d = res[c.id][n]
                row += [pct_ci(d["st"]["tp"], d["st"]["gt"]), f"{d['st']['fp_per_img']:.3f}", pct(d["retuned"]), f"{d['thr2']:.3f}"]
            row.append(c.note)
            rows.append(row)
        md.append("## 10. Augmentations: every condition\n\nSamples of every augmentation: aug_samples/<group>.png "
                  "(green = labels, yellow = ignore regions).\n\n" + md_table(hdr, rows))
        write_csv(os.path.join(a.out, "augment_conditions.csv"), hdr, rows)

        # worst conditions per model
        rows = []
        for n in names:
            ws = sorted([c for c in conds if c.in_mean], key=lambda c: res[c.id][n]["st"]["recall"])[:8]
            rows.append([n, "; ".join(f"{c.family.split(' (')[0]} {c.level}: {pct(res[c.id][n]['st']['recall'])}" for c in ws)])
        md.append("## 11. Largest recall drops per model (fixed threshold)\n\n" + md_table(["Model", "Worst 8 conditions"], rows))

        # pasted balls by size
        pc = [c for c in conds if c.family.startswith("Small ball pasted") or c.family.startswith("Extra balls")]
        if pc:
            hdr = ["Augmentation", "Level", "Pasted balls"] + [f"{n} recall on pasted [95% CI]" for n in names] + \
                  [f"{n} recall on original balls" for n in names]
            rows = []
            for c in pc:
                d0 = res[c.id][names[0]]["pasted"]
                rows.append([c.family, c.level, d0["gt"] if d0 else 0] +
                            [pct_ci(res[c.id][n]["pasted"]["tp"], res[c.id][n]["pasted"]["gt"]) if res[c.id][n]["pasted"] else "-" for n in names] +
                            [pct(res[c.id][n]["orig"]["recall"]) if res[c.id][n]["orig"] else "-" for n in names])
            md.append("## 12. Pasted balls (fixed threshold)\n\nReal ball crops pasted into other scenes: recall on the "
                      "pasted balls by size, and on the original balls of the same images (a drop there means the "
                      "extra balls disturb detection of the others).\n\n" + md_table(hdr, rows))
            write_csv(os.path.join(a.out, "pasted_balls.csv"), hdr, rows)

        # flip consistency
        fl = [c for c in conds if c.family == "Horizontal flip"]
        if fl:
            rows = []
            for n in names:
                e0, e1 = clean_ev[n], res[fl[0].id][n]["ev"]
                h0, h1 = e0.gt_score >= thr_of[n], e1.gt_score >= thr_of[n]
                rows.append([n, pct(h0.mean()), pct(h1.mean()), int((h0 & ~h1).sum()), int((~h0 & h1).sum()), pct((h0 == h1).mean())])
            hdr = ["Model", "Recall original", "Recall flipped", "Found only in original", "Found only in flipped", "Same result per ball"]
            md.append("## 13. Flip consistency\n\nThe same ball should be found in the image and its mirror. "
                      "Disagreement shows decisions close to the threshold.\n\n" + md_table(hdr, rows))
            write_csv(os.path.join(a.out, "flip_consistency.csv"), hdr, rows)

    # ---------------------------------------------------------------- extra labelled sets
    for spec in a.extra_data:
        ename, rest = spec.split("=", 1)
        yaml_path, _, esplit = rest.partition(":")
        esplit = esplit or "val"
        eimages, egts, _ = load_ground_truth(yaml_path, esplit)
        eids = list(eimages)
        ecache = PredictionCache(os.path.join(a.out, "cache_extra", _slug(ename)), enabled=not a.no_cache)
        eimgs = {l: load_images(eimages, l) for l in loaders}
        ecanv = {lay: make_canvases(eimgs[lay[2]], imgsz, lay[0], lay[1]) for lay in set(lay_of.values())}
        eW = rng_b.multinomial(len(eids), np.full(len(eids), 1 / len(eids)), size=a.boot).astype(np.float64) if a.boot else None
        eattrs, _ = ball_attributes(ecanv[lay_of[names[0]]], egts)
        rows, size_rows = [], []
        ebins = [size_bin(r[0]) for i in eids for r in eattrs[i]]
        bins = [size_bin((lo + min(hi, 1e4)) / 2) for lo, hi in SIZE_BINS]
        bins = [b for b in bins if b in set(ebins)]
        for n in names:
            p = ecache.get(n, paths[n], imgsz, ecanv[lay_of[n]], "clean", lambda n=n: predict(models[n], ecanv[lay_of[n]]),
                           preproc=models[n].cfg)
            ev = Ev(p, egts, eids)
            r, t2 = ev.recall_at_fppi()
            boots = np.array([ev.recall_at_fppi(w=w)[0] for w in eW]) if eW is not None else np.array([r])
            lo, hi = np.percentile(boots, [2.5, 97.5])
            st = ev.at(thr_of[n])
            rows.append([n, f"{100 * r:.2f}% [{100 * lo:.1f}-{100 * hi:.1f}]", f"{t2:.3f}", pct_ci(st["tp"], st["gt"]),
                         f"{st['fp_per_img']:.3f}"])
            hit = ev.gt_score >= thr_of[n]
            eb = np.array(ebins)
            size_rows.append([n] + [pct_ci(int((hit & (eb == b)).sum()), int((eb == b).sum())) for b in bins])
        hdr = ["Model", f"Recall@FPPI={FPPI} re-tuned [95% CI]", "Re-tuned thr", "Recall at eval-set threshold [95% CI]", "FP/img at eval-set thr"]
        md.append(f"## Extra set: {ename} ({len(eids)} images, {int(sum(len(g) for g in egts.values()))} balls)\n\n"
                  + md_table(hdr, rows) + "\n\nBy ball size (canvas px), at the eval-set threshold:\n\n"
                  + md_table(["Model"] + bins, size_rows))
        write_csv(os.path.join(a.out, f"extra_{_slug(ename)}.csv"), hdr, rows)

    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write("\n\n".join(str(x) for x in md) + "\n")
    _charts(a.out, names, clean_ev, thr_of, chart_slices, conds, res)
    print(f"\nwrote {a.out}/summary.md, CSVs, charts/, aug_samples/, galleries/")


# ====================================================================== charts
def _charts(out, names, clean_ev, thr_of, chart_slices, conds, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"], "font.size": 9})
    cdir = os.path.join(out, "charts")

    fig, ax = plt.subplots(figsize=(5, 3.4))
    xs = np.logspace(-2, np.log10(0.5), 30)
    for n in names:
        ax.plot(xs, [100 * clean_ev[n].recall_at_fppi(x)[0] for x in xs], label=n)
    ax.axvline(FPPI, color="0.5", ls="--", lw=0.8)
    ax.set_xscale("log"); ax.set_xlabel("False positives per image"); ax.set_ylabel("Recall (%)")
    ax.set_title("Recall vs false positives per image (clean)"); ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout(); fig.savefig(os.path.join(cdir, "froc.png"), dpi=150); plt.close(fig)

    w = 0.8 / max(1, len(names))
    for title, keys, vals in chart_slices:
        fig, ax = plt.subplots(figsize=(max(5, 1.3 * len(keys) + 2), 3.4))
        x = np.arange(len(keys))
        for k, n in enumerate(names):
            ax.bar(x + (k - (len(names) - 1) / 2) * w, 100 * np.array(vals[n]), w, label=n)
        ax.set_xticks(x, keys, rotation=20 if len(keys) > 4 else 0, ha="right" if len(keys) > 4 else "center")
        ax.set_ylim(0, 100); ax.set_ylabel("Recall (%)"); ax.set_title(f"Recall by {title.lower()} (clean)")
        ax.grid(axis="y", alpha=0.3); ax.legend()
        fig.tight_layout(); fig.savefig(os.path.join(cdir, f"slice_{_slug(title)}.png"), dpi=150); plt.close(fig)

    if not conds:
        return
    fams = list(OrderedDict.fromkeys((c.group, c.family) for c in conds))
    cols = 5
    rws = int(math.ceil(len(fams) / cols))
    fig, axes = plt.subplots(rws, cols, figsize=(3.2 * cols, 2.6 * rws), squeeze=False)
    for ax, (g, fam) in zip(axes.ravel(), fams):
        cs = [c for c in conds if c.group == g and c.family == fam]
        for n in names:
            ys = [100 * clean_ev[n].at(thr_of[n])["recall"]] + [100 * res[c.id][n]["st"]["recall"] for c in cs]
            ax.plot(["clean"] + [c.level for c in cs], ys, "o-", ms=3, label=n)
        ax.set_title(fam, fontsize=8); ax.set_ylim(0, 100); ax.tick_params(labelsize=6); ax.grid(alpha=0.3)
    for ax in axes.ravel()[len(fams):]:
        ax.axis("off")
    axes[0, 0].legend(fontsize=6); axes[0, 0].set_ylabel("Recall at fixed thr (%)")
    fig.tight_layout(); fig.savefig(os.path.join(cdir, "augment_curves.png"), dpi=140); plt.close(fig)

    lab = [f"{c.family.split(' (')[0]} {c.level}" for c in conds]
    m = np.array([[100 * res[c.id][n]["st"]["recall"] for n in names] for c in conds])
    fig, ax = plt.subplots(figsize=(2.2 + 1.3 * len(names), 0.17 * len(conds) + 1.2))
    im = ax.imshow(m, aspect="auto", cmap="RdYlGn", vmin=0, vmax=100)
    ax.set_yticks(range(len(conds)), lab, fontsize=6); ax.set_xticks(range(len(names)), names, fontsize=8)
    for r in range(m.shape[0]):
        for k in range(m.shape[1]):
            ax.text(k, r, f"{m[r, k]:.0f}", ha="center", va="center", fontsize=5)
    fig.colorbar(im, ax=ax, fraction=0.04, label="Recall at fixed thr (%)")
    ax.set_title("Recall under every augmentation")
    fig.tight_layout(); fig.savefig(os.path.join(cdir, "augment_heatmap.png"), dpi=150); plt.close(fig)

    sp = [c for c in conds if c.family.startswith("Small ball pasted")]
    if sp:
        fig, ax = plt.subplots(figsize=(5, 3.2))
        for n in names:
            ax.plot([int(c.level.split()[0]) for c in sp], [100 * res[c.id][n]["pasted"]["recall"] for c in sp], "o-", label=n)
        ax.set_xlabel("Pasted ball size on canvas (px)"); ax.set_ylabel("Recall on pasted balls (%)")
        ax.set_ylim(0, 100); ax.invert_xaxis(); ax.grid(alpha=0.3); ax.legend()
        ax.set_title("Recall vs ball size (real balls pasted into eval scenes)")
        fig.tight_layout(); fig.savefig(os.path.join(cdir, "small_ball_curve.png"), dpi=150); plt.close(fig)


if __name__ == "__main__":
    main()
