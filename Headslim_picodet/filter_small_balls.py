"""Make a copy of an evaluation set WITHOUT the images that contain a ball smaller than N px.

Ball size is measured the same way as compare_datasets.py: sqrt(width x height) on the 320x480
canvas the model sees (after the letterbox resize). Use --measure original for the original image.

    python filter_small_balls.py --data COCO_gen_client/data_eval.yaml --min-px 8 --out COCO_gen_client_min8

Writes  <out>/annotations.json  and  <out>/data_eval.yaml  (images are NOT copied: the new yaml
points to the same image folder). Evaluate with:  --data <out>/data_eval.yaml

Why drop the whole image and not just the small box: if only the box is removed, a correct
detection of that ball would be counted as a false positive.
"""
import argparse
import json
import os

import numpy as np
import yaml


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="data yaml of the set to filter")
    ap.add_argument("--split", default="val")
    ap.add_argument("--min-px", type=float, default=8.0, help="drop images with any ball smaller than this")
    ap.add_argument("--measure", default="canvas", choices=["canvas", "original"])
    ap.add_argument("--imgsz", type=int, nargs=2, default=[320, 480], metavar=("H", "W"))
    ap.add_argument("--out", required=True, help="output folder for the new annotations + yaml")
    a = ap.parse_args()

    from libreyolo.data import load_data_config
    cfg = load_data_config(a.data)
    ann_file, img_dir = cfg[f"{a.split}_annotation_file"], cfg[a.split]
    d = json.load(open(ann_file))

    H, W = a.imgsz
    info = {im["id"]: im for im in d["images"]}
    small_imgs, sizes = set(), []
    for an in d["annotations"]:
        im = info[an["image_id"]]
        r = min(H / im["height"], W / im["width"]) if a.measure == "canvas" else 1.0
        s = float(np.sqrt(max(an["bbox"][2], 0) * max(an["bbox"][3], 0)) * r)
        sizes.append(s)
        if s < a.min_px:
            small_imgs.add(an["image_id"])

    keep_imgs = [im for im in d["images"] if im["id"] not in small_imgs]
    keep_ids = {im["id"] for im in keep_imgs}
    keep_anns = [an for an in d["annotations"] if an["image_id"] in keep_ids]
    out = dict(d, images=keep_imgs, annotations=keep_anns)

    os.makedirs(a.out, exist_ok=True)
    new_ann = os.path.abspath(os.path.join(a.out, "annotations.json"))
    json.dump(out, open(new_ann, "w"))

    raw = yaml.safe_load(open(a.data))
    raw[f"{a.split}_annotation_file"] = new_ann
    raw[a.split] = os.path.abspath(img_dir)          # absolute, so the new yaml works from anywhere
    raw.pop("path", None)
    new_yaml = os.path.join(a.out, os.path.basename(a.data))
    yaml.safe_dump(raw, open(new_yaml, "w"), sort_keys=False)

    sizes = np.array(sizes)
    print(f"balls under {a.min_px:g} px ({a.measure}): {int((sizes < a.min_px).sum())} of {len(sizes)} "
          f"({100 * (sizes < a.min_px).mean():.1f}%)")
    print(f"images: {len(d['images'])} -> {len(keep_imgs)}  (removed {len(small_imgs)})")
    print(f"balls : {len(d['annotations'])} -> {len(keep_anns)}")
    print(f"wrote {new_yaml}\n      {new_ann}")


if __name__ == "__main__":
    main()
