"""Builds ONE single-class "ball" evaluation set from open-source datasets, so the PicoDet models
can be scored on data they never saw (generalization), with every source kept separate.

Each source becomes a sub-folder (images/<source>/...), so accuracy_analysis.py reports recall per
source with --group-by dir. Ball classes are mapped to the one class "ball".

Inputs (repeat any of them):
  --coco "NAME=ANNOTATIONS.json:IMAGE_DIR:Class A,Class B"
        any COCO-format set; keeps the listed category names. Examples:
          COCO val2017:   "coco=instances_val2017.json:val2017:sports ball"
          Open Images V7 exported to COCO with FiftyOne (see below):
                          "openimages=oi_export/labels.json:oi_export/data:Football,Rugby ball,Volleyball (Ball),Ball"
  --roboflow "NAME=PATH"   or just   --roboflow PATH   (NAME = folder name)
        If NAME is a sport (basketball, soccer, american_football, rugby), the dataset is taken as
        balls of that sport only: every box is kept, no class mapping, nothing dropped.
        Otherwise: a Roboflow COCO export: PATH is a split folder with _annotations.coco.json (e.g. dataset/valid),
        the json itself, or the dataset root (then valid/ and test/ are used). Class names are mapped
        to sport groups with SPORT_SYNONYMS (handles duplicates like "Tennis-Ball"/"TennisBall" and
        Turkish names like "futbol topu"); each group becomes its own folder NAME_<group>, so the
        report shows recall per sport. Images containing a ball of an excluded group (--include-groups),
        an ambiguous class, or an unknown class are DROPPED (the model would rightly detect that ball
        and be charged a false positive). Non-ball classes (people, rim, ...) are ignored.
        --map "class name=group" fixes or overrides a mapping.
  --openimages "NAME=DIR"
        an Open Images V7 split as FiftyOne downloads it (no FiftyOne database needed), e.g.
        ~/fiftyone/open-images-v7/validation with data/*.jpg, labels/detections.csv and
        metadata/classes.csv. Classes are mapped with SPORT_SYNONYMS like --roboflow; images with a
        group box (IsGroupOf), a drawing (IsDepiction) or an excluded ball class (tennis, golf,
        cricket) are dropped.
  --yolo "NAME=IMAGE_DIR:LABEL_DIR:0,1"
        YOLO-format set (Roboflow export, Dryad sport-ball set); keeps the listed class ids.

    python prepare_generalization_set.py \
        --coco "coco=coco/annotations/instances_val2017.json:coco/val2017:sports ball" \
        --coco "openimages=oi_export/labels.json:oi_export/data:Football,Rugby ball,Volleyball (Ball),Ball" \
        --yolo "roboflow_football=rf/valid/images:rf/valid/labels:0" \
        --max-per-source 500 --out gen_eval
    python accuracy_analysis/accuracy_analysis.py --data gen_eval/gen_eval.yaml \
        --model "Exp-2.1.1=ONNX/picodet_leakyrelu_2026_10_13.onnx:picodet" --group-by dir --no-corruptions \
        --out gen_report

Getting Open Images V7 as COCO (on a machine with internet; pip install fiftyone):
    import fiftyone.zoo as foz, fiftyone.types as fot
    ds = foz.load_zoo_dataset("open-images-v7", split="validation", label_types=["detections"],
                              classes=["Football", "Rugby ball", "Volleyball (Ball)", "Ball"], max_samples=1000)
    ds.export(export_dir="oi_export", dataset_type=fot.COCODetectionDataset, label_field="ground_truth")

Rules applied (printed per source):
  * images are kept only if they contain at least one ball of the listed classes; images with a
    crowd / group box (COCO iscrowd=1) of a ball class are dropped -- one box over many balls cannot
    be matched fairly;
  * every ball box is kept (only zero-size boxes are removed); --min-box N drops boxes under N px;
  * images are linked (not copied) unless --copy.
Note: open datasets are not always labelled exhaustively. An unlabelled ball the model finds counts
as a false positive, which lowers recall at FPPI=0.05 -- inspect the FP samples before concluding.
"""
import argparse
import json
import os
import random
import shutil
from collections import defaultdict

from PIL import Image

IMG_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# normalised class name -> group. "ignore" = not a ball (box ignored, image kept);
# "ambiguous" = unclear what it is (image dropped unless --map'ped).
SPORT_SYNONYMS = {
    "soccer": "soccer", "soccer ball": "soccer", "soccerball": "soccer", "futbol topu": "soccer",
    "football": "football", "football ball": "football",
    "american football": "american_football", "amerikan futbol topu": "american_football",
    "basketball": "basketball", "basketbol topu": "basketball",
    "volleyball": "volleyball", "voleybol topu": "volleyball",
    "rugbyball": "rugby", "rugby ball": "rugby", "rugby": "rugby",
    "ball": "ball", "balls": "ball", "sport ball": "ball", "sports ball": "ball", "ball orange": "ball",
    "tennis ball": "tennis", "tennisball": "tennis", "tennis": "tennis",
    "volleyball (ball)": "volleyball", "cricket ball": "other_ball", "golf ball": "other_ball",
    "blueball tong": "other_ball", "purpleball tong": "other_ball", "redball tong": "other_ball",
    "rattanball": "other_ball", "qua bong hoi": "other_ball",
    "do": "ambiguous", "xanh": "ambiguous", "0": "ambiguous", "other": "ambiguous", "others": "ambiguous",
    "objects": "ignore", "people": "ignore", "person": "ignore", "player": "ignore", "players": "ignore",
    "referee": "ignore", "goalkeeper": "ignore", "rim": "ignore", "hoop": "ignore", "net": "ignore",
}
BALL_WORDS = ("ball", "topu", "bola", "balon", "pelota", "football", "soccer", "rugby", "basket", "volley", "tennis")
DEFAULT_GROUPS = "basketball,soccer,american_football,rugby"   # target sports only; images with any other ball are dropped
# "football" is ambiguous (soccer or American football depending on the source): it is NOT included until
# you decide, e.g. --map "football=soccer" or --map "football=american_football" (images with it are dropped meanwhile)


def _norm(name):
    return " ".join(name.lower().replace("-", " ").replace("_", " ").split())


def from_roboflow(spec, include_groups, overrides):
    if "=" in spec:
        name, path = spec.split("=", 1)
    else:                                   # just a folder: its name is the source name
        path = spec
        name = os.path.basename(os.path.normpath(spec))
    name = name.strip()
    # folder named after a sport (basketball, soccer, american_football, rugby): the dataset holds
    # only balls of that sport, so EVERY box is kept as that sport's ball -- nothing is dropped
    folder_sport = _norm(name).replace(" ", "_")
    folder_sport = folder_sport if folder_sport in include_groups else None
    if os.path.isdir(path) and not os.path.exists(os.path.join(path, "_annotations.coco.json")):
        # all splits: none of these images were used to train our models
        jsons = [os.path.join(path, sp, "_annotations.coco.json") for sp in ("train", "valid", "test")]
        jsons = [j for j in jsons if os.path.exists(j)]
        if not jsons:
            raise SystemExit(f"[{name}] no train/, valid/ or test/ split with _annotations.coco.json under {path}")
    else:
        jsons = [path if path.endswith(".json") else os.path.join(path, "_annotations.coco.json")]
    syn = dict(SPORT_SYNONYMS)
    syn.update({_norm(k): v for k, v in overrides.items()})
    groups = defaultdict(list)
    stats = defaultdict(int)
    class_table = {}
    for j in jsons:
        d = json.load(open(j))
        img_dir = os.path.dirname(os.path.abspath(j))
        cat_group = {}
        for c in d["categories"]:
            n = _norm(c["name"])
            # unknown names: ball-like -> "unknown_ball" (image dropped, name printed so you can --map it);
            # anything else (Team A, goalie, hoop, ...) is not a ball -> ignored
            if folder_sport:
                g = folder_sport
            else:
                g = syn.get(n) or ("unknown_ball" if any(k in n for k in BALL_WORDS) else "ignore")
            cat_group[c["id"]] = g
            class_table[c["name"]] = g
        per_img = defaultdict(list)
        for a in d["annotations"]:
            per_img[a["image_id"]].append(a)
        for im in d["images"]:
            anns = per_img.get(im["id"], [])
            gs = [cat_group[a["category_id"]] for a in anns]
            bad = {g for g in gs if g not in include_groups and g != "ignore"}
            if any(a.get("iscrowd", 0) for a in anns if cat_group[a["category_id"]] in include_groups):
                stats["dropped: crowd box"] += 1
                continue
            if bad:
                stats["dropped: contains " + "/".join(sorted(bad))] += 1
                continue
            balls = [(a["bbox"], cat_group[a["category_id"]]) for a in anns if cat_group[a["category_id"]] in include_groups]
            if not balls:
                stats["dropped: no target ball"] += 1
                continue
            g = max(set(b[1] for b in balls), key=[b[1] for b in balls].count)   # majority group
            groups[g].append((os.path.join(img_dir, im["file_name"]), im.get("width"), im.get("height"),
                              [b[0] for b in balls]))
    if folder_sport:
        print(f"\n[{name}] folder is a sport -> all classes counted as {folder_sport} balls:")
    else:
        print(f"\n[{name}] class mapping (edit with --map \"class name=group\"):")
    for cname, g in sorted(class_table.items(), key=lambda kv: (kv[1], kv[0].lower())):
        flag = "" if g in include_groups or g == "ignore" else "   <- image dropped if present"
        print(f"   {cname:<24} -> {g}{flag}")
    print(f"[{name}] " + ", ".join(f"{k}: {v}" for k, v in sorted(stats.items())))
    if folder_sport:
        return [(name, items, {"_sport": g}) for g, items in sorted(groups.items())]
    return [(f"{name}_{g}", items, {"_sport": g}) for g, items in sorted(groups.items())]


def from_openimages(spec, include_groups, overrides):
    import csv
    name, root = spec.split("=", 1)
    name, root = name.strip(), os.path.expanduser(root)
    det = os.path.join(root, "labels", "detections.csv")
    cls = os.path.join(root, "metadata", "classes.csv")
    img_dir = os.path.join(root, "data")
    for p in (det, cls, img_dir):
        if not os.path.exists(p):
            raise SystemExit(f"[{name}] not found: {p}")
    syn = dict(SPORT_SYNONYMS)
    syn.update({_norm(k): v for k, v in overrides.items()})
    mid2name = {}
    with open(cls, newline="") as f:
        for row in csv.reader(f):
            if len(row) >= 2:
                mid2name[row[0]] = row[1]
    have = {os.path.splitext(fn)[0]: fn for fn in os.listdir(img_dir)}
    per_img = defaultdict(list)
    with open(det, newline="") as f:
        for r in csv.DictReader(f):
            if r["ImageID"] in have:
                per_img[r["ImageID"]].append(r)
    groups, stats, seen = defaultdict(list), defaultdict(int), {}
    for iid, rows in per_img.items():
        balls, bad = [], set()
        for r in rows:
            cname = mid2name.get(r["LabelName"], r["LabelName"])
            g = syn.get(_norm(cname), "ignore")       # Open Images has ~600 classes: unknown = not a ball
            if g == "ignore":
                continue
            seen[cname] = g
            if g not in include_groups:
                bad.add(g)
                continue
            if r.get("IsGroupOf") == "1":
                bad.add("group box")
                continue
            if r.get("IsDepiction") == "1":
                bad.add("drawing")
                continue
            balls.append((float(r["XMin"]), float(r["YMin"]), float(r["XMax"]), float(r["YMax"]), g))
        if bad:
            stats["dropped: contains " + "/".join(sorted(bad))] += 1
            continue
        if not balls:
            continue
        p = os.path.join(img_dir, have[iid])
        with Image.open(p) as im:
            W, H = im.size
        boxes = [[x1 * W, y1 * H, (x2 - x1) * W, (y2 - y1) * H] for x1, y1, x2, y2, _ in balls]
        g = max(set(b[4] for b in balls), key=[b[4] for b in balls].count)
        groups[g].append((p, W, H, boxes))
    print(f"\n[{name}] ball classes found: " + ", ".join(f"{k} -> {v}" for k, v in sorted(seen.items())))
    print(f"[{name}] {len(have)} images on disk; " + (", ".join(f"{k}: {v}" for k, v in sorted(stats.items())) or "none dropped"))
    return [(f"{name}_{g}", items, {"_sport": g}) for g, items in sorted(groups.items())]


def _split_spec(spec, n_parts):
    name, rest = spec.split("=", 1)
    parts = rest.split(":")
    if len(parts) > n_parts:                       # a Windows drive letter or ':' inside a path
        parts = [":".join(parts[:len(parts) - n_parts + 1])] + parts[len(parts) - n_parts + 1:]
    return name.strip(), parts


def from_coco(spec):
    name, (ann, img_dir, cats) = _split_spec(spec, 3)
    want = {c.strip().lower() for c in cats.split(",") if c.strip()}
    with open(ann) as f:
        d = json.load(f)
    cat_ids = {c["id"] for c in d["categories"] if c["name"].lower() in want}
    missing = want - {c["name"].lower() for c in d["categories"]}
    if missing:
        print(f"[{name}] WARNING: categories not found in {ann}: {sorted(missing)}")
    imgs = {i["id"]: i for i in d["images"]}
    per_img, crowd = defaultdict(list), set()
    for a in d["annotations"]:
        if a["category_id"] not in cat_ids:
            continue
        if a.get("iscrowd", 0):
            crowd.add(a["image_id"])
            continue
        per_img[a["image_id"]].append(a["bbox"])
    out = []
    for iid, boxes in per_img.items():
        if iid in crowd:
            continue
        im = imgs[iid]
        out.append((os.path.join(img_dir, im["file_name"]), im.get("width"), im.get("height"), boxes))
    return name, out, {"dropped_crowd_images": len(crowd & set(per_img))}


def from_yolo(spec):
    name, (img_dir, lbl_dir, ids) = _split_spec(spec, 3)
    keep = {int(x) for x in ids.split(",") if x.strip()}
    out = []
    for fn in sorted(os.listdir(img_dir)):
        if not fn.lower().endswith(IMG_EXT):
            continue
        lp = os.path.join(lbl_dir, os.path.splitext(fn)[0] + ".txt")
        if not os.path.exists(lp):
            continue
        rows = [l.split() for l in open(lp) if l.strip()]
        rows = [r for r in rows if int(float(r[0])) in keep and len(r) >= 5]
        if not rows:
            continue
        p = os.path.join(img_dir, fn)
        with Image.open(p) as im:
            W, H = im.size
        boxes = [[(float(cx) - float(w) / 2) * W, (float(cy) - float(h) / 2) * H, float(w) * W, float(h) * H]
                 for _, cx, cy, w, h, *_ in rows]
        out.append((p, W, H, boxes))
    return name, out, {}


def dhash(path):
    """64-bit difference hash: robust to resizing / re-encoding, so the same frame uploaded to two
    Roboflow datasets (often at different sizes) gets (almost) the same hash."""
    import numpy as np
    with Image.open(path) as im:
        g = np.asarray(im.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = (g[:, 1:] > g[:, :-1]).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


def _hamming_min(h, pool):
    """smallest Hamming distance between hash h and an array of hashes (numpy uint64)"""
    import numpy as np
    if not len(pool):
        return 64
    x = np.bitwise_xor(pool, np.uint64(h))
    return int(np.unpackbits(x.view(np.uint8).reshape(-1, 8), axis=1).sum(1).min())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--coco", action="append", default=[], metavar="NAME=ANN.json:IMG_DIR:CAT,CAT")
    ap.add_argument("--yolo", action="append", default=[], metavar="NAME=IMG_DIR:LBL_DIR:ID,ID")
    ap.add_argument("--roboflow", action="append", default=[], metavar="NAME=PATH")
    ap.add_argument("--openimages", action="append", default=[], metavar="NAME=DIR")
    ap.add_argument("--include-groups", default=DEFAULT_GROUPS,
                    help="ball groups to evaluate (--roboflow); images with other ball groups are dropped")
    ap.add_argument("--map", action="append", default=[], metavar="CLASS NAME=GROUP",
                    help="override a class mapping, e.g. --map \"football=soccer\" or --map \"do=other_ball\"")
    ap.add_argument("--min-image-side", type=int, default=0,
                    help="drop images whose shorter side is below this (e.g. 320 to skip 224x224 thumbnails)")
    ap.add_argument("--max-per-source", type=int, default=0, help="random sample per source (0 = all)")
    ap.add_argument("--by-sport", action="store_true",
                    help="merge all sources into one folder per sport (images/soccer, images/basketball, ...)")
    ap.add_argument("--max-per-sport", type=int, default=0,
                    help="with --by-sport: random sample per sport after merging, to balance the sports (0 = all)")
    ap.add_argument("--balance", action="store_true",
                    help="with --by-sport: give every sport the SAME number of images (= the smallest sport), "
                         "so no sport dominates the overall recall")
    ap.add_argument("--no-dedupe", action="store_true",
                    help="keep near-duplicate images (by default the same frame found in two datasets is kept once)")
    ap.add_argument("--dup-distance", type=int, default=4,
                    help="max Hamming distance (of 64 bits) for two images to count as duplicates")
    ap.add_argument("--exclude-like", nargs="+", default=[], metavar="DIR",
                    help="folders of YOUR training/validation images: generalization images that match any of "
                         "them are dropped, so the test never contains frames the model was trained on")
    ap.add_argument("--min-box", type=float, default=0.0,
                    help="drop ball boxes smaller than this (px, original image); default 0 = keep every ball")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--copy", action="store_true", help="copy images instead of symlinking")
    ap.add_argument("--out", default="gen_eval")
    a = ap.parse_args()
    if a.balance and not a.by_sport:
        a.by_sport = True                                    # balancing only makes sense per sport
    if not (a.coco or a.yolo or a.roboflow or a.openimages):
        ap.error("give at least one --coco, --yolo, --roboflow or --openimages source")
    include = {g.strip() for g in a.include_groups.split(",") if g.strip()}
    overrides = dict(m.split("=", 1) for m in a.map)
    sources = [from_coco(s) for s in a.coco] + [from_yolo(s) for s in a.yolo]
    for s in a.roboflow:
        sources += from_roboflow(s, include, overrides)
    for s in a.openimages:
        sources += from_openimages(s, include, overrides)
    import numpy as np
    rng = random.Random(a.seed)
    sources = [(n, (rng.sample(it, a.max_per_source) if a.max_per_source and len(it) > a.max_per_source else it), ex)
               for n, it, ex in sources]

    # ---- drop images that match YOUR training data, then near-duplicates across all sources
    excl = np.zeros(0, np.uint64)
    if a.exclude_like:
        hs = []
        for d in a.exclude_like:
            for dp, _, fns in os.walk(os.path.expanduser(d)):
                for fn in fns:
                    if fn.lower().endswith(IMG_EXT):
                        try:
                            hs.append(dhash(os.path.join(dp, fn)))
                        except OSError:
                            pass
        excl = np.array(hs, np.uint64)
        print(f"\nhashed {len(excl)} of your own images to exclude")
    kept_hashes = np.zeros(0, np.uint64)
    dedup_stats = defaultdict(lambda: [0, 0])          # source -> [matched your data, duplicate]
    cleaned = []
    for name, items, extra in sources:
        keep_items = []
        for it in items:
            if not os.path.exists(it[0]):
                keep_items.append(it)                    # reported as missing below
                continue
            h = dhash(it[0])
            if bin(h).count("1") < 6 or bin(h).count("1") > 58:   # almost featureless image: hash not reliable
                keep_items.append(it)
                continue
            if len(excl) and _hamming_min(h, excl) <= a.dup_distance:
                dedup_stats[name][0] += 1
                continue
            if not a.no_dedupe and _hamming_min(h, kept_hashes) <= a.dup_distance:
                dedup_stats[name][1] += 1
                continue
            kept_hashes = np.append(kept_hashes, np.uint64(h))
            keep_items.append(it)
        cleaned.append((name, keep_items, extra))
    sources = cleaned

    # ---- optionally merge sources per sport and balance
    if a.by_sport:
        merged = defaultdict(list)
        for name, items, extra in sources:
            merged[extra.get("_sport", name)] += items
        sources = []
        cap = a.max_per_sport
        if a.balance:
            sizes = {sp: len(it) for sp, it in merged.items()}
            print("\nimages per sport before balancing: " + ", ".join(f"{k}={v}" for k, v in sorted(sizes.items())))
            empty = [sp for sp, n in sizes.items() if n == 0]
            if empty:
                print(f"WARNING: no images for {', '.join(empty)} -- left out of the test set")
                for sp in empty:
                    merged.pop(sp)
                sizes = {sp: n for sp, n in sizes.items() if n}
            smallest = min(sizes.values())
            cap = min(cap, smallest) if cap else smallest
            print(f"balancing: every sport sampled to {cap} images")
            if smallest < 50:
                print(f"WARNING: the smallest sport has only {smallest} images -- balancing to that wastes the other "
                      f"sports; add more data for it, or drop it with --include-groups")
        for sport, items in sorted(merged.items()):
            if cap and len(items) > cap:
                items = rng.sample(items, cap)
            sources.append((sport, items, {}))

    coco = {"images": [], "annotations": [], "categories": [{"id": 1, "name": "ball"}]}
    iid = aid = 0
    report = []
    for name, items, extra in sources:
        extra = {k: v for k, v in extra.items() if not k.startswith("_")}
        dst_dir = os.path.join(a.out, "images", name)
        os.makedirs(dst_dir, exist_ok=True)
        n_img = n_box = n_small = n_missing = n_lowres = 0
        sides = []
        for src, W, H, boxes in items:
            if not os.path.exists(src):
                n_missing += 1
                continue
            if not W or not H:
                with Image.open(src) as im:
                    W, H = im.size
            if min(W, H) < a.min_image_side:
                n_lowres += 1
                continue
            keep = [b for b in boxes if min(b[2], b[3]) > 0 and min(b[2], b[3]) >= a.min_box]   # only empty boxes go
            n_small += len(boxes) - len(keep)
            if not keep:
                continue
            iid += 1
            fn = f"{name}_{iid:06d}{os.path.splitext(src)[1].lower()}"
            dst = os.path.join(dst_dir, fn)
            if not os.path.exists(dst):
                shutil.copy2(src, dst) if a.copy else os.symlink(os.path.abspath(src), dst)
            coco["images"].append({"id": iid, "file_name": f"{name}/{fn}", "width": W, "height": H})
            for x, y, w, h in keep:
                aid += 1
                coco["annotations"].append({"id": aid, "image_id": iid, "category_id": 1, "bbox": [x, y, w, h],
                                            "area": w * h, "iscrowd": 0})
            n_img += 1
            n_box += len(keep)
            sides.append(min(W, H))
        if n_lowres:
            extra = dict(extra, dropped_low_res=n_lowres)
        if sides:
            extra = dict(extra, median_short_side=int(sorted(sides)[len(sides) // 2]))
        report.append((name, n_img, n_box, n_small, n_missing, extra))

    with open(os.path.join(a.out, "annotations.json"), "w") as f:
        json.dump(coco, f)
    root = os.path.abspath(a.out)
    with open(os.path.join(a.out, "gen_eval.yaml"), "w") as f:
        f.write(f"path: {root}\ntrain: images\nval: images\nnames:\n  0: ball\nannotations:\n  val: annotations.json\n")
    print(f"\n{'source':<22}{'images':>8}{'balls':>8}{'tiny dropped':>14}{'missing files':>15}  other")
    for name, ni, nb, ns, nm, extra in report:
        print(f"{name:<22}{ni:>8}{nb:>8}{ns:>14}{nm:>15}  {extra or ''}")
    if dedup_stats:
        print("\nremoved before sampling:  source: matched your own images / duplicate of another image")
        for n, (m, d) in dedup_stats.items():
            print(f"   {n}: {m} / {d}")
    print(f"\nwrote {a.out}/gen_eval.yaml, annotations.json, images/<source>/ "
          f"({len(coco['images'])} images, {len(coco['annotations'])} balls)")


if __name__ == "__main__":
    main()
