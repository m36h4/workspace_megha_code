# Ball Detection – Release 2

This release contains the Phase 2 ball detection models, their source code, and common scripts for evaluation and inference.

Two detection frameworks are included: **PicoDet** and **NanoDet-Plus**. All models are single-class (ball), take a 320 × 480 RGB input, and are exported to ONNX for the target hardware.

## Released Models

| Model | Framework | Backbone | Parameters | GFLOPs | Recall | Target hardware latency | ONNX output |
|---|---|---|---:|---:|---:|---:|---:|
| Exp 2.1.1 | PicoDet | ESNet | 0.29M | 0.60 | 91.32% | 2.9 ms | [1, 3000, 5] |
| Exp 5.1 | PicoDet | Wide ESNet | 0.31M | 0.71 | 85.95% | 2.332 ms | [1, 3000, 5] |
| Exp 5.2 | PicoDet | Wide ESNet | 0.28M | 0.57 | 82.23% | 2.224 ms | [1, 3000, 5] |
| Exp 2.6 | NanoDet-Plus | ResNetSmall | 0.21M | 0.50 | 72.93% | 1.88 ms | [1, 3150, 5] |
| Exp 2.15 | NanoDet-Plus | ResNetSmall | 0.45M | 0.85 | 77.07% | 2.178 ms | [1, 3190, 5] |

Recall is measured at FPPI = 0.05 and IoU = 0.4 on the original evaluation set (452 images, 484 balls). Each ONNX output row is `[x1, y1, x2, y2, score]` in 320 × 480 input pixels; NMS is not part of the model.

## Folder Structure

```text
M2_Release/
├── DOC/
│   └── Final_Report.pdf         Release 2 report
└── SRC/
    ├── dataset/
    │   └── Ball_dataset/
    │       ├── annotations/
    │       └── images/
    ├── models/
    │   ├── Picodet_src_code/        PicoDet source code (see its README.md)
    │   └── NanoDetPlus_src_code/    NanoDet-Plus source code (see its README.md)
    ├── scripts/
    │   ├── eval_onnx.py             evaluation of an ONNX model
    │   ├── eval_pt.py               evaluation of a PyTorch checkpoint
    │   ├── infer_onnx.py            inference with an ONNX model
    │   └── infer_pt.py              inference with a PyTorch checkpoint
    ├── weights/
    │   └── ONNX/
    └── README.md
```

All paths are relative to the `SRC` folder, so the release can be copied to any location.

The Release 2 report, with the experiments, results, and analysis, is in `DOC/Final_Report.pdf`.

## Environment

Create the environment from the PicoDet folder:

```bash
conda env create -f models/Picodet_src_code/environment.yml
conda activate ball_det
```

or with pip:

```bash
pip install -r models/Picodet_src_code/requirements.txt
```

The NanoDet-Plus code has its own `requirements.txt`; install it as well to use NanoDet-Plus checkpoints with `eval_pt.py` and `infer_pt.py`.

## Dataset

The dataset uses the COCO annotation format with one class, `ball`. The evaluation scripts read the dataset from `models/Picodet_src_code/dataset_eval.yaml` by default; use `--data` to evaluate another dataset.

## Preprocessing

The scripts apply the same preprocessing as each model's training pipeline, selected with `--model-type`:

| Model type | Models | Color order | Resize |
|---|---|---|---|
| `picodet` | Exp 2.1.1, Exp 5.1, Exp 5.2 | RGB | Aspect ratio kept, image at top-left, padding 114 |
| `nanodetplus` | Exp 2.6, Exp 2.15 | RGB | Aspect ratio kept, image centred, padding 0 |

Both use mean [123.675, 116.28, 103.53] and std [58.395, 57.12, 57.375].

## Evaluation

The evaluation scripts report recall at FPPI = 0.05 (IoU = 0.4), the score threshold for that operating point, and recall per sport. Results are saved to `results.json` and `per_sport.csv`, together with the images with the most errors (green = correct detection, red = false positive, orange = missed ball).

Evaluate an ONNX model:

```bash
python scripts/eval_onnx.py --onnx weights/ONNX/<model>.onnx --model-type picodet --out eval_exp_2_1_1
python scripts/eval_onnx.py --onnx weights/ONNX/<model>.onnx --model-type nanodetplus --out eval_exp_2_6
```

Evaluate a PyTorch checkpoint:

```bash
python scripts/eval_pt.py --weights <model_path> --model-type picodet --arch small --out eval_exp_2_1_1
python scripts/eval_pt.py --weights <model_path> --model-type picodet --arch wide --out eval_exp_5_1
python scripts/eval_pt.py --weights <model_path> --model-type picodet --arch wide --out eval_exp_5_2
python scripts/eval_pt.py --weights <model_path> --model-type nanodetplus --config <config.yml> --out eval_exp_2_6
```

## Inference

Run a model on an image or a folder of images. Boxes are drawn on the images and all detections are saved to `detections.json`.

```bash
python scripts/infer_onnx.py --onnx weights/ONNX/<model>.onnx --model-type picodet --source <images> --out infer_out
python scripts/infer_pt.py --weights <model_path> --model-type picodet --arch small --source <images> --out infer_out
```

Use `--conf` to set the score threshold, for example the threshold printed by the evaluation scripts.

## Model Documentation

Training, ONNX export, and configuration details are described in each model folder:

| Framework | README |
|---|---|
| PicoDet | `models/Picodet_src_code/README.md` |
| NanoDet-Plus | `models/NanoDetPlus_src_code/readme.md` |
