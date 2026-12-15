# PicoDet Ball Detection

This repository contains three customized PicoDet models for single-class ball detection.

The implementation uses a custom **ESNet backbone** with detection strides 8 and 16 only. Three model configurations, Exp 2.1.1, Exp 5.1, and Exp 5.2, are maintained separately for training, evaluation, and ONNX export.

All configurations use an input resolution of 320 × 480 and support a single detection class: ball.

The models have been exported to ONNX and shared with the Nikon. All have also been evaluated on the Target hardware.

## Model Comparison

The official PicoDet-S-320 configuration is used as the baseline for comparison.

| Parameter | Official PicoDet-S-320 | Exp 2.1.1 | Exp 5.1 | Exp 5.2 | Notes |
|---|---|---|---|---|---|
| Architecture | PicoDet | PicoDet | PicoDet | PicoDet | Same detection framework |
| Input resolution | 320 × 320 | 320 × 480 | 320 × 480 | 320 × 480 | Custom models use a wider input |
| Backbone | ESNet-S | ESNet (custom) | Wide ESNet (custom) | Wide ESNet (custom) | Custom backbone in all experiments |
| Backbone output stages | 3 | 2 | 2 | 2 | Custom models drop the last backbone stage |
| Backbone output channels | [96, 192, 384] | [96, 192] | [128, 256] | [64, 256] | Exp 5.1 and 5.2 use channels in multiples of 16/32 |
| Backbone blocks (stride 8 / 16) | - | 3 / 7 | 2 / 4 | 2 / 4 | Exp 5.1 and 5.2 use fewer, wider blocks |
| SE blocks | All blocks | All blocks | Last 2 blocks | Last 2 blocks | SE reduced in Exp 5.1 and 5.2 for target hardware |
| Neck | CSP-PAN | CSP-PAN | CSP-PAN | CSP-PAN | Same neck architecture |
| CSP-PAN output channels | 96 | 64 | 64 | 64 | Custom models use fewer neck channels |
| Detection head | 2 stacked convs | 1 conv | 1 conv | 1 conv | Slim head in all experiments |
| Detection strides | [8, 16, 32, 64] | [8, 16] | [8, 16] | [8, 16] | Custom models keep only the small strides |
| Activation | HardSwish | LeakyReLU | LeakyReLU | LeakyReLU | LeakyReLU for target hardware compatibility |
| Number of classes | 80 | 1 | 1 | 1 | Custom models detect only one class |
| Target class | COCO classes | ball | ball | ball | Single-class detection |
| Preprocessing | RGB | RGB | RGB | RGB | Same color order |
| Training epochs | 300 | 300 | 300 | 300 | Same training duration |
| Parameters | 0.99M | 0.29M | 0.31M | 0.28M | Custom models are smaller |
| GFLOPs | 0.73 | 0.60 | 0.71 | 0.57 | Custom model values measured at 320 × 480 |
| Recall | N/A | 91.32% | 85.95% | 82.23% | Evaluated on the ball detection dataset |
| Target hardware latency | N/A | 2.9 ms | 2.332 ms | 2.224 ms | Measured on target hardware |
| GFL | N/A | Yes | Yes | Yes | GFL box decoding is included in the ONNX of all custom models |


## Repository Structure

```text
Picodet_src_code/
├── picodet_esnet_small.py
├── picodet_esnet_wide_network.py
├── picodet_common.py
├── picodet_activation.py
├── picodet_letterbox.py
├── export_onnx.py
├── picodet_eval.py
├── picodet_eval_onnx.py
├── dataset.yaml
├── dataset_eval.yaml
├── environment.yml
├── requirements.txt
└── README.md
```

## Configuration Files

The repository contains three experiment configurations:

| Configuration | Description |
|---|---|
| `picodet_esnet_small.py` | ESNet with stage channels 96 / 192, SE in all blocks and two detection levels |
| `picodet_esnet_wide_network.py --variant 5.1` | Wide ESNet with stage channels 128 / 256, SE in the last 2 blocks and two detection levels |
| `picodet_esnet_wide_network.py --variant 5.2` | Wide ESNet with stage channels 64 / 256, SE in the last 2 blocks and two detection levels |

## Environment Setup

The environment uses Python 3.10 and the CUDA 12.8 build of PyTorch.

Create the environment with conda:

```bash
conda env create -f environment.yml
conda activate ball_det
```

Or install with pip:

```bash
pip install -r requirements.txt
```

For a CPU-only machine, remove the `--extra-index-url` line from the requirements before installing.

Run all commands from the `Picodet_src_code` folder.

## Dataset

The models use the COCO annotation format.

Update the dataset root (`path`), image folders, and annotation files in `dataset.yaml` (training) and `dataset_eval.yaml` (evaluation) before training. All paths are relative to the yaml file.

The dataset contains one detection class:

```text
ball
```

## Training

Train Exp 2.1.1:

```bash
python picodet_esnet_small.py --name exp_2_1_1
```

Train Exp 5.1:

```bash
python picodet_esnet_wide_network.py --variant 5.1 --gen-aug --name exp_5_1
```

Train Exp 5.2:

```bash
python picodet_esnet_wide_network.py --variant 5.2 --gen-aug --name exp_5_2
```

## ONNX Export

Export Exp 2.1.1:

```bash
python export_onnx.py \
    --arch small \
    --weights <model_path> \
    --out exp_2_1_1_picodet.onnx
```

Export Exp 5.1:

```bash
python export_onnx.py \
    --arch wide \
    --weights <model_path> \
    --out exp_5_1_picodet.onnx
```

Export Exp 5.2:

```bash
python export_onnx.py \
    --arch wide \
    --weights <model_path> \
    --out exp_5_2_picodet.onnx
```

## Target Hardware Results

All exported models were shared with Nikon and evaluated on the target hardware.

| Metric | Exp 2.1.1 | Exp 5.1 | Exp 5.2 |
|---|---:|---:|---:|
| Recall | 91.32% | 85.95% | 82.23% |
| Parameters | 0.29M | 0.31M | 0.28M |
| GFLOPs | 0.60 | 0.71 | 0.57 |
| Hardware latency | 2.9 ms | 2.332 ms | 2.224 ms |

## Model Output Shapes

| Configuration | Output Shape |
|---|---:|
| Exp 2.1.1 | [1, 3000, 5] |
| Exp 5.1 | [1, 3000, 5] |
| Exp 5.2 | [1, 3000, 5] |
