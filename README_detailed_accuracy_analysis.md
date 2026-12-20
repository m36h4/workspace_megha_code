# detailed_accuracy_analysis.py

Detailed accuracy analysis of ONNX ball detectors on the eval set, clean and under extended augmentations.
The script reports results only; it does not rank or select models.

## Files needed (same folder)

`detailed_accuracy_analysis.py`, `accuracy_analysis.py`, `picodet_eval.py`, `picodet_eval_onnx.py`, `picodet_letterbox.py`

## Commands

```bash
# list every augmentation and level (135 conditions; 3 levels each with --quick)
python detailed_accuracy_analysis.py --list-conditions

# full run
python detailed_accuracy_analysis.py --data dataset_eval.yaml \
    --model "Exp-2.1.1=ONNX/picodet_exp2_1_1.onnx:picodet" \
    --model "Exp-5.1=ONNX/picodet_exp5_1.onnx:picodet" \
    --model "Exp-2.15=ONNX/nanodet_exp2_15.onnx:nanodetplus" \
    --extra-data "Nikon=dataset_nikon_filtered.yaml:val" \
    --out detailed_analysis

# faster first pass: 3 levels per augmentation, selected groups only
python detailed_accuracy_analysis.py --data dataset_eval.yaml --model "..." --quick --groups geometry occlusion scene
```

Groups: `blur_noise light_colour camera weather geometry occlusion scene nikon_like`.
`--no-augment` runs the clean analysis only. A stopped run resumes from `--out/cache`.
Use a new `--out` folder (not an old accuracy_analysis folder).

## Augmentations

| Group | Augmentations |
|---|---|
| Blur and noise | Gaussian blur, motion blur, defocus blur, Gaussian noise |
| Light and colour | darker, brighter, lower / higher contrast, gamma, hue shift, less / more saturated, white balance warm / cool, low light (dark + noise) |
| Camera processing | JPEG compression, sharpening, resolution loss, vignetting |
| Weather and lighting | fog / haze, rain streaks, hard shadow, sun / floodlight glare |
| Geometry | zoom out (smaller balls), mosaic 2x2 / 3x3, ball at image edge (partly cut), rotation, horizontal flip |
| Occlusion | 25-75% of every ball covered by a patch of the same scene |
| Scene content | extra real balls pasted, small balls pasted (24 to 8 px), ball-like distractors (FP test) |
| Nikon-like | ball size, colour / tone, and both, set from the measured Nikon vs eval-set statistics |

Labels move with geometric augmentations. A ball cut by the border stays labelled if at least 50% is visible; otherwise it becomes an ignore region. Pasted balls are labelled. All random augmentations are seeded per image, so every model sees the same images. Samples of every augmentation are in `aug_samples/`.

## Outputs (`summary.md`, a CSV per table, charts)

| Section | Content |
|---|---|
| 1 | Clean recall@FPPI=0.05 with 95% CI, operating threshold, TP / FN / FP |
| 2 | Recall at FPPI 0.01 to 0.5 (`charts/froc.png`) |
| 3 | Threshold sensitivity (threshold x0.8 to x1.25) |
| 4 | Score separation: matched-ball scores vs FP scores |
| 5 | Localisation: recall at IoU 0.3 to 0.7, mean IoU, centre error, size ratio |
| 6 | Why balls are missed: low score / inaccurate box / taken by neighbour / not detected |
| 7 | False-positive types: background / poorly placed box / duplicate |
| 8 | Recall by sport, ball size, contrast, sharpness, shape, image brightness, edge position, balls per image; FP/img by sport |
| 9 | Augmentation summary per group: fixed-threshold recall and FP/img, re-tuned recall |
| 10 | Every augmentation and level (`charts/augment_curves.png`, `charts/augment_heatmap.png`) |
| 11 | Largest recall drops per model |
| 12 | Pasted balls: recall by pasted size (`charts/small_ball_curve.png`) |
| 13 | Flip consistency |
| Extra set | Clean results on `--extra-data`, with recall by ball size |

`galleries/`: crops of missed balls and false positives per model, and balls missed by all models.

## Notes

- Fixed threshold = each model's clean recall@FPPI=0.05 threshold, as deployed. Re-tuned = recall@FPPI=0.05 with the threshold re-tuned on the augmented set.
- Clean recall is checked against `picodet_eval.recall_at_fppi` at start-up. A warning is printed if they differ.
- NMS runs on the 2000 best candidates per image (`--nms-topk`). The kept detections are identical to the full NMS for all top-scoring boxes. `--nms-topk 0` gives exactly the accuracy_analysis.py behaviour, but is slower.
- Confidence intervals: Wilson for recall at the fixed threshold, 1000 image-bootstrap resamples (`--boot`) for recall@FPPI.
- Runtime: about (number of models) x 136 passes over the eval set; use `--quick` or `--groups` for a first pass.
