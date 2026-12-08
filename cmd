python picodet_esnet_tiny.py --data dataset.yaml --preset t1 --se none --epochs 80 --batch 64 --lr0 0.01 --device 0 --project runs/SE_exp --name exp3_noSE_80e
python picodet_esnet_tiny.py --data dataset.yaml --preset t1 --se tail --epochs 80 --batch 64 --lr0 0.01 --device 0 --project runs/SE_exp --name exp3_SEtail_80e
python picodet_esnet_tiny.py --data dataset.yaml --preset t1 --se pa   --epochs 80 --batch 64 --lr0 0.01 --device 0 --project runs/SE_exp --name exp3_pixelgate_80e

python prepare_generalization_set.py --roboflow "rf_balls=path/to/roboflow_dataset" --out gen_eval
python accuracy_analysis/accuracy_analysis.py --data gen_eval/gen_eval.yaml \
    --model "Exp-2.1.1=ONNX/picodet_leakyrelu_2026_10_13.onnx:picodet" \
    --model "Exp-3=ONNX/picodet_t1_1118.onnx:picodet" \
    --group-by dir --no-corruptions --out gen_report
pip install -U roboflow

import fiftyone.zoo as foz, fiftyone.types as fot
ds = foz.load_zoo_dataset("open-images-v7", split="validation", label_types=["detections"],
                          classes=["Football", "Rugby ball", "Volleyball (Ball)", "Ball"], max_samples=1000)
ds.export(export_dir="oi_export", dataset_type=fot.COCODetectionDataset, label_field="ground_truth")

python prepare_generalization_set.py \
    --coco "openimages=oi_export/labels.json:oi_export/data:Football,Rugby ball,Volleyball (Ball),Ball" \
    --coco "coco=coco/annotations/instances_val2017.json:coco/val2017:sports ball" \
    --max-per-source 500 --out gen_eval
