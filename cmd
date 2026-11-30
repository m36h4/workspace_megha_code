python prepare_generalization_set.py --roboflow "rf_balls=path/to/roboflow_dataset" --out gen_eval
python accuracy_analysis/accuracy_analysis.py --data gen_eval/gen_eval.yaml \
    --model "Exp-2.1.1=ONNX/picodet_leakyrelu_2026_10_13.onnx:picodet" \
    --model "Exp-3=ONNX/picodet_t1_1118.onnx:picodet" \
    --group-by dir --no-corruptions --out gen_report
pip install -U roboflow

roboflow --api-key 'V5bHOS1YRTecmiOky6GY' --workspace 'retailpoc' search --export --format 'coco' --dataset 'dataset_generalization' --location ./dataset -- '*'
