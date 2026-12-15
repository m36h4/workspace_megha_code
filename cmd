python picodet_esnet_tiny.py --data dataset.yaml --preset t1 --se none --epochs 80 --batch 64 --lr0 0.01 --device 0 --project runs/SE_exp --name exp3_noSE_80e
python picodet_esnet_tiny.py --data dataset.yaml --preset t1 --se tail --epochs 80 --batch 64 --lr0 0.01 --device 0 --project runs/SE_exp --name exp3_SEtail_80e
python picodet_esnet_tiny.py --data dataset.yaml --preset t1 --se pa   --epochs 80 --batch 64 --lr0 0.01 --device 0 --project runs/SE_exp --name exp3_pixelgate_80e

PICODET_GEN_AUG=1 python picodet_esnet_small.py --data <your train yaml> --weights <best-epoch checkpoint> --neck 64 --epochs 80 --lr0 0.03 --batch 64 --device 0

https://teams.cloud.microsoft/l/message/19:ad24648c-170f-4a1e-89af-365ca5b876bf_d347a3c2-e152-4e9c-a65a-5f994b525e50@unq.gbl.spaces/1797348217220?context=%7B%22contextType%22%3A%22chat%22%7D
python picodet_esnet_aligned.py --preset a1 --se tail --save-untrained ONNX/aligned/a1_SEtail_untrained.pt
python export_onnx.py --weights ONNX/aligned/a1_SEtail_untrained.pt --arch esnet_aligned --out ONNX/aligned/a1_SEtail_untrained.onnx

python picodet_esnet_aligned.py --preset a3 --se tail --save-untrained ONNX/aligned/a3_SEtail_untrained.pt
python export_onnx.py --weights ONNX/aligned/a3_SEtail_untrained.pt --arch esnet_aligned --out ONNX/aligned/a3_SEtail_untrained.onnx

PICODET_GEN_AUG=1 python picodet_esnet_aligned.py --data dataset.yaml --preset a1 --se tail \
  --epochs 300 --batch 64 --lr0 0.1 --warmup-epochs 3 --device 0 --project runs --name a1_SEtail_genaug

PICODET_GEN_AUG=1 python picodet_esnet_aligned.py --data dataset.yaml --preset a3 --se tail \
  --epochs 300 --batch 64 --lr0 0.1 --warmup-epochs 3 --device 0 --project runs --name a3_SEtail_genaug

PICODET_GEN_AUG=1 python picodet_esnet_aligned.py --data dataset.yaml --resume runs/a1_SEtail_genaug/weights/last.pt \
  --epochs 300 --batch 64 --lr0 0.1 --device 0
