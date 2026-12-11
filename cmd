python picodet_esnet_tiny.py --data dataset.yaml --preset t1 --se none --epochs 80 --batch 64 --lr0 0.01 --device 0 --project runs/SE_exp --name exp3_noSE_80e
python picodet_esnet_tiny.py --data dataset.yaml --preset t1 --se tail --epochs 80 --batch 64 --lr0 0.01 --device 0 --project runs/SE_exp --name exp3_SEtail_80e
python picodet_esnet_tiny.py --data dataset.yaml --preset t1 --se pa   --epochs 80 --batch 64 --lr0 0.01 --device 0 --project runs/SE_exp --name exp3_pixelgate_80e

PICODET_GEN_AUG=1 python picodet_esnet_small.py --data <your train yaml> --weights <best-epoch checkpoint> --neck 64 --epochs 80 --lr0 0.03 --batch 64 --device 0
