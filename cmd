python picodet_esnet_tiny.py --data dataset.yaml --preset t1 --se none --epochs 80 --batch 64 --lr0 0.01 --device 0 --project runs/SE_exp --name exp3_noSE_80e
python picodet_esnet_tiny.py --data dataset.yaml --preset t1 --se tail --epochs 80 --batch 64 --lr0 0.01 --device 0 --project runs/SE_exp --name exp3_SEtail_80e
python picodet_esnet_tiny.py --data dataset.yaml --preset t1 --se pa   --epochs 80 --batch 64 --lr0 0.01 --device 0 --project runs/SE_exp --name exp3_pixelgate_80e

PICODET_GEN_AUG=1 python picodet_esnet_small.py --data <your train yaml> --weights <best-epoch checkpoint> --neck 64 --epochs 80 --lr0 0.03 --batch 64 --device 0

python picodet_esnet_aligned.py --preset a1 --se tail --save-untrained ONNX/aligned/a1_SEtail_untrained.pt
python export_onnx.py --weights ONNX/aligned/a1_SEtail_untrained.pt --arch esnet_aligned --out ONNX/aligned/a1_SEtail_untrained.onnx
https://nikonglobal.sharepoint.com/:p:/s/Teams_1000369/cQowsonuBN8pQKWHMz10kQFSEgUD1N68T1cVAugOaelawQcBOw?OR=TEAMS-WEB.p2p_ns.rwc&wdExp=TEAMS-TREATMENT&CT=1797349857631&web=1&TeamsCID=5e493500-4a33-4c18-8dba-825fa8bc3ce2&isSPOFile=1&xsdata=MDV8MDJ8fGNkODcwMzc4MDcyZDQzZGFhYTFmMDhkZjVhYmY2NDMwfDE4OWRlNzM3YzkzYTRmNWE4YjY4NmY0Y2E5OTQxOTEyfDB8MHw2MzkzMjk0NTAxNzYwNjQwMzF8VW5rbm93bnxWR1ZoYlhOVFpXTjFjbWwwZVZObGNuWnBZMlY4ZXlKRFFTSTZJbFJsWVcxelgwRlVVRk5sY25acFkyVmZVMUJQVEU5R0lpd2lWaUk2SWpBdU1DNHdNREF3SWl3aVVDSTZJbGRwYmpNeUlpd2lRVTRpT2lKUGRHaGxjaUlzSWxkVUlqb3hNWDA9fDF8TDJOb1lYUnpMekU1T21Ga01qUTJORGhqTFRFM01HWXROR0V4WlMwNE9XRm1MVE0yTldOaE5XSTROelppWmw5a016UTNZVE5qTWkxbE1UVXlMVFJsT1dNdFlUWTFZUzAxWmprNU5HSTFNalZsTlRCQWRXNXhMbWRpYkM1emNHRmpaWE12YldWemMyRm5aWE12TVRjNU56TTBPREl4TnpJeU1BPT18OWY2ZjQyYzM5NDM1NDY2YjIwZWQwOGRmNWFiZjY0MmZ8ZjEzYTcxMDJiNjI0NDY2YTlkZmU5MTM2OWU1OTZiN2I%3D&sdata=OVlPUHI4cFphOFI4VGQ2QnFvc2IyMzcrSEFlOFF3RkRtaldCdGlVbTRiYz0%3D&ovuser=189de737-c93a-4f5a-8b68-6f4ca9941912%2Cmeghasha%40hcltech.com&clickparams=eyJBcHBOYW1lIjoiVGVhbXMtV2ViIiwiQXBwVmVyc2lvbiI6IjE0MTUvMjYxMTMwMDg3MTUiLCJIYXNGZWRlcmF0ZWRVc2VyIjpmYWxzZX0%3D&linkOpenTime=1797349857655
python picodet_esnet_aligned.py --preset a3 --se tail --save-untrained ONNX/aligned/a3_SEtail_untrained.pt
python export_onnx.py --weights ONNX/aligned/a3_SEtail_untrained.pt --arch esnet_aligned --out ONNX/aligned/a3_SEtail_untrained.onnx

PICODET_GEN_AUG=1 python picodet_esnet_aligned.py --data dataset.yaml --preset a1 --se tail \
  --epochs 300 --batch 64 --lr0 0.1 --warmup-epochs 3 --device 0 --project runs --name a1_SEtail_genaug

PICODET_GEN_AUG=1 python picodet_esnet_aligned.py --data dataset.yaml --preset a3 --se tail \
  --epochs 300 --batch 64 --lr0 0.1 --warmup-epochs 3 --device 0 --project runs --name a3_SEtail_genaug

PICODET_GEN_AUG=1 python picodet_esnet_aligned.py --data dataset.yaml --resume runs/a1_SEtail_genaug/weights/last.pt \
  --epochs 300 --batch 64 --lr0 0.1 --device 0
