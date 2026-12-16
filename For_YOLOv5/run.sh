CUDA_VISIBLE_DEVICES=1 python RCPT_for_YOLOv5.py \
  --weights path_to_your_pretrained weights \
  --data path_to_your_data.yaml \
  --imgsz 640 \
  --batch-size 16 \
  --device 0 \
  --epochs 12 \
  --name your_project_name \
  --exist-ok
