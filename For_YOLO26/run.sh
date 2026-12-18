python RCPT_for_YOLO26.py \
    --weights path_to_your_pretrained_weights.pt \
    --data path_to_your_data.yaml \
    --imgsz 640 \
    --batch-size 16 \
    --workers 8 \
    --device 0 \
    --epochs 12 \
    --project runs/train \
    --name your_project_name \
    
python RCPT_for_YOLO26_o2o.py \
    --weights path_to_your_pretrained_weights.pt \
    --data path_to_your_data.yaml \
    --imgsz 640 \
    --batch-size 16 \
    --workers 8 \
    --device 0 \
    --epochs 12 \
    --project runs/train \
    --name your_project_name \
    --train-path native \
    --behavior-refresh 1
