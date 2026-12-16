python RCPT_for_YOLO26.py \
    --repo path_to_your_repo \
    --weights path_to_your_pretrained_weights \
    --data path_to_your_data.yaml \
    --device 0 \
    --batch-size 16 \
    --imgsz 640 \
    --epochs 12 \
    --name your_project_name \
    --exist-ok
