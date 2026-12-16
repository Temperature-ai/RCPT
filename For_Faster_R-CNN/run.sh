#!/usr/bin/env bash
# RCPT for Faster R-CNN. TorchVision provides the detector, so no checkout is needed.
# Tested on Linux with Python 3.8.20 and CUDA 11.8. In an activated environment run
#   python -m pip install torch==2.3.1 torchvision==0.18.1 --index-url https://download.pytorch.org/whl/cu118
#   python -m pip install numpy==1.23.5 opencv-python-headless==4.10.0.84 pycocotools==2.0.7 tqdm==4.67.1
#
# Default layout relative to RCPT (or set DATA_ROOT and WEIGHTS per invocation)
#   weights/faster_rcnn/  coco.pth, voc.pt, aitod.pt, bdd.pt, neu.pt (full baseline detectors)
#   data/coco/            train2017/, val2017/, annotations/instances_{train,val}2017.json
#   data/voc/             merged 07+12 JPEGImages/, Annotations/, ImageSets/Main/{trainval,test}.txt
#   data/aitod/           {train,val,test}/images/, annotations/aitod_{trainval,test}_v1.json
#   data/bdd/             downloads/bdd100k_labels_2018.zip, BDD100K/data/images_100k/100k/{train,test}/
#   data/neu/             IMAGES/, ANNOTATIONS/ (the 1440/360 split is built in)
#   runs/                 new folder per run, plus a shared cache of fixed boxes and labels
#
# Examples from For_Faster_R-CNN
#   ./run.sh coco --check-only
#   GPU=0 ./run.sh voc --epochs 12
#   GPU=0 ./run.sh aitod --output /path/to/new_run
#   GPU=0,1 ./run.sh bdd --forward-devices 0,1
#   DATA_ROOT=/path/to/NEU-DET WEIGHTS=/path/to/neu.pt ./run.sh neu --check-only
#
# New runs default to 12 epochs. To reproduce the historical cosine schedule,
# use --epochs 10 for COCO, VOC and NEU-DET and --epochs 12 for AI-TOD and BDD100K.
# Selection uses fixed probability metrics and native mAP. Report the six metrics
# under native.metrics in validation/epochNNN.json for the selected epoch.
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname -- "$here")"
export CUDA_VISIBLE_DEVICES="${GPU-${CUDA_VISIBLE_DEVICES-0}}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-4}"

dataset=coco
if (( $# )) && [[ $1 != -* ]]; then dataset="$1"; shift; fi
if [[ -n "${OUTPUT:-}" ]]; then set -- --output "$OUTPUT" "$@"; fi
weights="$root/weights/faster_rcnn/$dataset.pt"
if [[ $dataset == coco ]]; then weights="$root/weights/faster_rcnn/coco.pth"; fi
exec "${PYTHON:-python}" -Bu "$here/RCPT_for_Faster_R-CNN.py" "$dataset" \
    --data-root "${DATA_ROOT:-$root/data/$dataset}" \
    --weights "${WEIGHTS:-$weights}" \
    --epochs "${EPOCHS:-12}" --batch-size "${BATCH_SIZE:-1}" "$@"

