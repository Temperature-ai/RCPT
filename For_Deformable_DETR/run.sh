#!/usr/bin/env bash
# RCPT for Deformable DETR. Each invocation processes one dataset.
# Tested with Python 3.8, torch 2.3.1+cu118, torchvision 0.18.1+cu118,
# numpy 1.23.5, scipy 1.10.1, Pillow 10.4.0, pycocotools 2.0.7, tqdm 4.67.1.
# One-time setup from the RCPT directory with CUDA Toolkit 11.8 and a visible GPU
#   git clone https://github.com/fundamentalvision/Deformable-DETR.git
#   git -C Deformable-DETR checkout 11169a60c33333af00a4849f1808023eba96a931
#   python -m pip install --no-build-isolation ./Deformable-DETR/models/ops
#
# Default locations relative to RCPT
#   Deformable-DETR/          upstream checkout
#   weights/deformable_detr/ trusted {coco,voc,aitod,bdd,neu}.pth baselines
#   data/coco/               annotations/instances_{train,val}2017.json, train2017/, val2017/
#   data/voc/                merged 07+12 JPEGImages/, Annotations/, ImageSets/Main/{trainval,test}.txt
#   data/aitod/              annotations/aitod_{trainval,test}_v1.json, {train,val,test}/images/
#   data/bdd/                downloads/bdd100k_labels_2018.zip and BDD100K/data/images_100k/100k/{train,test}/
#   data/neu/                IMAGES/ and ANNOTATIONS/ (the split is built in)
#   runs/                    one new output directory per run. Allow 39 GB for COCO feature files.
#
# Examples from For_Deformable_DETR
#   ./run.sh coco --check-only
#   GPU=0 ./run.sh bdd --epochs 12 --batch-size 16
#   GPU=0,1,2 ./run.sh aitod --parallel-aitod --extract-workers 12
#   DETR_ROOT=/path/to/Deformable-DETR ./run.sh voc --data-root /path/to/VOC2007 --weights /path/to/voc.pth
#   ./run.sh neu --output /path/to/new_run
#   OUTPUT=/path/to/new_run ./run.sh coco
set -euo pipefail
here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root="$(dirname -- "$here")"
export CUDA_VISIBLE_DEVICES="${GPU-${CUDA_VISIBLE_DEVICES-0}}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-3}" MKL_NUM_THREADS="${MKL_NUM_THREADS:-3}"

dataset=coco
if (( $# )) && [[ $1 != -* ]]; then dataset="$1"; shift; fi
if [[ -n "${OUTPUT:-}" ]]; then set -- --output "$OUTPUT" "$@"; fi
exec "${PYTHON:-python}" -Bu "$here/RCPT_for_Deformable_DETR.py" "$dataset" \
    --detr-root "${DETR_ROOT:-$root/Deformable-DETR}" \
    --data-root "${DATA_ROOT:-$root/data/$dataset}" \
    --weights "${WEIGHTS:-$root/weights/deformable_detr/$dataset.pth}" \
    --epochs "${EPOCHS:-12}" --batch-size "${BATCH_SIZE:-16}" \
    --extract-workers "${EXTRACT_WORKERS:-4}" "$@"

