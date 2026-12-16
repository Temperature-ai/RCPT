# RCPT: Towards Reliable Confidence Post-Training in Object Detection

**Paper:** [RCPT: Towards Reliable Confidence Post-Training in Object Detection](https://arxiv.org/abs/2612.05020)  
**PDF:** [arXiv:2612.05020](https://arxiv.org/pdf/2612.05020)

## Overview

Object detectors rely on confidence scores to rank and filter predictions, but these scores do not always reflect the actual correctness of detections. Unreliable confidence makes it difficult to retain true positives (TPs) while suppressing false positives (FPs).

**Reliable Confidence Post-Training (RCPT)** is a general post-training framework for improving the reliability and discriminative ability of a detector's native confidence scores. Given a shared candidate set from a pretrained detector, RCPT constructs a standard greedy path and multiple randomly sampled detection paths. Each path is independently matched against ground-truth objects to obtain path-specific TP/FP labels. These complementary correctness observations are used to optimize native confidence scores with proper scoring rules.

RCPT updates only confidence-related parameters while keeping the detector's localization components frozen. The original inference procedure is retained, introducing **no additional inference-time overhead**.

## Method Overview

RCPT combines inference-aligned supervision from the greedy path with complementary correctness supervision from random paths. Path-specific confidence losses are aggregated to post-train the detector.

![Overview of the RCPT framework](assets/Fig2.png)

## Supported Detector Architectures

The framework is evaluated across four representative detector architectures:

- **YOLOv5** — anchor-based one-stage detector
- **YOLO26** — anchor-free one-stage detector
- **Faster R-CNN** — anchor-based two-stage detector
- **Deformable DETR** — end-to-end query-based detector

## Qualitative Example

The following example illustrates underconfident and overconfident predictions from a base detector, compared with the more reliable predictions after RCPT. All three settings use the same confidence threshold of 0.25.

![Qualitative illustration of reliable confidence](assets/Fig1.png)

## Citation

If you find this work useful, please cite:

```bibtex
@article{zhang2026rcpt,
  title   = {RCPT: Towards Reliable Confidence Post-Training in Object Detection},
  author  = {Zhang, Xiaohan and Xu, Wangping and Bai, Xiaokai and Li, Yiming and Cao, Si-Yuan and Hu, Xiaoxi and Xu, Huang and Shen, Hui-Liang},
  journal = {arXiv preprint arXiv:2612.05020},
  year    = {2026}
}
```
