# RCPT: Towards Reliable Confidence Post-Training in Object Detection

**Paper:** [RCPT: Towards Reliable Confidence Post-Training in Object Detection](https://arxiv.org/abs/2612.05020)  
**PDF:** [arXiv:2612.05020](https://arxiv.org/pdf/2612.05020)

## Overview
![Qualitative illustration of reliable confidence](assets/Fig1.png)
Confidence scores are fundamental to object detection, governing how predictions are ranked, filtered, and used by downstream applications. However, conventional detector training primarily focuses on classification and localization, without explicitly ensuring that confidence scores reflect the actual probability of prediction correctness. This can lead to unreliable confidence estimates and insufficient discrimination between true positives (TPs) and false positives (FPs), limiting both detection performance and downstream decision-making.

**Reliable Confidence Post-Training (RCPT)** is a general post-training framework for improving confidence reliability and detection performance in existing object detection systems. It can be applied to diverse detector architectures, detection tasks, and sensing modalities, making reliable confidence learning a transferable component of modern detection pipelines. 

We validate RCPT across a broad range of detection scenarios, including conventional 2D object detection, open-vocabulary detection, infrared small target detection, multispectral detection, and radar-camera 3D object detection. Extensive experiments demonstrate its broad applicability and consistent improvements in confidence quality, while preserving or enhancing detection performance.

Notably, RCPT requires **no architectural modifications** and updates only confidence-related parameters during post-training. It preserves the original detection and inference procedures, introducing **zero additional inference-time overhead**.

## Method Overview

RCPT combines inference-aligned supervision from the greedy path with complementary correctness supervision from random paths. Path-specific confidence losses are aggregated to post-train the detector.

![Overview of the RCPT framework](assets/Fig2.png)

## Available Implementations

To facilitate reproducibility and provide practical reference implementations, we release the core RCPT implementations for four representative object detector architectures:

- **YOLOv5** — anchor-based one-stage detector
- **YOLO26** — anchor-free one-stage detector
- **Faster R-CNN** — anchor-based two-stage detector
- **Deformable DETR** — end-to-end query-based detector

These implementations illustrate how RCPT is incorporated into different detection architectures while preserving the core optimization framework.

We are continuously refining the architecture-specific implementations of RCPT to further improve the performance and engineering efficiency. The figure below presents the current performance across different detector architectures and tasks. We will continue updating the implementations as further optimizations are made.

![Current_Performance](assets/current_performance.png)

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
