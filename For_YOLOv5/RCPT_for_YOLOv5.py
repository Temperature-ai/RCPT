
import argparse
import csv
import hashlib
import inspect
import json
import math
import random
import shutil
import sys
import time
from copy import deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from tqdm import tqdm

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def parse_float_list(value, name):
    values = [float(x.strip()) for x in value.split(",") if x.strip()]
    if not values or any((not math.isfinite(x)) or x <= 0 for x in values):
        raise ValueError("{} must contain positive comma-separated values".format(name))
    return values

def xywh_to_xyxy(boxes):
    if boxes.numel() == 0:
        return boxes.reshape(0, 4)
    xy, wh = boxes[:, :2], boxes[:, 2:4]
    return torch.cat((xy - wh / 2, xy + wh / 2), dim=1)

def box_iou_xyxy(box1, box2):
    """Pairwise IoU for xyxy boxes; returns [len(box1), len(box2)]."""
    if box1.numel() == 0 or box2.numel() == 0:
        return box1.new_zeros((box1.shape[0], box2.shape[0]))
    a = box1.float()
    b = box2.float()
    inter_x1 = torch.maximum(a[:, None, 0], b[None, :, 0])
    inter_y1 = torch.maximum(a[:, None, 1], b[None, :, 1])
    inter_x2 = torch.minimum(a[:, None, 2], b[None, :, 2])
    inter_y2 = torch.minimum(a[:, None, 3], b[None, :, 3])
    inter_w = (inter_x2 - inter_x1).clamp_min(0)
    inter_h = (inter_y2 - inter_y1).clamp_min(0)
    inter = inter_w * inter_h
    area_a = (a[:, 2] - a[:, 0]).clamp_min(0) * (a[:, 3] - a[:, 1]).clamp_min(0)
    area_b = (b[:, 2] - b[:, 0]).clamp_min(0) * (b[:, 3] - b[:, 1]).clamp_min(0)
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / union.clamp_min(1e-9)

def get_gt_for_image(targets, image_index, height, width, device):
    rows = targets[targets[:, 0].long() == image_index]
    if rows.numel() == 0:
        return (
            torch.empty((0, 4), device=device, dtype=torch.float32),
            torch.empty((0,), device=device, dtype=torch.long),
        )
    classes = rows[:, 1].long()
    xywh = rows[:, 2:6].float().clone()
    xywh[:, [0, 2]] *= float(width)
    xywh[:, [1, 3]] *= float(height)
    return xywh_to_xyxy(xywh), classes

def clip_boxes_to_shape(boxes, height, width):
    if boxes.numel() == 0:
        return boxes.reshape(0, 4)
    result = boxes.clone()
    result[:, [0, 2]] = result[:, [0, 2]].clamp(0, float(width))
    result[:, [1, 3]] = result[:, [1, 3]].clamp(0, float(height))
    return result

def decode_raw_predictions(raw, head):
    """Decode training-mode Detect outputs; box coordinates are detached during RCPT optimization."""
    if isinstance(raw, tuple) and raw and isinstance(raw[0], (list, tuple)):
        raw = raw[0]
    if not isinstance(raw, (list, tuple)):
        raise RuntimeError(
            "Expected training-mode Detect outputs as a list of feature maps; got {}".format(type(raw))
        )

    boxes_all, obj_all, cls_all = [], [], []
    for level, pred in enumerate(raw):
        if pred.ndim != 5:
            raise RuntimeError(
                "Expected raw [bs,na,ny,nx,no], got {} at level {}".format(tuple(pred.shape), level)
            )
        bs, na, ny, nx, no = pred.shape
        if no != int(head.nc) + 5:
            raise RuntimeError("Detect output width {} != nc+5 ({})".format(no, int(head.nc) + 5))

        yy, xx = torch.meshgrid(
            torch.arange(ny, device=pred.device, dtype=pred.dtype),
            torch.arange(nx, device=pred.device, dtype=pred.dtype),
            indexing="ij",
        )
        grid = torch.stack((xx, yy), -1).view(1, 1, ny, nx, 2) - 0.5
        stride = torch.as_tensor(head.stride[level], device=pred.device, dtype=pred.dtype)
        anchor_pixels = (head.anchors[level].to(device=pred.device, dtype=pred.dtype) * stride)
        anchor_pixels = anchor_pixels.view(1, na, 1, 1, 2)

        # Box coordinates are fixed; only confidence channels receive gradients.
        box_logits = pred[..., :4].detach()
        xy = (box_logits[..., :2].sigmoid() * 2.0 + grid) * stride
        wh = (box_logits[..., 2:4].sigmoid() * 2.0).pow(2) * anchor_pixels
        boxes = torch.cat((xy - wh / 2, xy + wh / 2), dim=-1)

        boxes_all.append(boxes.reshape(bs, -1, 4))
        obj_all.append(pred[..., 4].sigmoid().reshape(bs, -1))
        cls_all.append(pred[..., 5:].sigmoid().reshape(bs, -1, int(head.nc)))

    return torch.cat(boxes_all, 1), torch.cat(obj_all, 1), torch.cat(cls_all, 1)

def enable_rcpt_parameters(model, head):
    """Freeze the detector except the final prediction convolutions; enable gradients only for confidence outputs."""
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    trainable, hooks = [], []
    na, no = int(head.na), int(head.no)
    for conv in head.m:
        if int(conv.out_channels) != na * no:
            raise RuntimeError("Detect output conv has unexpected channel count.")
        conv.weight.requires_grad_(True)
        if conv.bias is not None:
            conv.bias.requires_grad_(True)

        channel_mask = torch.ones(conv.out_channels, device=conv.weight.device, dtype=conv.weight.dtype)
        for anchor_id in range(na):
            channel_mask[anchor_id * no:anchor_id * no + 4] = 0
        weight_mask = channel_mask.view(-1, *([1] * (conv.weight.ndim - 1)))
        hooks.append(conv.weight.register_hook(lambda grad, mask=weight_mask: grad * mask))
        trainable.append(conv.weight)
        if conv.bias is not None:
            hooks.append(conv.bias.register_hook(lambda grad, mask=channel_mask.clone(): grad * mask))
            trainable.append(conv.bias)
    return trainable, hooks

@dataclass
class CandidatePool:
    boxes: torch.Tensor
    scores: torch.Tensor
    classes: torch.Tensor
    class_indices: dict
    local_indices: np.ndarray
    class_counts: dict
    raw_indices: torch.Tensor
    behavior_scores: torch.Tensor

def build_reference_support(
    ref_boxes,
    ref_obj,
    ref_cls_probs,
    current_boxes,
    current_obj,
    current_cls_probs,
    nc,
    support_max_det_per_class,
    behavior_obj=None,
    behavior_cls_probs=None,
):
    """Select fixed membership by frozen-reference confidence, independently per class.

    No confidence threshold is applied here. The STOP action defines an exploratory
    termination rule (not an inclusion probability), while fixed membership avoids a moving
    candidate Support during training.
    """
    ref_conf = ref_obj[:, None] * ref_cls_probs
    current_conf = current_obj[:, None] * current_cls_probs

    behavior_obj = ref_obj if behavior_obj is None else behavior_obj
    behavior_cls_probs = ref_cls_probs if behavior_cls_probs is None else behavior_cls_probs
    behavior_conf = (behavior_obj[:, None] * behavior_cls_probs).detach()
    boxes_parts, scores_parts, class_parts = [], [], []
    raw_parts, behavior_parts = [], []
    class_indices = {}
    class_counts = {}
    offset = 0

    finite_box = torch.isfinite(ref_boxes).all(dim=1) & torch.isfinite(current_boxes).all(dim=1)
    for class_id in range(int(nc)):
        valid = finite_box & torch.isfinite(ref_conf[:, class_id]) & torch.isfinite(current_conf[:, class_id])
        valid_rows = torch.where(valid)[0]
        if valid_rows.numel() == 0:
            class_counts[class_id] = 0
            class_indices[class_id] = np.empty((0,), dtype=np.int64)
            continue

        k = int(valid_rows.numel())
        if support_max_det_per_class > 0:
            k = min(k, int(support_max_det_per_class))
        selected_local = torch.topk(ref_conf[valid_rows, class_id].detach(), k=k, largest=True).indices
        rows = valid_rows[selected_local]

        n = int(rows.numel())
        global_ids = np.arange(offset, offset + n, dtype=np.int64)
        class_indices[class_id] = global_ids
        class_counts[class_id] = n
        offset += n

        raw_parts.append(rows)
        behavior_parts.append(behavior_conf[rows, class_id])
        boxes_parts.append(current_boxes[rows].detach())
        scores_parts.append(current_conf[rows, class_id])
        class_parts.append(torch.full((n,), class_id, device=current_boxes.device, dtype=torch.long))

    if not boxes_parts:
        empty_boxes = current_boxes.new_empty((0, 4))
        # Preserve an autograd connection even for an empty Support so an
        # all-empty batch still produces a valid zero-gradient training loss.
        empty_scores = current_conf.reshape(-1)[:0]
        empty_classes = torch.empty((0,), device=current_boxes.device, dtype=torch.long)
        return CandidatePool(
            empty_boxes, empty_scores, empty_classes, class_indices,
            np.empty((0,), dtype=np.int64), class_counts,
            torch.empty((0,), device=current_boxes.device, dtype=torch.long), empty_scores.detach(),
        )

    boxes = torch.cat(boxes_parts, dim=0).detach()
    scores = torch.cat(scores_parts, dim=0)
    classes = torch.cat(class_parts, dim=0)
    global_to_local = np.full((scores.numel(),), -1, dtype=np.int64)
    offset = 0
    for class_id in range(int(nc)):
        ids = class_indices[class_id]
        if ids.size:
            global_to_local[ids] = np.arange(ids.size, dtype=np.int64)
    return CandidatePool(boxes, scores, classes, class_indices, global_to_local, class_counts,
                         torch.cat(raw_parts), torch.cat(behavior_parts).detach())

def build_class_suppression(pool, nms_iou):
    """Build compact per-class suppression matrices (never a global N x N matrix)."""
    suppressions = {}
    for class_id, ids_np in pool.class_indices.items():
        if ids_np.size == 0:
            suppressions[class_id] = np.zeros((0, 0), dtype=bool)
            continue
        ids = torch.as_tensor(ids_np, device=pool.boxes.device, dtype=torch.long)
        overlaps = box_iou_xyxy(pool.boxes[ids], pool.boxes[ids])
        suppress = (overlaps > float(nms_iou)).detach().cpu().numpy().astype(bool)
        np.fill_diagonal(suppress, True)
        suppressions[class_id] = suppress
    return suppressions

def make_exploration_smoothed_pl_weights(scores, temperature, conf_threshold, exploration_eps, delta=1e-12):
    """Construct fixed PL weights with an additive exploration floor.

    At the initial state, the additive floor makes the normalized weights equal
    to a (1-eps) softmax(base-logits) + eps * Uniform mixture. The same floor is
    kept fixed throughout a path, yielding a genuine PL policy with static
    positive weights and an exactly computable path probability.
    """
    if temperature <= 0:
        raise ValueError("temperature must be > 0")
    if not 0.0 <= exploration_eps < 1.0:
        raise ValueError("exploration_eps must be in [0, 1)")
    candidate_logw = torch.log(scores.clamp_min(delta)) / float(temperature)
    stop_score = scores.new_tensor(float(conf_threshold)).clamp_min(delta)
    stop_logw = torch.log(stop_score) / float(temperature)
    base_logw = torch.cat((candidate_logw, stop_logw.view(1)), dim=0)

    if exploration_eps > 0:
        log_alpha = (
            math.log(exploration_eps)
            - math.log1p(-exploration_eps)
            + torch.logsumexp(base_logw, dim=0)
            - math.log(int(base_logw.numel()))
        )
        log_weights = torch.logaddexp(base_logw, log_alpha)
    else:
        log_weights = base_logw
    return log_weights

@torch.no_grad()
def sample_pl_nms(pool, suppressions, temperature, conf_threshold, exploration_eps, max_det):
    """Exact same PL+STOP/Gumbel/NMS paths, generated from frozen behavior scores.

    No log_prob or score-function surrogate is created. Deleting suppressed
    actions from the exponential-race order is equivalent to sequential PL on
    the surviving active set, including STOP.
    """
    logw = make_exploration_smoothed_pl_weights(
        pool.behavior_scores, temperature, conf_threshold, exploration_eps)
    if not bool(torch.isfinite(logw).all()):
        raise FloatingPointError("Non-finite behavior PL weights.")
    u = torch.rand_like(logw).clamp_(1e-7, 1 - 1e-7)
    order = torch.argsort(logw - torch.log(-torch.log(u)), descending=True).cpu().tolist()
    n = int(pool.scores.numel())
    active = np.ones(n, dtype=bool)
    classes_cpu = pool.classes.cpu().numpy()
    kept, stopped = [], False
    for action in order:
        if action == n:
            stopped = True
            break
        if not active[action]:
            continue
        kept.append(int(action))
        c = int(classes_cpu[action])
        removed = pool.class_indices[c][suppressions[c][int(pool.local_indices[action])]]
        active[removed] = False
        if len(kept) >= max_det:
            break
    return kept, stopped


@torch.no_grad()
def greedy_pool_path(pool, suppressions, conf_threshold, max_det):
    """One deterministic anchor context from the same pre-NMS pool."""
    order = torch.argsort(pool.behavior_scores, descending=True).cpu().tolist()
    active = np.ones(len(order), dtype=bool)
    classes_cpu = pool.classes.cpu().numpy()
    kept = []
    for action in order:
        if float(pool.behavior_scores[action]) <= conf_threshold:
            break
        if not active[action]:
            continue
        kept.append(int(action))
        c = int(classes_cpu[action])
        removed = pool.class_indices[c][suppressions[c][int(pool.local_indices[action])]]
        active[removed] = False
        if len(kept) >= max_det:
            break
    return kept


def match_tp_flags(det_boxes, det_classes, gt_boxes, gt_classes, iou_threshold, clip_shape=None):
    """Class-aware one-to-one matching by descending IoU, independently per path."""
    flags = torch.zeros((det_boxes.shape[0],), dtype=torch.bool, device=det_boxes.device)
    if det_boxes.shape[0] == 0 or gt_boxes.shape[0] == 0:
        return flags

    if clip_shape is not None:
        clip_h, clip_w = clip_shape
        det_boxes = clip_boxes_to_shape(det_boxes, clip_h, clip_w)
        gt_boxes = clip_boxes_to_shape(gt_boxes, clip_h, clip_w)

    ious = box_iou_xyxy(gt_boxes, det_boxes)
    valid = (ious >= float(iou_threshold)) & (gt_classes[:, None] == det_classes[None, :])
    rows, cols = torch.where(valid)
    if rows.numel() == 0:
        return flags

    order = torch.argsort(ious[rows, cols], descending=True).detach().cpu().tolist()
    rows_cpu = rows.detach().cpu().tolist()
    cols_cpu = cols.detach().cpu().tolist()
    used_gt, used_det, matched = set(), set(), []
    for pair_id in order:
        gt_id, det_id = int(rows_cpu[pair_id]), int(cols_cpu[pair_id])
        if gt_id not in used_gt and det_id not in used_det:
            used_gt.add(gt_id)
            used_det.add(det_id)
            matched.append(det_id)
    if matched:
        flags[torch.as_tensor(matched, device=flags.device, dtype=torch.long)] = True
    return flags

def binary_metrics(scores, labels, bins=10):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int32)
    n = len(scores)
    if n == 0:
        return dict(n=0, tp=0, fp=0, ece=1.0, brier=1.0, nll=float("nan"), bias=float("nan"), auroc=0.5, ap=0.0,
                    mean_tp=np.nan, mean_fp=np.nan, gap=np.nan, hist_overlap=1.0)

    ece = 0.0
    bin_ids = np.minimum((np.clip(scores, 0, 1) * bins).astype(int), bins - 1)
    for bin_id in range(bins):
        mask = bin_ids == bin_id
        if mask.any():
            ece += mask.mean() * abs(scores[mask].mean() - labels[mask].mean())
    brier = float(np.mean((scores - labels) ** 2))
    clipped = np.clip(scores, 1e-12, 1 - 1e-12)
    nll = float(np.mean(-labels * np.log(clipped) - (1-labels) * np.log1p(-clipped)))
    bias = float(np.mean(scores - labels))

    n_pos, n_neg = int(labels.sum()), int((1 - labels).sum())
    auroc, ap = 0.5, 0.0
    if n_pos and n_neg:
        order_asc = np.argsort(scores, kind="mergesort")
        sorted_scores = scores[order_asc]
        ranks = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i + 1
            while j < n and sorted_scores[j] == sorted_scores[i]:
                j += 1
            ranks[order_asc[i:j]] = (i + 1 + j) / 2.0
            i = j
        auroc = float((ranks[labels == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))

    if n_pos:
        order_desc = np.argsort(-scores, kind="mergesort")
        sorted_labels = labels[order_desc]
        tp_cum = np.cumsum(sorted_labels == 1)
        fp_cum = np.cumsum(sorted_labels == 0)
        ends = np.r_[np.flatnonzero(np.diff(scores[order_desc]) != 0), n - 1]
        precision = tp_cum[ends] / np.maximum(tp_cum[ends] + fp_cum[ends], 1)
        recall = tp_cum[ends] / n_pos
        ap = float(np.sum(np.diff(np.r_[0.0, recall]) * precision))

    tp_scores, fp_scores = scores[labels == 1], scores[labels == 0]
    hist_tp, _ = np.histogram(tp_scores, bins=100, range=(0, 1))
    hist_fp, _ = np.histogram(fp_scores, bins=100, range=(0, 1))
    if hist_tp.sum() and hist_fp.sum():
        hist_tp = hist_tp / hist_tp.sum()
        hist_fp = hist_fp / hist_fp.sum()
        overlap = float(np.minimum(hist_tp, hist_fp).sum())
    else:
        overlap = float("nan")

    mean_tp = float(tp_scores.mean()) if tp_scores.size else float("nan")
    mean_fp = float(fp_scores.mean()) if fp_scores.size else float("nan")
    return dict(
        n=n, tp=n_pos, fp=n_neg, ece=float(ece), brier=brier, nll=nll, bias=bias, auroc=auroc, ap=ap,
        mean_tp=mean_tp, mean_fp=mean_fp,
        gap=(mean_tp - mean_fp) if n_pos and n_neg else float("nan"),
        hist_overlap=overlap,
    )

@torch.no_grad()
def validate_confidence(
    model, dataloader, device, nc, conf_thres, nms_iou, match_iou, max_det,
    names, ece_bins, non_max_suppression, scale_boxes,
):
    """Evaluate original YOLOv5 post-NMS confidence and classwise TP/FP metrics."""
    model.eval()
    all_scores, all_labels = [], []
    class_scores = {c: [] for c in range(nc)}
    class_labels = {c: [] for c in range(nc)}

    for images, targets, paths, shapes in tqdm(
        dataloader, desc="Val confidence", leave=False, ncols=100
    ):
        images = images.to(device, non_blocking=True).float() / 255.0
        targets = targets.to(device)
        height, width = images.shape[2:]
        output = model(images)
        prediction = output[0] if isinstance(output, (tuple, list)) else output
        detections = non_max_suppression(
            prediction, conf_thres=conf_thres, iou_thres=nms_iou,
            multi_label=(nc > 1), max_det=max_det,
        )

        for image_index, det in enumerate(detections):
            if det is None or len(det) == 0:
                continue
            shape_meta = shapes[image_index]
            if shape_meta is None:
                raise RuntimeError("Validation loader has no original-image shape metadata.")
            original_shape, ratio_pad = shape_meta
            gt_boxes, gt_classes = get_gt_for_image(targets, image_index, height, width, device)
            gt_boxes = scale_boxes((height, width), gt_boxes.clone(), original_shape, ratio_pad)
            det_boxes = scale_boxes((height, width), det[:, :4].clone(), original_shape, ratio_pad)
            det_scores = det[:, 4]
            det_classes = det[:, 5].long()
            tp = match_tp_flags(det_boxes, det_classes, gt_boxes, gt_classes, match_iou)

            scores_np = det_scores.detach().cpu().numpy()
            labels_np = tp.to(torch.int32).cpu().numpy()
            classes_np = det_classes.detach().cpu().numpy()
            all_scores.extend(scores_np.tolist())
            all_labels.extend(labels_np.tolist())
            for class_id, score, label in zip(classes_np.tolist(), scores_np.tolist(), labels_np.tolist()):
                class_scores[int(class_id)].append(float(score))
                class_labels[int(class_id)].append(int(label))

    overall = binary_metrics(all_scores, all_labels, bins=ece_bins)
    per_class = {}
    for class_id in range(nc):
        per_class[class_id] = binary_metrics(class_scores[class_id], class_labels[class_id], bins=ece_bins)
        per_class[class_id]["class_name"] = names[class_id] if class_id < len(names) else str(class_id)

    active = [m for m in per_class.values() if m["n"] > 0]
    both = [m for m in active if m["tp"] > 0 and m["fp"] > 0]
    overall["macro_ece"] = float(np.mean([m["ece"] for m in active])) if active else 1.0
    overall["macro_brier"] = float(np.mean([m["brier"] for m in active])) if active else 1.0
    overall["macro_auroc"] = float(np.mean([m["auroc"] for m in both])) if both else 0.5
    overall["macro_ap"] = float(np.mean([m["ap"] for m in active])) if active else 0.0
    overall["max_class_ece"] = float(max(m["ece"] for m in active)) if active else 1.0
    overall["min_class_ece"] = float(min(m["ece"] for m in active)) if active else 1.0
    overall["n_classes_with_predictions"] = len(active)
    overall["n_classes_with_both_tp_fp"] = len(both)
    overall["macro_nll"] = float(np.mean([m["nll"] for m in active])) if active else float("nan")
    return overall, per_class


@dataclass
class PathObservations:
    image_ids: torch.Tensor
    raw_rows: torch.Tensor
    classes: torch.Tensor
    labels: torch.Tensor
    groups: torch.Tensor
    random_context: torch.Tensor = None


def joint_probability_logits(obj_logits, cls_logits):
    """Exact logit(sigmoid(obj)*sigmoid(cls)), with stable extreme-logit gradients."""
    normalizer = torch.logsumexp(torch.stack((torch.zeros_like(obj_logits), obj_logits, cls_logits)), dim=0)
    return obj_logits + cls_logits - normalizer


def flatten_head_logits(raw, nc):
    obj, cls = [], []
    for p in raw:
        bs = p.shape[0]
        obj.append(p[..., 4].reshape(bs, -1))
        cls.append(p[..., 5:].reshape(bs, -1, nc))
    return torch.cat(obj, 1), torch.cat(cls, 1)


def native_probabilities_for_observations(raw, observations, nc):
    obj, cls = flatten_head_logits(raw, nc)
    a = obj[observations.image_ids, observations.raw_rows]
    b = cls[observations.image_ids, observations.raw_rows, observations.classes]
    p = a.sigmoid() * b.sigmoid()
    return p, joint_probability_logits(a, b)


@torch.no_grad()
def observation_context_diagnostics(observations, scores, logits, nc):
    """Audit label conflicts and report greedy/random risk separately.

    A context conflict is a candidate seen as both TP and FP. It is a diagnostic,
    not proof of harm or benefit. More changed output sets alone are not counted
    as evidence that probability targets became more informative.
    """
    if not len(scores):
        return dict(conflicting_candidate_fraction=0., greedy_FP_promoted_fraction=0.,
                    greedy_TP_demoted_fraction=0., greedy_NLL=float('nan'), random_NLL=float('nan'))
    keys = torch.stack((observations.image_ids, observations.raw_rows, observations.classes),1)
    unique, inverse = torch.unique(keys, dim=0, return_inverse=True)
    n = len(unique)
    count = torch.zeros(n, device=scores.device).scatter_add_(0,inverse,torch.ones_like(scores))
    positive = torch.zeros(n, device=scores.device).scatter_add_(0,inverse,observations.labels.float())
    conflict = (positive>0)&(positive<count)
    random = observations.random_context
    if random is None:
        random = torch.zeros_like(observations.labels)
    def seen(mask):
        result = torch.zeros(n, device=scores.device)
        return result.scatter_add_(0,inverse,mask.float())>0
    greedy_fp = seen((~random)&(~observations.labels))
    greedy_tp = seen((~random)&observations.labels)
    random_tp = seen(random&observations.labels)
    random_fp = seen(random&(~observations.labels))
    errors = F.binary_cross_entropy_with_logits(logits,observations.labels.float(),reduction='none')
    def macro_error(mask):
        terms=[errors[mask&(observations.classes==c)].mean() for c in range(nc)
               if bool((mask&(observations.classes==c)).any())]
        return float(torch.stack(terms).mean()) if terms else float('nan')
    return dict(conflicting_candidate_fraction=float(conflict.float().mean()),
                greedy_FP_promoted_fraction=float((greedy_fp&random_tp).sum())/max(int(greedy_fp.sum()),1),
                greedy_TP_demoted_fraction=float((greedy_tp&random_fp).sum())/max(int(greedy_tp.sum()),1),
                greedy_NLL=macro_error(~random), random_NLL=macro_error(random))


@torch.no_grad()
def collect_path_observations(pools, targets, height, width, nc, opt, temperatures):
    image_ids, raw_rows, classes, labels, groups, random_flags = [], [], [], [], [], []
    stats = dict(pool=0, paths=0, random_paths=0, changed_paths=0, stopped_paths=0,
                 novel_tp=0, greedy_tp=0, greedy_fn=0, random_tp=0, random_fn=0,
                 jaccard_sum=0., emitted=0)
    for b, pool in enumerate(pools):
        gt_boxes, gt_classes = get_gt_for_image(targets, b, height, width, pool.boxes.device)
        suppressions = build_class_suppression(pool, opt.nms_iou)
        greedy = greedy_pool_path(pool, suppressions, opt.conf_thres, opt.max_det)
        greedy_set = set(greedy)
        paths = [(greedy, False, False)]
        for _ in range(opt.rollouts):
            selected, stopped = sample_pl_nms(pool, suppressions, random.choice(temperatures),
                                              opt.conf_thres, opt.exploration_eps, opt.max_det)
            paths.append((selected, True, stopped))
        stats['pool'] += len(pool.scores)
        for selected, is_random, stopped in paths:
            ids = torch.as_tensor(selected, device=pool.boxes.device, dtype=torch.long)
            y = match_tp_flags(pool.boxes[ids], pool.classes[ids], gt_boxes, gt_classes,
                               opt.match_iou, clip_shape=(height, width))
            tp = int(y.sum())
            fn = int(len(gt_boxes) - tp)
            stats['paths'] += 1
            stats['emitted'] += len(selected)
            if is_random:
                chosen = set(selected)
                union = chosen | greedy_set
                stats['random_paths'] += 1
                stats['changed_paths'] += int(chosen != greedy_set)
                stats['stopped_paths'] += int(stopped)
                stats['jaccard_sum'] += len(chosen & greedy_set) / len(union) if union else 1.
                stats['novel_tp'] += sum(int(i) not in greedy_set for i in ids[y].cpu().tolist())
                stats['random_tp'] += tp
                stats['random_fn'] += fn
            else:
                stats['greedy_tp'] += tp
                stats['greedy_fn'] += fn
            if len(selected):
                random_flags.append(torch.full_like(y, is_random))
                image_ids.append(torch.full_like(ids, b))
                raw_rows.append(pool.raw_indices[ids])
                classes.append(pool.classes[ids])
                labels.append(y)
                groups.append((pool.behavior_scores[ids] * opt.ece_bins).long().clamp(0, opt.ece_bins - 1))
    if image_ids:
        obs = PathObservations(*(torch.cat(v).detach() for v in (image_ids, raw_rows, classes, labels, groups, random_flags)))
    else:
        device = targets.device
        i = torch.empty(0, device=device, dtype=torch.long)
        obs = PathObservations(i, i.clone(), i.clone(), torch.empty(0, device=device, dtype=torch.bool), i.clone(), torch.empty(0, device=device, dtype=torch.bool))
    return obs, stats


def capture_reference_features(head, cache):
    handles = []
    for index, conv in enumerate(head.m):
        def make_hook(i):
            def capture(module, inputs):
                cache[i] = inputs[0].detach()
            return capture
        handles.append(conv.register_forward_pre_hook(make_hook(index)))
    return handles


def snapshot_behavior(head):
    return [(conv.weight.detach().clone(), conv.bias.detach().clone() if conv.bias is not None else None)
            for conv in head.m]


def raw_from_features(features, head, behavior=None):
    """Reuse identical frozen backbone features; only Detect convs are evaluated."""
    maps = []
    for i, (feature, conv) in enumerate(zip(features, head.m)):
        if feature is None:
            raise RuntimeError('Reference feature hook was not called.')
        if behavior is None:
            x = conv(feature)
        else:
            w, bias = behavior[i]
            x = F.conv2d(feature, w, bias, stride=conv.stride, padding=conv.padding,
                         dilation=conv.dilation, groups=conv.groups)
        bs, _, ny, nx = x.shape
        maps.append(x.view(bs, head.na, head.no, ny, nx).permute(0, 1, 3, 4, 2).contiguous())
    return maps


def frozen_fingerprint(model, head):
    h = hashlib.sha256()
    changed_ids = {id(p) for conv in head.m for p in conv.parameters()}
    for name, p in model.named_parameters():
        if id(p) not in changed_ids:
            h.update(name.encode())
            h.update(p.detach().cpu().contiguous().numpy().tobytes())
    for name, buffer in model.named_buffers():
        if name.endswith(('running_mean', 'running_var', 'num_batches_tracked')):
            h.update(name.encode())
            h.update(buffer.detach().cpu().contiguous().numpy().tobytes())
    for conv in head.m:
        for p in (conv.weight, conv.bias):
            if p is not None:
                h.update(p.detach().view(head.na, head.no, *p.shape[1:])[:, :4].cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def fixed_class_metrics(per_class, baseline_classes, auc_classes):
    active_ok = bool(baseline_classes) and all(per_class[c]['n'] > 0 for c in baseline_classes)
    auc_ok = bool(auc_classes) and all(per_class[c]['tp'] > 0 and per_class[c]['fp'] > 0 for c in auc_classes)
    result = {}
    for key in ('ece', 'brier', 'nll', 'ap'):
        result['macro_' + key] = float(np.mean([per_class[c][key] for c in baseline_classes])) if active_ok else float('nan')
    result['macro_auroc'] = float(np.mean([per_class[c]['auroc'] for c in auc_classes])) if auc_ok else float('nan')
    result['class_coverage_valid'] = active_ok and auc_ok
    return result


def evaluate_model(model, data, loader, device, nc, names, imgsz, opt, save_dir,
                   validate_module, callbacks, non_max_suppression, scale_boxes,
                   fixed_classes=None):
    model.eval()
    values, _, _ = validate_module.run(data, batch_size=opt.batch_size * 2, imgsz=imgsz,
        half=False, model=model, dataloader=loader, save_dir=save_dir, plots=False,
        verbose=False, conf_thres=opt.conf_thres, iou_thres=opt.nms_iou,
        max_det=opt.val_max_det, callbacks=callbacks(), compute_loss=None)
    overall, per_class = validate_confidence(model, loader, device, nc, opt.conf_thres,
        opt.nms_iou, opt.match_iou, opt.val_max_det, names, opt.ece_bins, non_max_suppression, scale_boxes)
    if fixed_classes is None:
        fixed_classes = ([c for c in per_class if per_class[c]['n']],
                         [c for c in per_class if per_class[c]['tp'] and per_class[c]['fp']])
    overall.update(fixed_class_metrics(per_class, *fixed_classes))
    overall.update(precision=float(values[0]), recall=float(values[1]), map50=float(values[2]), map5095=float(values[3]))
    return overall, per_class, fixed_classes


def probability_key(metrics, proper_loss=None):
    return (metrics['macro_ece'], -metrics['macro_auroc'], -metrics['macro_ap'])


def checkpoint_eligibility(metrics, baseline, opt):
    keys = ('macro_ece', 'macro_auroc', 'macro_ap', 'map50', 'map5095')
    if not metrics['class_coverage_valid'] or not all(math.isfinite(metrics[k]) for k in keys):
        return False, False
    calibration_ok = metrics['macro_ece'] <= baseline['macro_ece'] + opt.ece_tolerance
    discrimination_ok = (metrics['macro_auroc'] >= baseline['macro_auroc'] - opt.auroc_tolerance and
                         metrics['macro_ap'] >= baseline['macro_ap'] - opt.ap_tolerance)
    detection_ok = (metrics['map50'] >= baseline['map50'] - opt.map50_tolerance and
                    metrics['map5095'] >= baseline['map5095'] - opt.map5095_tolerance)
    eligible = calibration_ok and discrimination_ok and detection_ok
    chain_observed = (eligible and metrics['macro_ece'] < baseline['macro_ece'] - opt.improvement_delta and
        (metrics['macro_auroc'] > baseline['macro_auroc'] + opt.improvement_delta or
         metrics['macro_ap'] > baseline['macro_ap'] + opt.improvement_delta))
    return eligible, chain_observed


def checkpoint_selection(records, baseline, opt):
    """Calibration first, then discrimination within an explicit ECE budget.

    Preserve all epoch files and the three-metric Pareto frontier; a single
    representative checkpoint does not silently discard other tradeoffs.
    The budget is a configurable selection preference, not a significance test.
    """
    valid = {int(epoch): m for epoch, m in records.items()
             if m.get('class_coverage_valid', False) and
             all(math.isfinite(m[k]) for k in ('macro_ece','macro_auroc','macro_ap','map50','map5095')) and
             m['map50'] >= baseline['map50'] - opt.map50_tolerance and
             m['map5095'] >= baseline['map5095'] - opt.map5095_tolerance}
    eligible = {epoch: m for epoch, m in valid.items()
                if checkpoint_eligibility(m, baseline, opt)[0]}
    if not eligible:
        raise ValueError('No baseline-eligible checkpoint records.')
    floor = min(m['macro_ece'] for m in eligible.values())
    limit = floor + opt.checkpoint_ece_slack
    band = [e for e, m in eligible.items() if m['macro_ece'] <= limit + 1e-15]
    def rank_key(e):
        m = eligible[e]
        if opt.checkpoint_rank == 'auroc':
            return (-m['macro_auroc'], -m['macro_ap'], m['macro_ece'], e)
        return (-m['macro_ap'], -m['macro_auroc'], m['macro_ece'], e)
    def dominates(a, b):
        return (a['macro_ece'] <= b['macro_ece'] and a['macro_auroc'] >= b['macro_auroc'] and
                a['macro_ap'] >= b['macro_ap'] and
                (a['macro_ece'] < b['macro_ece'] or a['macro_auroc'] > b['macro_auroc'] or a['macro_ap'] > b['macro_ap']))
    # Raw single-metric optima and Pareto tradeoffs are diagnostic records.
    # They must not disappear merely because another main metric regresses.
    pareto = sorted(e for e, m in valid.items()
                    if not any(other != e and dominates(n, m) for other, n in valid.items()))
    chain_pool = [e for e, m in eligible.items() if checkpoint_eligibility(m, baseline, opt)[1]]
    if chain_pool:
        chain_floor = min(eligible[e]['macro_ece'] for e in chain_pool)
        chain_pool = [e for e in chain_pool if eligible[e]['macro_ece'] <= chain_floor + opt.checkpoint_ece_slack + 1e-15]
    return dict(best=min(band, key=rank_key), chain=min(chain_pool, key=rank_key) if chain_pool else None,
                best_ece=min(valid, key=lambda e: (*probability_key(valid[e]), e)),
                best_auroc=min(valid, key=lambda e: (-valid[e]['macro_auroc'], -valid[e]['macro_ap'], valid[e]['macro_ece'], e)),
                best_ap=min(valid, key=lambda e: (-valid[e]['macro_ap'], -valid[e]['macro_auroc'], valid[e]['macro_ece'], e)),
                minimum_eligible_ece=floor, ece_limit=limit, ece_slack=opt.checkpoint_ece_slack,
                rank_priority=opt.checkpoint_rank, valid_epochs=sorted(valid), eligible_epochs=sorted(eligible),
                calibration_band_epochs=sorted(band), pareto_epochs=pareto)


def atomic_checkpoint_copy(source, target):
    source, target = Path(source), Path(target)
    temporary = target.with_name(target.name + '.tmp')
    try:
        shutil.copyfile(source, temporary)
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_checkpoint_aliases(weights_dir, selection):
    weights_dir = Path(weights_dir)
    roles = dict(best='best.pt', best_ece='best_ece.pt', best_auroc='best_auroc.pt', best_ap='best_ap.pt', chain='best_chain.pt')
    for role, name in roles.items():
        epoch = selection[role]
        if epoch is not None:
            source = weights_dir / 'epoch{:03d}.pt'.format(epoch)
            if not source.is_file():
                raise FileNotFoundError('Missing archived checkpoint for {}: {}'.format(role, source))
            atomic_checkpoint_copy(source, weights_dir / name)
    (weights_dir / 'checkpoint_selection.json').write_text(json.dumps(selection, indent=2), encoding='utf-8')


def save_checkpoint(path, model, optimizer, epoch, opt, metrics, baseline, behavior, status):
    stored_model = deepcopy(model).cpu().float().eval()
    for parameter in stored_model.parameters():
        parameter.requires_grad_(False)
    payload = dict(epoch=int(epoch), model=stored_model, ema=None, optimizer=optimizer.state_dict(),
                    best_fitness=-probability_key(metrics, opt.proper_loss)[0], opt=vars(opt).copy(),
                    metrics=metrics, baseline_metrics=baseline, method_status=status,
                    behavior_convs=[(w.cpu(), None if b is None else b.cpu()) for w, b in behavior],
                    method='RCPT: fixed greedy candidates with complementary sampled paths',
                    date=datetime.now().isoformat(),
                    note='Inference/new initialization checkpoint. Optimizer resume is not implemented.')
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def append_csv(path, row):
    exists = path.is_file()
    fields = list(row)
    if exists:
        with path.open(encoding='utf-8', newline='') as source:
            fields = next(csv.reader(source))
        if set(fields) != set(row):
            raise ValueError('CSV schema changed for {}'.format(path))
    with path.open('a', encoding='utf-8', newline='') as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def dataloader_compatible(create_dataloader, *args, **kwargs):
    # The uploaded trainer passed seed unconditionally; official YOLOv5 v7.0
    # lacks that keyword. Global/worker seeding is retained on such versions.
    signature = inspect.signature(create_dataloader)
    if 'seed' not in signature.parameters and not any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in signature.parameters.values()):
        kwargs.pop('seed', None)
    return create_dataloader(*args, **kwargs)


def subset_observations(obs, mask):
    return PathObservations(*(getattr(obs, name)[mask] for name in
        ('image_ids', 'raw_rows', 'classes', 'labels', 'groups', 'random_context')))


def concatenate_observations(a, b):
    return PathObservations(*(torch.cat((getattr(a, name), getattr(b, name))) for name in
        ('image_ids', 'raw_rows', 'classes', 'labels', 'groups', 'random_context')))


def observation_losses(scores, logits, obs, nc, random_weight):
    """Macro-average each branch first, then apply fixed G/R coefficients.

    For a sampled candidate the mean of its path-label log scores is used.
    This estimates its sampled-context average, not a context-dependent head.
    The greedy native context anchors this auxiliary probability supervision.
    Missing classes never renormalize a random-only class from rho to 1.
    An entirely empty branch contributes a connected zero, without changing
    the configured coefficient of the other branch.
    """
    if obs.random_context is None or any(t.requires_grad for t in (obs.labels, obs.classes)):
        raise ValueError('Detached labels and explicit context flags are required.')
    nll = F.binary_cross_entropy_with_logits(logits, obs.labels.to(logits.dtype), reduction='none')
    brier = (scores - obs.labels.to(scores.dtype)).square()
    random = obs.random_context
    exposure = torch.ones_like(scores)
    if bool(random.any()):
        keys = torch.stack((obs.image_ids[random], obs.raw_rows[random], obs.classes[random]), 1)
        _, inverse, counts = torch.unique(keys, dim=0, return_inverse=True, return_counts=True)
        exposure[random] = counts[inverse].to(scores.dtype).reciprocal()
    greedy_terms, random_terms, greedy_briers, random_briers = [], [], [], []
    for c in range(nc):
        g, r = (obs.classes == c) & ~random, (obs.classes == c) & random
        if bool(g.any()):
            greedy_terms.append(nll[g].mean())
            greedy_briers.append(brier[g].mean())
        if bool(r.any()):
            w = exposure[r]
            random_terms.append((nll[r] * w).sum() / w.sum())
            random_briers.append((brier[r] * w).sum() / w.sum())
    zero = scores.sum() * 0
    mean = lambda values: torch.stack(values).mean() if values else zero
    greedy, sampled = mean(greedy_terms), mean(random_terms)
    proper = (1 - random_weight) * greedy + random_weight * sampled
    mixed_brier = (1 - random_weight) * mean(greedy_briers) + random_weight * mean(random_briers)
    return proper, mixed_brier, greedy, sampled


def objective_on_observations(scores, logits, observations, nc, opt, n_images):
    proper, brier, _, _ = observation_losses(scores, logits, observations, nc, opt.random_weight)
    return proper, proper, proper * 0, brier, proper


@torch.no_grad()
def confidence_prediction(reference_prediction, raw, nc):
    obj, cls = flatten_head_logits(raw, nc)
    prediction = reference_prediction.detach().clone()
    prediction[..., 4] = obj.sigmoid()
    prediction[..., 5:5 + nc] = cls.sigmoid()
    return prediction


@torch.no_grad()
def native_observations(prediction, targets, shapes, height, width, nc, opt, nms, scale_boxes):
    """Record original NMS raw rows without changing its native scores."""
    if 'nm' not in inspect.signature(nms).parameters:
        raise RuntimeError('This script requires YOLOv5 v7 nm-capable NMS.')
    ids = torch.arange(prediction.shape[1], device=prediction.device, dtype=prediction.dtype)
    payload = torch.stack((ids, torch.ones_like(ids)), 1)
    tagged = torch.cat((prediction, payload[None].expand(prediction.shape[0], -1, -1)), 2)
    detections = nms(tagged, conf_thres=opt.conf_thres, iou_thres=opt.nms_iou,
                     multi_label=(nc > 1), max_det=opt.val_max_det, nm=2)
    fields = [[] for _ in range(6)]
    for b, det in enumerate(detections):
        if not len(det):
            continue
        ratio = det[:, 6] / det[:, 7].clamp_min(1e-30)
        if not torch.allclose(ratio, ratio.round(), atol=.05, rtol=0):
            raise RuntimeError('NMS raw-row payload was altered.')
        rows, classes = ratio.round().long(), det[:, 5].long()
        if bool((rows < 0).any()) or bool((rows >= prediction.shape[1]).any()):
            raise RuntimeError('Invalid raw row from NMS.')
        scores = prediction[b, rows, 4] * prediction[b, rows, classes + 5]
        if not torch.allclose(scores, det[:, 4], atol=1e-6, rtol=1e-4):
            raise RuntimeError('NMS confidence differs from native obj*cls.')
        if shapes[b] is None:
            raise RuntimeError('Original-image shape metadata is required.')
        original, ratio_pad = shapes[b]
        gt_boxes, gt_classes = get_gt_for_image(targets, b, height, width, prediction.device)
        gt_boxes = scale_boxes((height, width), gt_boxes.clone(), original, ratio_pad)
        boxes = scale_boxes((height, width), det[:, :4].clone(), original, ratio_pad)
        labels = match_tp_flags(boxes, classes, gt_boxes, gt_classes, opt.match_iou)
        values = (torch.full_like(rows, b), rows, classes, labels,
                  (scores * opt.ece_bins).long().clamp(0, opt.ece_bins - 1), torch.zeros_like(labels))
        for dest, value in zip(fields, values):
            dest.append(value.detach())
    if fields[0]:
        return PathObservations(*(torch.cat(v) for v in fields))
    i = torch.empty(0, device=prediction.device, dtype=torch.long)
    b = torch.empty(0, device=prediction.device, dtype=torch.bool)
    return PathObservations(i, i.clone(), i.clone(), b, i.clone(), b.clone())



def _path_key(path):
    return str(Path(path).resolve())


@torch.no_grad()
def build_fixed_candidate_cache(model, dataloader, device, nc, opt,
                                non_max_suppression, scale_boxes, desc):
    """
    Run the BASE model once with normal confidence filtering + class-aware NMS.
    Cache per-image raw prediction row, class, and one-to-one TP/FP label.
    Cache identity is (image path, raw row, class); no confidence-based filtering
    is applied after this one-time cache construction.
    """
    model.eval()
    cache = {}
    for images, targets, paths, shapes in tqdm(dataloader, desc=desc, ncols=110):
        images = images.to(device, non_blocking=True).float() / 255.0
        targets = targets.to(device)
        height, width = images.shape[2:]
        output = model(images)
        prediction = output[0] if isinstance(output, (tuple, list)) else output
        raw = output[1] if isinstance(output, (tuple, list)) and len(output) > 1 else None
        if raw is None:
            raise RuntimeError("Model must return raw Detect outputs for fixed candidate caching.")
        obs = native_observations(
            confidence_prediction(prediction, raw, nc), targets, shapes,
            height, width, nc, opt, non_max_suppression, scale_boxes
        )
        for b, path in enumerate(paths):
            mask = obs.image_ids == b
            cache[_path_key(path)] = {
                "raw_rows": obs.raw_rows[mask].detach().cpu().long(),
                "classes": obs.classes[mask].detach().cpu().long(),
                "labels": obs.labels[mask].detach().cpu().bool(),
            }
    return cache


def cached_batch_observations(paths, cache, device):
    """Materialize fixed greedy observations for the current shuffled batch."""
    image_ids, raw_rows, classes, labels = [], [], [], []
    for b, path in enumerate(paths):
        item = cache.get(_path_key(path))
        if item is None:
            raise KeyError("Image missing from fixed candidate cache: {}".format(path))
        n = int(item["raw_rows"].numel())
        if not n:
            continue
        image_ids.append(torch.full((n,), b, device=device, dtype=torch.long))
        raw_rows.append(item["raw_rows"].to(device))
        classes.append(item["classes"].to(device))
        labels.append(item["labels"].to(device))
    if image_ids:
        ids = torch.cat(image_ids)
        cls = torch.cat(classes)
        y = torch.cat(labels)
        return PathObservations(
            ids, torch.cat(raw_rows), cls, y,
            torch.zeros_like(ids), torch.zeros_like(y)
        )
    empty_i = torch.empty(0, device=device, dtype=torch.long)
    empty_b = torch.empty(0, device=device, dtype=torch.bool)
    return PathObservations(empty_i, empty_i.clone(), empty_i.clone(),
                            empty_b, empty_i.clone(), empty_b.clone())


@torch.no_grad()
def validate_fixed_candidates(model, dataloader, fixed_cache, device, nc, names, ece_bins):
    """Re-score the exact frozen validation candidate identities each epoch."""
    model.eval()
    all_scores, all_labels = [], []
    class_scores = {c: [] for c in range(nc)}
    class_labels = {c: [] for c in range(nc)}
    for images, targets, paths, shapes in tqdm(
        dataloader, desc="Val fixed candidates", leave=False, ncols=105
    ):
        images = images.to(device, non_blocking=True).float() / 255.0
        output = model(images)
        raw = output[1] if isinstance(output, (tuple, list)) and len(output) > 1 else None
        if raw is None:
            raise RuntimeError("Model must return raw Detect outputs for fixed-candidate validation.")
        batch_obs = cached_batch_observations(paths, fixed_cache, device)
        if not len(batch_obs.labels):
            continue
        scores, _ = native_probabilities_for_observations(raw, batch_obs, nc)
        scores_np = scores.detach().float().cpu().numpy()
        labels_np = batch_obs.labels.detach().cpu().numpy().astype(np.int32)
        classes_np = batch_obs.classes.detach().cpu().numpy()
        all_scores.extend(scores_np.tolist())
        all_labels.extend(labels_np.tolist())
        for c, score, label in zip(classes_np.tolist(), scores_np.tolist(), labels_np.tolist()):
            class_scores[int(c)].append(float(score))
            class_labels[int(c)].append(int(label))

    overall = binary_metrics(all_scores, all_labels, bins=ece_bins)
    per_class = {}
    for c in range(nc):
        per_class[c] = binary_metrics(class_scores[c], class_labels[c], bins=ece_bins)
        per_class[c]["class_name"] = names[c] if c < len(names) else str(c)

    active = [m for m in per_class.values() if m["n"] > 0]
    both = [m for m in active if m["tp"] > 0 and m["fp"] > 0]
    overall["macro_ece"] = float(np.mean([m["ece"] for m in active])) if active else 1.0
    overall["macro_brier"] = float(np.mean([m["brier"] for m in active])) if active else 1.0
    overall["macro_auroc"] = float(np.mean([m["auroc"] for m in both])) if both else 0.5
    overall["macro_ap"] = float(np.mean([m["ap"] for m in active])) if active else 0.0
    overall["max_class_ece"] = float(max(m["ece"] for m in active)) if active else 1.0
    overall["min_class_ece"] = float(min(m["ece"] for m in active)) if active else 1.0
    overall["n_classes_with_predictions"] = len(active)
    overall["n_classes_with_both_tp_fp"] = len(both)
    overall["macro_nll"] = float(np.mean([m["nll"] for m in active])) if active else float("nan")
    overall["class_coverage_valid"] = bool(active and both)
    return overall, per_class, (
        [c for c in per_class if per_class[c]["n"]],
        [c for c in per_class if per_class[c]["tp"] and per_class[c]["fp"]]
    )


def evaluate_model_fixed(model, data, loader, device, nc, names, imgsz, opt, save_dir,
                         validate_module, callbacks, fixed_cache):
    """Native detection metrics + fixed-support probability metrics."""
    model.eval()
    values, _, _ = validate_module.run(
        data, batch_size=opt.batch_size * 2, imgsz=imgsz,
        half=False, model=model, dataloader=loader, save_dir=save_dir, plots=False,
        verbose=False, conf_thres=opt.conf_thres, iou_thres=opt.nms_iou,
        max_det=opt.val_max_det, callbacks=callbacks(), compute_loss=None
    )
    overall, per_class, fixed_classes = validate_fixed_candidates(
        model, loader, fixed_cache, device, nc, names, opt.ece_bins
    )
    overall.update(
        precision=float(values[0]), recall=float(values[1]),
        map50=float(values[2]), map5095=float(values[3])
    )
    return overall, per_class, fixed_classes


def checked_optimizer_step(optimizer, parameters, features, head, observations, nc,
                           before_proper, opt):
    """Same-batch numerical check only; no held-out subset or fixed cohort.

    Restore both parameters and Adam state if every backtrack fails or an
    exception occurs. It makes no claim about independent calibration quality.
    """
    old = [p.detach().clone() for p in parameters]
    old_state = deepcopy(optimizer.state_dict())
    accepted = False
    try:
        optimizer.step()
        delta = [p.detach().clone() - q for p, q in zip(parameters, old)]
        with torch.no_grad():
            for attempt in range(opt.step_backtracks + 1):
                scale = .5 ** attempt
                for p, q, change in zip(parameters, old, delta):
                    p.copy_(q + scale * change)
                raw = raw_from_features(features, head)
                prob, logits = native_probabilities_for_observations(raw, observations, nc)
                result = objective_on_observations(prob, logits, observations, nc, opt, features[0].shape[0])
                if bool(torch.isfinite(result[1])) and float(result[1]) <= before_proper + opt.step_check_tol:
                    accepted = True
                    return True, scale
        return False, 0.
    finally:
        if not accepted:
            with torch.no_grad():
                for p, q in zip(parameters, old):
                    p.copy_(q)
            optimizer.load_state_dict(old_state)


def train(opt):
    seed_everything(opt.seed)
    temperatures = parse_float_list(opt.temperatures, '--temperatures')
    repo_root = Path(opt.repo).resolve()
    if not (repo_root / 'models/experimental.py').is_file() or not (repo_root / 'val.py').is_file():
        raise RuntimeError('--repo must point to the YOLOv5 repository root.')
    sys.path.insert(0, str(repo_root))
    import val as validate_module
    from models.experimental import attempt_load
    from utils.callbacks import Callbacks
    from utils.dataloaders import create_dataloader
    from utils.general import check_dataset, check_img_size, check_yaml, increment_path, non_max_suppression, scale_boxes
    from utils.torch_utils import select_device
    if Path(validate_module.__file__).resolve().parent != repo_root:
        raise RuntimeError('Wrong val.py imported: {}'.format(validate_module.__file__))
    if not Path(opt.weights).is_file():
        raise FileNotFoundError(opt.weights)
    with open(check_yaml(opt.hyp), encoding='utf-8') as f:
        hyp = yaml.safe_load(f)
    data = check_dataset(str(check_yaml(opt.data)))
    nc = int(data['nc'])
    raw_names = data.get('names', [str(i) for i in range(nc)])
    names = [raw_names.get(i, raw_names.get(str(i), str(i))) for i in range(nc)] if isinstance(raw_names, dict) else list(raw_names)
    if not data.get('val'):
        raise ValueError('Dataset YAML needs a validation split.')
    train_path = data.get('train')
    if not train_path or str(train_path) == str(data['val']):
        raise ValueError('Use distinct train and validation splits.')
    device = select_device(opt.device, batch_size=opt.batch_size)
    save_dir = increment_path(Path(opt.project) / opt.name, exist_ok=opt.exist_ok)
    if (save_dir / 'epoch_metrics.csv').exists() or (save_dir / 'weights/best.pt').exists():
        raise FileExistsError('Existing run found. Choose a new --name; resume is not implemented.')
    weights_dir = save_dir / 'weights'
    weights_dir.mkdir(parents=True, exist_ok=True)
    model = attempt_load(opt.weights, device=device, inplace=True, fuse=False).float().to(device)
    if not hasattr(model, 'model'):
        raise RuntimeError('Expected one YOLOv5 Model, not an ensemble/backend wrapper.')
    head = model.model[-1]
    if not all(hasattr(head, x) for x in ('m', 'na', 'no', 'anchors', 'stride')) or int(head.nc) != nc:
        raise RuntimeError('Unsupported Detect head or class count mismatch.')
    if not all(isinstance(conv, torch.nn.Conv2d) for conv in head.m):
        raise RuntimeError('Detect.m must contain direct Conv2d output layers.')
    model.nc, model.names, model.hyp = nc, names, hyp
    reference = deepcopy(model).eval()
    for p in reference.parameters():
        p.requires_grad_(False)
    ref_head = reference.model[-1]
    feature_cache = [None] * len(ref_head.m)
    capture_hooks = capture_reference_features(ref_head, feature_cache)
    trainable, gradient_hooks = enable_rcpt_parameters(model, head)
    optimizer = torch.optim.AdamW(trainable, lr=opt.lr, weight_decay=0.)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, opt.schedule_epochs, eta_min=opt.lr * .1)
    behavior = snapshot_behavior(head)
    fingerprint = frozen_fingerprint(model, head)
    stride = max(int(torch.as_tensor(model.stride).max()), 32)
    imgsz = int(check_img_size(opt.imgsz, s=stride))
    train_loader, train_set = dataloader_compatible(create_dataloader, train_path, imgsz, opt.batch_size, stride,
        single_cls=False, hyp=hyp, augment=opt.augment, cache=opt.cache, rect=False, rank=-1,
        workers=opt.workers, image_weights=False, quad=False, prefix='probability train: ', shuffle=True, seed=opt.seed)
    val_loader, val_set = dataloader_compatible(create_dataloader, data['val'], imgsz, opt.batch_size * 2, stride,
        single_cls=False, hyp=hyp, augment=False, cache=opt.cache, rect=True, rank=-1,
        workers=opt.workers, pad=.5, prefix='probability val: ')
    train_cache_loader, _ = dataloader_compatible(create_dataloader, train_path, imgsz, opt.batch_size, stride,
        single_cls=False, hyp=hyp, augment=False, cache=opt.cache, rect=False, rank=-1,
        workers=opt.workers, image_weights=False, quad=False, prefix='fixed train candidates: ',
        shuffle=False, seed=opt.seed)
    if {str(Path(p).resolve()) for p in train_set.im_files} & {str(Path(p).resolve()) for p in val_set.im_files}:
        raise ValueError('Training/calibration and validation image paths overlap.')
    print('Building immutable base-model candidate caches (normal NMS, once)...')
    train_fixed_cache = build_fixed_candidate_cache(
        reference, train_cache_loader, device, nc, opt, non_max_suppression, scale_boxes,
        'Cache fixed train candidates'
    )
    val_fixed_cache = build_fixed_candidate_cache(
        reference, val_loader, device, nc, opt, non_max_suppression, scale_boxes,
        'Cache fixed val candidates'
    )
    if len(train_fixed_cache) != len(train_set) or len(val_fixed_cache) != len(val_set):
        raise RuntimeError('Fixed candidate cache does not cover every train/validation image.')
    (save_dir / 'fixed_candidate_cache.json').write_text(json.dumps({
        'train_images': len(train_fixed_cache), 'val_images': len(val_fixed_cache),
        'identity': '(resolved_image_path, raw_prediction_row, class_id)',
        'base_conf_threshold': opt.conf_thres, 'nms_iou': opt.nms_iou,
        'max_det': opt.val_max_det, 'match_iou': opt.match_iou
    }, indent=2), encoding='utf-8')
    train_info = dict(n_train_images=len(train_set), n_train_batches=len(train_loader),
        batch_size=opt.batch_size, train_split='train', guard_images=0,
        fixed_candidate_validation=True, max_batches=opt.max_batches,
        images=[str(v) for v in train_set.im_files])
    (save_dir / 'train_data.json').write_text(json.dumps(train_info, indent=2), encoding='utf-8')
    (save_dir / 'config.json').write_text(json.dumps(vars(opt), indent=2), encoding='utf-8')
    print('Full training set: {} images, {} batches/epoch | guard split: none'.format(
        len(train_set), len(train_loader)))
    baseline, baseline_class, fixed_classes = evaluate_model_fixed(
        model, data, val_loader, device, nc, names, imgsz, opt, save_dir,
        validate_module, Callbacks, val_fixed_cache
    )
    if not baseline['class_coverage_valid']:
        raise RuntimeError('Baseline has no valid TP/FP class comparison; inspect data/weights.')
    (save_dir / 'baseline.json').write_text(json.dumps(dict(metrics=baseline, per_class=baseline_class,
                                            fixed_classes=fixed_classes), indent=2), encoding='utf-8')
    checkpoint_records = {0: dict(baseline)}
    selection = checkpoint_selection(checkpoint_records, baseline, opt)
    # Baseline fallback for every best role; these aliases are replaced only when
    # a later epoch becomes the corresponding selected best.
    for alias in ('best.pt', 'best_ece.pt', 'best_auroc.pt', 'best_ap.pt'):
        save_checkpoint(weights_dir / alias, model, optimizer, 0, opt, baseline, baseline,
                        behavior, 'baseline_fallback')
    best_epoch, chain_epoch = selection['best'], selection['chain']
    append_csv(save_dir / 'epoch_metrics.csv', dict(epoch=0, loss=0., proper_score=0., calibration_moment=0.,
        path_Brier=0., path_NLL=0., optimizer_steps=0, rejected_steps=0, mean_step_scale=0.,
        train_images_seen=0, train_unique_images_seen=0,
        random_candidate_NLL=0., greedy_active_classes=0., random_active_classes=0., random_only_classes=0.,
        changed_path_fraction=0., mean_path_jaccard=1., novel_TP_per_random_path=0.,
        emitted_per_path=0., empty_batches=0, **{'val_'+k:v for k,v in baseline.items()},
        conflicting_candidate_fraction=0., greedy_FP_promoted_fraction=0., greedy_TP_demoted_fraction=0.,
        greedy_NLL=0., random_NLL=0., eligible=1, best_epoch=0, chain_epoch=0, lr=opt.lr))
    for c, values in baseline_class.items():
        append_csv(save_dir / 'epoch_classwise_metrics.csv', dict(epoch=0, class_id=c, class_name=values['class_name'],
            n_detections=values['n'], n_TP=values['tp'], n_FP=values['fp'], ECE=values['ece'],
            Brier=values['brier'], NLL=values['nll'], signed_bias=values['bias'],
            TP_FP_AUROC=values['auroc'], TP_FP_AP=values['ap'], mean_conf_TP=values['mean_tp'],
            mean_conf_FP=values['mean_fp'], TP_minus_FP_conf=values['gap'], hist_overlap=values['hist_overlap']))
    print('Framework: full training set -> native TP probability + sampled contexts -> downstream TP/FP discrimination')
    print('Only probability quality is optimized; ranking enters evaluation, never the loss.')
    print('Proper score: log | branch-macro greedy/random weights:', 1-opt.random_weight, opt.random_weight)
    print('Random candidates have unit total exposure within each batch.')
    print('Step check: same-batch numerical backtracking only; no guard data or held-out probability check.')
    print('Checkpoint probability metrics: fixed-base-candidate macro ECE, TP/FP AUROC, TP/FP AP; mAP remains native.')
    print('Every epoch: {} random PL+STOP paths and one greedy context/image.'.format(opt.rollouts))
    print('Support:', opt.support_max_det_per_class, '/class before NMS | behavior refresh:', opt.behavior_refresh)
    print('Fixed greedy train/val candidates; random PL+STOP branch unchanged. Native mAP validation retained. Output:', save_dir)
    start = time.time()
    for epoch in range(opt.epochs):
        if epoch == 0 or (opt.behavior_refresh > 0 and epoch % opt.behavior_refresh == 0):
            behavior = snapshot_behavior(head)
        model.eval()
        reference.eval()
        ref_head.eval()
        totals, steps, rejected, empty, scales = {}, 0, 0, 0, []
        images_seen, unique_paths = 0, set()
        loader = tqdm(train_loader, desc='Probability epoch {}/{}'.format(epoch+1, opt.epochs), ncols=130)
        for batch_i, (images, targets, paths, shapes) in enumerate(loader):
            if opt.max_batches and batch_i >= opt.max_batches:
                break
            images = images.to(device, non_blocking=True).float() / 255.
            targets = targets.to(device)
            bs, _, height, width = images.shape
            images_seen += bs
            unique_paths.update(str(v) for v in paths)
            optimizer.zero_grad(set_to_none=True)
            feature_cache[:] = [None] * len(feature_cache)
            with torch.no_grad():
                ref_output = reference(images)
                ref_prediction, ref_raw = ref_output[0], ref_output[1]
                features = list(feature_cache)
                rb, ro, rc = decode_raw_predictions(ref_raw, ref_head)
                behavior_raw = raw_from_features(features, head, behavior)
                _, bo, bc = decode_raw_predictions(behavior_raw, head)
            raw = raw_from_features(features, head)
            cb, co, cc = decode_raw_predictions(raw, head)
            pools = [build_reference_support(rb[b], ro[b], rc[b], cb[b], co[b], cc[b], nc,
                     opt.support_max_det_per_class, bo[b], bc[b]) for b in range(bs)]
            if any(pool.scores.numel() > opt.max_nms for pool in pools):
                raise RuntimeError('Pre-NMS pool exceeds --max-nms. Increase the cap; no silent truncation.')
            observations, stats = collect_path_observations(pools, targets, height, width, nc, opt, temperatures)
            # Greedy branch: immutable base-model NMS candidates and labels.
            # Random PL+STOP branch above remains unchanged.
            greedy = cached_batch_observations(paths, train_fixed_cache, images.device)
            observations = concatenate_observations(
                greedy, subset_observations(observations, observations.random_context)
            )
            for key, value in stats.items():
                totals[key] = totals.get(key, 0.) + value
            if not len(observations.labels):
                empty += 1
                continue
            p, logits = native_probabilities_for_observations(raw, observations, nc)
            loss, proper, moment, brier, nll = objective_on_observations(p, logits, observations, nc, opt, bs)
            context_diag = observation_context_diagnostics(observations, p.detach(), logits.detach(), nc)
            for name, value in context_diag.items():
                if math.isfinite(value):
                    totals['diag_'+name] = totals.get('diag_'+name, 0.) + value
                    totals['diag_count_'+name] = totals.get('diag_count_'+name, 0.) + 1
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError('Non-finite conditional probability loss.')
            with torch.no_grad():
                _, _, greedy_nll, random_nll = observation_losses(p, logits, observations, nc, opt.random_weight)
                totals['greedy_branch_NLL'] = totals.get('greedy_branch_NLL', 0.) + float(greedy_nll)
                greedy_classes = torch.unique(observations.classes[~observations.random_context])
                random_classes = torch.unique(observations.classes[observations.random_context])
                for key, value in (
                        ('greedy_active_classes', len(greedy_classes)),
                        ('random_active_classes', len(random_classes)),
                        ('random_only_classes', sum(not bool((greedy_classes == c).any()) for c in random_classes))):
                    totals[key] = totals.get(key, 0.) + value
            loss.backward()
            norm = torch.nn.utils.clip_grad_norm_(trainable, opt.grad_clip)
            if not bool(torch.isfinite(norm)):
                raise FloatingPointError('Non-finite confidence gradient.')
            accepted, scale = checked_optimizer_step(optimizer, trainable, features, head,
                observations, nc, float(proper.detach()), opt)
            totals['random_candidate_NLL'] = totals.get('random_candidate_NLL', 0.) + float(random_nll)
            steps += int(accepted)
            rejected += int(not accepted)
            scales.append(scale)
            for key, value in [('loss',loss), ('proper',proper), ('moment',moment), ('brier',brier), ('nll',nll)]:
                totals[key] = totals.get(key, 0.) + float(value.detach())
            loader.set_postfix(last_proper='{:.4f}'.format(float(proper.detach())),
                accepted=steps, rejected=rejected,
                changed='{:.2f}'.format(stats['changed_paths']/max(stats['random_paths'],1)))
        if not opt.max_batches and images_seen != len(train_set):
            raise RuntimeError('Training loader did not visit the full dataset: {} != {}'.format(images_seen,len(train_set)))
        if not scales:
            raise RuntimeError('No emitted observations. Check checkpoint/data; all sampled paths were empty.')
        # if frozen_fingerprint(model, head) != fingerprint:
        #     raise RuntimeError('Frozen backbone/neck/BN/box parameters changed.')
        if steps:
            scheduler.step()
        else:
            print('No accepted probability-improving steps this epoch; all proposals were restored.')
        metrics, per_class, _ = evaluate_model_fixed(
            model, data, val_loader, device, nc, names, imgsz, opt, save_dir,
            validate_module, Callbacks, val_fixed_cache
        )
        eligible, chain = checkpoint_eligibility(metrics, baseline, opt)
        # last.pt is the only per-epoch checkpoint. Best aliases are written
        # directly from the current in-memory model when their selected epoch changes.
        save_checkpoint(weights_dir / 'last.pt', model, optimizer, epoch+1, opt,
                        metrics, baseline, behavior, 'last_epoch')
        checkpoint_records[epoch+1] = dict(metrics)
        selection = checkpoint_selection(checkpoint_records, baseline, opt)
        role_files = {
            'best': 'best.pt', 'best_ece': 'best_ece.pt',
            'best_auroc': 'best_auroc.pt', 'best_ap': 'best_ap.pt',
            'chain': 'best_chain.pt'
        }
        for role, filename in role_files.items():
            if selection.get(role) == epoch + 1:
                save_checkpoint(weights_dir / filename, model, optimizer, epoch+1, opt,
                                metrics, baseline, behavior, 'selected_' + role)
        (weights_dir / 'checkpoint_selection.json').write_text(
            json.dumps(selection, indent=2), encoding='utf-8'
        )
        best_epoch, chain_epoch = selection['best'], selection['chain']
        batches = len(scales)
        row = dict(epoch=epoch+1, loss=totals['loss']/batches, proper_score=totals['proper']/batches,
            calibration_moment=totals['moment']/batches, path_Brier=totals['brier']/batches,
            path_NLL=totals['nll']/batches, optimizer_steps=steps, rejected_steps=rejected,
            train_images_seen=images_seen, train_unique_images_seen=len(unique_paths),
            random_candidate_NLL=totals.get('random_candidate_NLL',0.)/batches,
            greedy_active_classes=totals.get('greedy_active_classes',0.)/batches,
            random_active_classes=totals.get('random_active_classes',0.)/batches,
            random_only_classes=totals.get('random_only_classes',0.)/batches,
            mean_step_scale=float(np.mean(scales)), changed_path_fraction=totals['changed_paths']/max(totals['random_paths'],1),
            mean_path_jaccard=totals['jaccard_sum']/max(totals['random_paths'],1),
            novel_TP_per_random_path=totals['novel_tp']/max(totals['random_paths'],1),
            emitted_per_path=totals['emitted']/max(totals['paths'],1), empty_batches=empty)
        row.update({'val_'+k:v for k,v in metrics.items()})
        for name in ('conflicting_candidate_fraction','greedy_FP_promoted_fraction','greedy_TP_demoted_fraction','greedy_NLL','random_NLL'):
            count=totals.get('diag_count_'+name,0)
            row[name]=totals.get('diag_'+name,0.)/count if count else float('nan')
        # Use the same batch denominator as path_NLL, including a zero for an
        # empty branch, so the printed fixed-weight identity remains auditable.
        row['greedy_NLL'] = totals.get('greedy_branch_NLL',0.)/batches
        row.update(eligible=int(eligible), best_epoch=best_epoch, chain_epoch=chain_epoch or 0,
                   lr=optimizer.param_groups[0]['lr'])
        append_csv(save_dir / 'epoch_metrics.csv', row)
        for c, values in per_class.items():
            append_csv(save_dir / 'epoch_classwise_metrics.csv', dict(epoch=epoch+1, class_id=c,
                class_name=values['class_name'], n_detections=values['n'], n_TP=values['tp'], n_FP=values['fp'],
                ECE=values['ece'], Brier=values['brier'], NLL=values['nll'], signed_bias=values['bias'],
                TP_FP_AUROC=values['auroc'], TP_FP_AP=values['ap'], mean_conf_TP=values['mean_tp'],
                mean_conf_FP=values['mean_fp'], TP_minus_FP_conf=values['gap'], hist_overlap=values['hist_overlap']))
        print('Epoch {}: macro ECE={:.6f} | macro TP/FP AUROC={:.6f} AP={:.6f} | diagnostic macro NLL={:.6f} Brier={:.6f} | best={} chain={}'.format(
            epoch+1, metrics['macro_ece'], metrics['macro_auroc'], metrics['macro_ap'],
            metrics['macro_nll'], metrics['macro_brier'], best_epoch, chain_epoch))
        print('  Pooled: ECE={:.6f} | TP/FP AUROC={:.6f} AP={:.6f} | diagnostic NLL={:.6f} Brier={:.6f}'.format(
            metrics['ece'], metrics['auroc'], metrics['ap'], metrics['nll'], metrics['brier']))
        print('  Selected best epochs: best={} | ECE={} AUROC={} AP={} | Pareto={}'.format(
            selection['best'], selection['best_ece'], selection['best_auroc'], selection['best_ap'], selection['pareto_epochs']))
        if not eligible:
            reasons = []
            if not metrics['class_coverage_valid']:
                reasons.append('class coverage invalid')
            for name, key, lower, tolerance in (
                    ('ECE','macro_ece',True,opt.ece_tolerance),
                    ('AUROC','macro_auroc',False,opt.auroc_tolerance),
                    ('AP','macro_ap',False,opt.ap_tolerance),
                    ('mAP50','map50',False,opt.map50_tolerance),
                    ('mAP50-95','map5095',False,opt.map5095_tolerance)):
                value, bound = metrics[key], baseline[key] + tolerance if lower else baseline[key] - tolerance
                if not math.isfinite(value) or (value > bound if lower else value < bound):
                    reasons.append('{}={:.6f} fails baseline bound {:.6f}'.format(name,value,bound))
            print('  Joint best not updated: ' + '; '.join(reasons))
        print('  Mean fit balanced NLL={:.6f}, greedy-NLL={:.6f}, random-candidate-NLL={:.6f}, conflicts={:.4f}'.format(
            row['path_NLL'], row['greedy_NLL'], row['random_candidate_NLL'], row['conflicting_candidate_fraction']))
        print('  Mean active classes/batch: greedy={:.2f}, random={:.2f}, random-only={:.2f}'.format(
            row['greedy_active_classes'], row['random_active_classes'], row['random_only_classes']))
        print('  Full training image coverage: {}/{} | unique images: {}'.format(
            images_seen, len(train_set), len(unique_paths)))
        if row['changed_path_fraction'] == 0:
            print('Sampling diagnostic: no sampled output set differed from the greedy set this epoch.')
    for hook in capture_hooks + gradient_hooks:
        hook.remove()
    print('Finished in {:.1f} min; weights: {}'.format((time.time()-start)/60, weights_dir))
    print('best.pt:', 'baseline fallback' if best_epoch == 0 else 'epoch {}'.format(best_epoch))
    print('best_chain.pt:', 'not created; downstream gain after calibration was not observed'
          if chain_epoch is None else 'epoch {}'.format(chain_epoch))


def parse_opt(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--repo', default='.')
    parser.add_argument('--weights', default='runs/train/SADet_AITOD/weights/best.pt')
    parser.add_argument('--data', default='data/AITOD.yaml')
    parser.add_argument('--hyp', default='data/hyps/hyp.scratch-low.yaml')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--schedule-epochs', type=int, default=None, help='Cosine schedule horizon; allows a short controlled run with the original longer-run LR schedule.')
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--imgsz', type=int, default=800)
    parser.add_argument('--device', default='0')
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--project', default='runs/train')
    parser.add_argument('--name', default='rcpt_full_train')
    parser.add_argument('--exist-ok', action='store_true')
    parser.add_argument('--cache', default=None)
    parser.add_argument('--lr', type=float, default=1e-5)
    parser.add_argument('--grad-clip', type=float, default=10.)
    parser.add_argument('--conf-thres', type=float, default=.001)
    parser.add_argument('--nms-iou', type=float, default=.6)
    parser.add_argument('--match-iou', type=float, default=.5)
    parser.add_argument('--support-max-det-per-class', '--max-candidates-per-class',
                        dest='support_max_det_per_class', type=int, default=300)
    parser.add_argument('--max-nms', type=int, default=30000)
    parser.add_argument('--max-det', type=int, default=300)
    parser.add_argument('--val-max-det', type=int, default=300)
    parser.add_argument('--rollouts', type=int, default=4, help='Random paths per image plus one greedy context; must stay >=1.')
    parser.add_argument('--temperatures', default='0.5,1.0,2.0')
    parser.add_argument('--exploration-eps', type=float, default=.2)
    parser.add_argument('--behavior-refresh', type=int, default=1,
                        help='Refresh behavior head only BETWEEN epochs; 0 freezes it for the entire run.')
    parser.add_argument('--proper-loss', choices=('log',), default='log')
    parser.add_argument('--calibration-weight', type=float, default=0., help='Compatibility option; RCPT requires this value to remain 0.')
    parser.add_argument('--random-weight', type=float, default=.2, help='Explicit random-context fraction, independent of rollout exposure count.')
    parser.add_argument('--step-backtracks', type=int, default=4, help='Same-batch numerical backtracking; does not reserve images.')
    parser.add_argument('--step-check-tol', type=float, default=1e-7)
    parser.add_argument('--augment', action='store_true', help='Compatibility option; RCPT uses unaugmented samples.')
    parser.add_argument('--ece-bins', type=int, default=10)
    parser.add_argument('--map50-tolerance', type=float, default=.005)
    parser.add_argument('--map5095-tolerance', type=float, default=.005)
    parser.add_argument('--ece-tolerance', type=float, default=0.)
    parser.add_argument('--auroc-tolerance', type=float, default=0.)
    parser.add_argument('--ap-tolerance', type=float, default=0.)
    parser.add_argument('--improvement-delta', type=float, default=1e-6)
    parser.add_argument('--checkpoint-ece-slack', type=float, default=1e-4, help='Absolute ECE band above the eligible minimum; 0 restores strict minimum ECE.')
    parser.add_argument('--checkpoint-rank', choices=('ap','auroc'), default='ap', help='Representative checkpoint priority within the ECE band; does not affect gradients.')
    parser.add_argument('--max-batches', type=int, default=0)
    parser.add_argument('--seed', type=int, default=0)
    opt = parser.parse_args(argv)
    if opt.calibration_weight != 0 or opt.augment:
        raise ValueError('RCPT uses --calibration-weight 0 and unaugmented probability data.')
    # if not (math.isfinite(opt.random_weight) and 0 < opt.random_weight < .5):
    #     raise ValueError('random-weight must be in (0, .5).')
    if opt.schedule_epochs is None:
        opt.schedule_epochs = opt.epochs
    if opt.schedule_epochs < opt.epochs:
        raise ValueError('--schedule-epochs must be >= --epochs.')
    for key in ('epochs','batch_size','imgsz','support_max_det_per_class','max_nms','max_det','val_max_det','rollouts'):
        if getattr(opt,key) < 1:
            raise ValueError('--{} must be positive.'.format(key.replace('_','-')))
    for key in ('workers','behavior_refresh','step_backtracks','step_check_tol','calibration_weight',
                'map50_tolerance','map5095_tolerance','ece_tolerance',
                'auroc_tolerance','ap_tolerance','improvement_delta','max_batches','checkpoint_ece_slack'):
        if not math.isfinite(getattr(opt,key)) or getattr(opt,key) < 0:
            raise ValueError('--{} must be finite and nonnegative.'.format(key.replace('_','-')))
    if not (0 <= opt.exploration_eps < 1 and 0 < opt.conf_thres < 1 and
            0 < opt.nms_iou < 1 and 0 < opt.match_iou <= 1):
        raise ValueError('Invalid exploration/threshold/IoU setting.')
    if opt.max_det != opt.val_max_det:
        raise ValueError('Use identical --max-det and --val-max-det.')
    if not (math.isfinite(opt.lr) and opt.lr > 0 and math.isfinite(opt.grad_clip) and opt.grad_clip > 0 and opt.ece_bins >= 2):
        raise ValueError('Invalid learning rate, gradient clip, or bin count.')
    if ',' in opt.device:
        raise ValueError('This trainer supports a single GPU or CPU; DDP is not implemented.')
    parse_float_list(opt.temperatures, '--temperatures')
    return opt


if __name__ == '__main__':
    train(parse_opt())
