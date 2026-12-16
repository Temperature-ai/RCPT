

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision.ops import nms
from tqdm import tqdm

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def xywh_to_xyxy(x):
    y = x.clone()
    y[..., 0] = x[..., 0] - x[..., 2] / 2
    y[..., 1] = x[..., 1] - x[..., 3] / 2
    y[..., 2] = x[..., 0] + x[..., 2] / 2
    y[..., 3] = x[..., 1] + x[..., 3] / 2
    return y

def pairwise_iou(a, b):
    if not len(a) or not len(b):
        return a.new_zeros((len(a), len(b)))
    lt = torch.maximum(a[:, None, :2], b[None, :, :2])
    rb = torch.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp_min(0).prod(-1)
    aa = (a[:, 2:] - a[:, :2]).clamp_min(0).prod(-1)
    bb = (b[:, 2:] - b[:, :2]).clamp_min(0).prod(-1)
    return inter / (aa[:, None] + bb[None, :] - inter).clamp_min(1e-9)

def match_tp(det_boxes, det_cls, gt_boxes, gt_cls, iou_thr):
    """Match detections in path order; each GT can explain at most one detection."""
    flags = torch.zeros(len(det_boxes), dtype=torch.bool, device=det_boxes.device)
    if not len(det_boxes) or not len(gt_boxes):
        return flags
    iou = pairwise_iou(det_boxes, gt_boxes)  # [num_det, num_gt]
    used_gt = torch.zeros(len(gt_boxes), dtype=torch.bool, device=gt_boxes.device)
    for det_idx in range(len(det_boxes)):
        same_class = gt_cls == det_cls[det_idx]
        available = same_class & (~used_gt)
        if not available.any():
            continue
        candidate_iou = iou[det_idx].masked_fill(~available, -1.0)
        best_iou, best_gt = candidate_iou.max(dim=0)
        if best_iou >= iou_thr:
            flags[det_idx] = True
            used_gt[best_gt] = True
    return flags

def binary_metrics(scores, labels, bins=10):
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int32)
    n = len(s)
    if n == 0:
        return dict(n=0, tp=0, fp=0, ece=float("nan"), brier=float("nan"),
                    nll=float("nan"), auroc=float("nan"), ap=float("nan"),
                    mean_tp=float("nan"), mean_fp=float("nan"), gap=float("nan"))
    ece = 0.0
    ids = np.minimum((np.clip(s, 0, 1) * bins).astype(int), bins - 1)
    for b in range(bins):
        m = ids == b
        if m.any():
            ece += m.mean() * abs(s[m].mean() - y[m].mean())
    z = np.clip(s, 1e-12, 1 - 1e-12)
    brier = float(np.mean((s - y) ** 2))
    nll = float(np.mean(-y * np.log(z) - (1-y) * np.log1p(-z)))
    pos, neg = int(y.sum()), int((1-y).sum())
    auc, ap = 0.5, 0.0
    if pos and neg:
        order = np.argsort(s, kind="mergesort")
        ranks = np.empty(n, dtype=np.float64)
        ss = s[order]
        i = 0
        while i < n:
            j = i + 1
            while j < n and ss[j] == ss[i]:
                j += 1
            ranks[order[i:j]] = (i + 1 + j) / 2
            i = j
        auc = float((ranks[y == 1].sum() - pos*(pos+1)/2) / (pos*neg))
        od = np.argsort(-s, kind="mergesort")
        yy = y[od]
        tp = np.cumsum(yy == 1)
        fp = np.cumsum(yy == 0)
        ends = np.r_[np.flatnonzero(np.diff(s[od]) != 0), n-1]
        precision = tp[ends] / np.maximum(tp[ends] + fp[ends], 1)
        recall = tp[ends] / pos
        ap = float(np.sum(np.diff(np.r_[0., recall]) * precision))
    stp, sfp = s[y == 1], s[y == 0]
    mt = float(stp.mean()) if len(stp) else float("nan")
    mf = float(sfp.mean()) if len(sfp) else float("nan")
    return dict(n=n, tp=pos, fp=neg, ece=float(ece), brier=brier, nll=nll,
                auroc=auc, ap=ap, mean_tp=mt, mean_fp=mf,
                gap=mt-mf if pos and neg else float("nan"))


def names_to_dict(names):
    return {i: n for i, n in enumerate(names)}

def make_model(weights, class_names, device):
    """Load the already-trained target-dataset YOLO26 checkpoint without rebuilding it."""
    from ultralytics import YOLO

    wrapper = YOLO(weights)
    model = wrapper.model
    if not hasattr(model, "model") or not hasattr(model, "names"):
        raise RuntimeError("Expected a native Ultralytics PyTorch detection checkpoint.")

    head = model.model[-1]
    required = ("cv2", "cv3", "one2one_cv2", "one2one_cv3", "_get_decode_boxes")
    missing = [name for name in required if not hasattr(head, name)]
    if missing:
        raise RuntimeError("Checkpoint does not contain the expected YOLO26 Detect head: {}".format(missing))

    ckpt_names = model.names
    if isinstance(ckpt_names, dict):
        ckpt_names = [ckpt_names[i] if i in ckpt_names else ckpt_names[str(i)]
                      for i in range(len(ckpt_names))]
    ckpt_names = [str(x) for x in ckpt_names]
    yaml_names = [str(x) for x in class_names]
    ckpt_nc = int(getattr(model, "nc", len(ckpt_names)))

    if ckpt_nc != len(yaml_names):
        raise ValueError(
            "Checkpoint/data.yaml class-count mismatch: checkpoint nc={}, data.yaml nc={}. "
            "Use the YOLO26 checkpoint already trained on this exact dataset.".format(ckpt_nc, len(yaml_names))
        )
    if ckpt_names != yaml_names:
        raise ValueError(
            "Checkpoint class order/names do not exactly match data.yaml.\n"
            "checkpoint: {}\n data.yaml: {}\n"
            "No class remapping is performed in this post-training framework.".format(ckpt_names, yaml_names)
        )

    # Explicitly select the official default one-to-many + NMS path.
    # Keep both heads and every pretrained tensor intact; only later freeze/train
    # the selected one-to-many classification output layers.
    head.end2end = False
    model.to(device).float().eval()
    wrapper.model = model
    print("Loaded trained checkpoint unchanged: {}".format(weights))
    print("Verified exact class match: nc={} | names={}".format(ckpt_nc, ckpt_names))
    print("Inference/evaluation path: one-to-many + NMS")
    return wrapper, model

def freeze_except_classifier(model, nc):
    """Train all class outputs in the one-to-many cls tower; freeze all other parameters."""
    for p in model.parameters():
        p.requires_grad_(False)
    head = model.model[-1]
    params, hooks = [], []
    for layer in head.cv3:
        conv = layer[-1]
        if conv.weight.shape[0] != nc:
            raise RuntimeError("One-to-many class conv does not match data.yaml nc.")
        conv.weight.requires_grad_(True)
        params.append(conv.weight)
        if conv.bias is not None:
            conv.bias.requires_grad_(True)
            params.append(conv.bias)
    return params, hooks

def raw_forward(model, images):
    """Eval forward returns (decoded predictions, raw dict) in current Ultralytics."""
    out = model(images)
    if not isinstance(out, tuple) or len(out) != 2 or not isinstance(out[1], dict):
        raise RuntimeError("Expected eval output (decoded_predictions, raw_prediction_dict).")
    raw = out[1]
    if "one2many" not in raw or "scores" not in raw["one2many"]:
        raise RuntimeError("Missing YOLO26 one2many raw class logits.")
    return raw["one2many"]

def install_classifier_feature_cache(head):
    """Capture inputs to the final one-to-many class convs during normal forward."""
    cache = [None] * len(head.cv3)
    handles = []
    for i, block in enumerate(head.cv3):
        conv = block[-1]
        def make_hook(index):
            def hook(module, inputs):
                cache[index] = inputs[0].detach()
            hook._yolo26_feature_cache_hook = True
            return hook
        handles.append(conv.register_forward_pre_hook(make_hook(i)))
    return cache, handles


def scores_from_cached_classifier(head, feature_cache):
    """Recompute only final class convolutions; return [B,C,N] like raw['scores']."""
    if any(x is None for x in feature_cache):
        raise RuntimeError("Classifier feature cache was not populated by model forward.")
    levels = []
    for conv_block, feature in zip(head.cv3, feature_cache):
        conv = conv_block[-1]
        logits = F.conv2d(feature, conv.weight, conv.bias, stride=conv.stride,
                          padding=conv.padding, dilation=conv.dilation, groups=conv.groups)
        levels.append(logits.flatten(2))
    return torch.cat(levels, dim=2)


def decode_xyxy(head, raw):
    """Official YOLO26 anchor-point / ltrb decode; return [B,N,4] xyxy."""
    # The selected one-to-many path decodes boxes as xywh. Convert to xyxy
    # before NMS, IoU matching, and comparison with GT boxes.
    decoded_xywh = head._get_decode_boxes(raw).transpose(1, 2).contiguous()
    return xywh_to_xyxy(decoded_xywh)

def batch_gt(batch, b, device, img_h, img_w):
    idx = batch["batch_idx"].to(device).view(-1).long()
    mask = idx == b
    cls = batch["cls"].to(device).view(-1)[mask].long()
    box = batch["bboxes"].to(device)[mask].float().clone()
    if len(box):
        box[:, [0, 2]] *= img_w
        box[:, [1, 3]] *= img_h
    return xywh_to_xyxy(box), cls

def classwise_nms_candidates(boxes, scores, class_ids, conf_thr, nms_iou, max_det):
    """Single-label, class-aware NMS matching Ultralytics default detection semantics."""
    max_scores, max_classes = scores.max(dim=1)
    allowed = torch.zeros_like(max_classes, dtype=torch.bool)
    allowed[list(class_ids)] = True
    valid = (max_scores >= conf_thr) & allowed[max_classes]
    ids = torch.where(valid)[0]
    if not len(ids):
        return []
    if len(ids) > 30000:
        ids = ids[torch.topk(max_scores[ids], 30000).indices]
    kept = []
    for c in class_ids:
        c_ids = ids[max_classes[ids] == c]
        if not len(c_ids):
            continue
        keep = nms(boxes[c_ids].float(), max_scores[c_ids].float(), nms_iou)
        kept.extend((int(c_ids[j]), int(c), float(max_scores[c_ids[j]]))
                    for j in keep.tolist())
    kept.sort(key=lambda x: x[2], reverse=True)
    return kept[:max_det]

def cache_candidates(model, loader, device, n_classes, opt, desc):
    """Cache initial-model single-label NMS detections and immutable random supports."""
    model.eval()
    head = model.model[-1]
    cache = {}
    for batch in tqdm(loader, desc=desc, ncols=110):
        imgs = batch["img"].to(device, non_blocking=True).float()/255.
        raw = raw_forward(model, imgs)
        boxes = decode_xyxy(head, raw)
        scores = raw["scores"].sigmoid().transpose(1, 2)  # [B,N,C]
        for b, path in enumerate(batch["im_file"]):
            gt_box, gt_cls = batch_gt(batch, b, device, imgs.shape[2], imgs.shape[3])
            classes = range(n_classes)
            det = classwise_nms_candidates(boxes[b], scores[b], classes,
                                            opt.conf_thres, opt.nms_iou, opt.max_det)
            if det:
                ri = torch.tensor([x[0] for x in det], device=device)
                ci = torch.tensor([x[1] for x in det], device=device)
                db = boxes[b, ri]
                flags = match_tp(db, ci, gt_box, gt_cls, opt.match_iou)
            else:
                ri = torch.empty(0, device=device, dtype=torch.long)
                ci = torch.empty(0, device=device, dtype=torch.long)
                flags = torch.empty(0, device=device, dtype=torch.bool)

            # Immutable random-path support: top-K raw anchor candidates per
            # dataset class, selected by the original checkpoint's class probability.
            support_rows, support_scores = {}, {}
            for c in range(n_classes):
                sc = scores[b, :, c]
                valid = torch.isfinite(sc) & torch.isfinite(boxes[b]).all(1)
                ids = torch.where(valid)[0]
                k = min(opt.support_per_class, len(ids))
                if k:
                    ids = ids[torch.topk(sc[ids], k).indices]
                support_rows[c] = ids.cpu()
                support_scores[c] = sc[ids].detach().cpu()

            cache[str(Path(path).resolve())] = {
                "rows": ri.cpu(), "classes": ci.cpu(), "labels": flags.cpu(),
                "support_rows": support_rows, "support_scores": support_scores
            }
    return cache

def cache_batch(paths, cache, device):
    bi, ri, ci, yy = [], [], [], []
    for b, path in enumerate(paths):
        item = cache[str(Path(path).resolve())]
        n = len(item["rows"])
        if n:
            bi.append(torch.full((n,), b, device=device, dtype=torch.long))
            ri.append(item["rows"].to(device))
            ci.append(item["classes"].to(device))
            yy.append(item["labels"].to(device))
    if not bi:
        z = torch.empty(0, device=device, dtype=torch.long)
        return z, z, z, torch.empty(0, device=device, dtype=torch.bool)
    return torch.cat(bi), torch.cat(ri), torch.cat(ci), torch.cat(yy)

def build_support_suppression(candidate_boxes, classes_all, nc, nms_iou):
    """Precompute class-wise NMS suppression once and reuse it for every rollout."""
    suppressions = {}
    class_global_indices = {}
    for c in range(nc):
        global_ids = torch.where(classes_all == c)[0]
        class_global_indices[c] = global_ids.detach().cpu().numpy()
        if not len(global_ids):
            suppressions[c] = np.zeros((0, 0), dtype=np.bool_)
            continue
        class_boxes = candidate_boxes[global_ids].float()
        iou = pairwise_iou(class_boxes, class_boxes)
        matrix = (iou > float(nms_iou)).detach().cpu().numpy().astype(np.bool_)
        np.fill_diagonal(matrix, True)
        suppressions[c] = matrix
    return class_global_indices, suppressions


def sample_random_paths(boxes, support_rows, support_scores, gt_boxes, gt_classes,
                        nc, opt, suppression_cache=None):
    """PL+STOP paths with cached class-wise suppression; sampling law is unchanged."""
    rows_all, classes_all, scores_all = [], [], []
    for c in range(nc):
        ids = support_rows.get(c, torch.empty(0, dtype=torch.long)).to(boxes.device)
        sc = support_scores.get(c, torch.empty(0)).to(boxes.device)
        if len(ids):
            rows_all.append(ids)
            classes_all.append(torch.full((len(ids),), c, device=boxes.device, dtype=torch.long))
            scores_all.append(sc)
    if not rows_all:
        z = torch.empty(0, device=boxes.device, dtype=torch.long)
        return z, z, torch.empty(0, device=boxes.device, dtype=torch.bool)

    rows_all = torch.cat(rows_all)
    classes_all = torch.cat(classes_all)
    scores_all = torch.cat(scores_all).clamp_min(1e-12)
    candidate_boxes = boxes[rows_all]
    if suppression_cache is None:
        suppression_cache = build_support_suppression(candidate_boxes, classes_all, nc, opt.nms_iou)
    class_global_indices, suppressions = suppression_cache

    # CPU boolean active mask makes path traversal cheap; all geometry is precomputed.
    selected_rows, selected_cls, selected_y = [], [], []
    n = len(rows_all)
    classes_cpu = classes_all.detach().cpu().numpy()
    for _ in range(opt.rollouts):
        temp = random.choice(opt.temperatures)
        logw = torch.log(scores_all) / temp
        stop = logw.new_tensor(math.log(max(opt.conf_thres, 1e-12)) / temp)
        base = torch.cat([logw, stop.view(1)])
        eps = opt.exploration_eps
        if eps:
            alpha = math.log(eps / (1 - eps)) + torch.logsumexp(base, 0) - math.log(len(base))
            base = torch.logaddexp(base, alpha)
        u = torch.rand_like(base).clamp_(1e-7, 1 - 1e-7)
        order = torch.argsort(base - torch.log(-torch.log(u)), descending=True).cpu().tolist()

        active = np.ones(n, dtype=np.bool_)
        kept = []
        for action in order:
            if action == n:  # STOP
                break
            if not active[action]:
                continue
            kept.append(action)
            c = int(classes_cpu[action])
            local_ids = class_global_indices[c]
            # Find the candidate's class-local index; class blocks are contiguous by construction.
            local_pos = int(np.searchsorted(local_ids, action))
            active[local_ids[suppressions[c][local_pos]]] = False
            if len(kept) >= opt.max_det:
                break
        if kept:
            local = torch.as_tensor(kept, device=rows_all.device, dtype=torch.long)
            rr, cc = rows_all[local], classes_all[local]
            yy = match_tp(boxes[rr], cc, gt_boxes, gt_classes, opt.match_iou)
            selected_rows.append(rr)
            selected_cls.append(cc)
            selected_y.append(yy)

    if not selected_rows:
        z = torch.empty(0, device=boxes.device, dtype=torch.long)
        return z, z, torch.empty(0, device=boxes.device, dtype=torch.bool)
    return torch.cat(selected_rows), torch.cat(selected_cls), torch.cat(selected_y)


def observations_loss(logits, labels, classes, random_flags, image_ids, raw_rows,
                       n_classes, random_weight):
    """Class-macro BCE; repeated random appearances share unit total exposure."""
    if not len(labels):
        z = logits.sum()*0
        return z, z, z
    losses = F.binary_cross_entropy_with_logits(logits, labels.float(), reduction="none")
    g_terms, r_terms = [], []
    for c in range(n_classes):
        gm = (classes == c) & (~random_flags)
        rm = (classes == c) & random_flags
        if gm.any():
            g_terms.append(losses[gm].mean())
        if rm.any():
            keys = torch.stack((image_ids[rm], raw_rows[rm], classes[rm]), dim=1)
            _, inverse, counts = torch.unique(keys, dim=0, return_inverse=True, return_counts=True)
            weights = counts[inverse].to(losses.dtype).reciprocal()
            r_terms.append((losses[rm] * weights).sum() / weights.sum())
    zero = logits.sum()*0
    g = torch.stack(g_terms).mean() if g_terms else zero
    r = torch.stack(r_terms).mean() if r_terms else zero
    return (1-random_weight)*g + random_weight*r, g, r


@torch.no_grad()
def fixed_candidate_metrics(model, loader, cache, device, n_classes, bins):
    model.eval()
    head = model.model[-1]
    all_s = [[] for _ in range(n_classes)]
    all_y = [[] for _ in range(n_classes)]
    for batch in loader:
        imgs = batch["img"].to(device, non_blocking=True).float()/255.
        raw = raw_forward(model, imgs)
        bi, ri, ci, yy = cache_batch(batch["im_file"], cache, device)
        if not len(ri):
            continue
        logits = raw["scores"].permute(0, 2, 1)[bi, ri, ci]
        probs = logits.sigmoid().cpu().numpy()
        for c in range(n_classes):
            m = ci == c
            if m.any():
                all_s[c].extend(probs[m.cpu().numpy()].tolist())
                all_y[c].extend(yy[m].cpu().numpy().astype(int).tolist())
    per = {c: binary_metrics(all_s[c], all_y[c], bins) for c in range(n_classes)}
    active = [c for c in range(n_classes) if per[c]["n"]]
    both = [c for c in active if per[c]["tp"] and per[c]["fp"]]
    pooled_s = [x for v in all_s for x in v]
    pooled_y = [x for v in all_y for x in v]
    pooled = binary_metrics(pooled_s, pooled_y, bins)
    pooled["pooled_ece"] = pooled["ece"]
    pooled["pooled_auroc"] = pooled["auroc"]
    pooled["macro_ece"] = float(np.mean([per[c]["ece"] for c in active])) if active else float("nan")
    pooled["macro_brier"] = float(np.mean([per[c]["brier"] for c in active])) if active else float("nan")
    pooled["macro_nll"] = float(np.mean([per[c]["nll"] for c in active])) if active else float("nan")
    pooled["macro_auroc"] = float(np.mean([per[c]["auroc"] for c in both])) if both else float("nan")
    pooled["macro_ap"] = float(np.mean([per[c]["ap"] for c in active])) if active else float("nan")
    pooled["active_classes"] = len(active)
    pooled["classes_with_tp_fp"] = len(both)
    pooled["class_coverage_valid"] = bool(active and both)
    return pooled, per

def checked_optimizer_step(model, optimizer, params, head, feature_cache, batch_indices, raw_rows,
                           classes, labels, random_flags, opt, n_classes, before_loss):
    """Same-batch numerical backtracking, matching the v5 final trainer's guard."""
    old_params = [p.detach().clone() for p in params]
    old_state = deepcopy(optimizer.state_dict())
    accepted = False
    try:
        optimizer.step()
        delta = [p.detach().clone() - old for p, old in zip(params, old_params)]
        for attempt in range(opt.step_backtracks + 1):
            scale = 0.5 ** attempt
            with torch.no_grad():
                for p, old, d in zip(params, old_params, delta):
                    p.copy_(old + scale*d)
                scores = scores_from_cached_classifier(head, feature_cache)
                logits = scores.transpose(1, 2)[batch_indices, raw_rows, classes]
                check_loss, _, _ = observations_loss(
                    logits, labels, classes, random_flags, batch_indices, raw_rows,
                    n_classes, opt.random_weight
                )
            if torch.isfinite(check_loss) and float(check_loss) <= before_loss + opt.step_check_tol:
                accepted = True
                return True, scale
        return False, 0.0
    finally:
        if not accepted:
            with torch.no_grad():
                for p, old in zip(params, old_params):
                    p.copy_(old)
            optimizer.load_state_dict(old_state)


def make_loaders(train_path, val_path, names, imgsz, batch, workers, device):
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.data.build import build_dataloader
    from ultralytics.cfg import get_cfg
    from ultralytics.utils import DEFAULT_CFG
    data = {"nc": len(names), "names": {i: n for i, n in enumerate(names)}, "channels": 3}
    cfg = get_cfg(DEFAULT_CFG, {"imgsz": imgsz, "batch": batch, "workers": workers,
                                "rect": False, "cache": False, "task": "detect"})
    stride = 32
    tr = YOLODataset(img_path=train_path, imgsz=imgsz, augment=False, hyp=cfg,
                     rect=False, batch_size=batch, stride=stride, pad=0.0,
                     data=data, task="detect")
    va = YOLODataset(img_path=val_path, imgsz=imgsz, augment=False, hyp=cfg,
                     rect=True, batch_size=batch, stride=stride, pad=0.5,
                     data=data, task="detect")
    train_loader = build_dataloader(tr, batch=batch, workers=workers, shuffle=True,
                                    rank=-1, drop_last=False, device=device)
    val_loader = build_dataloader(va, batch=batch, workers=workers, shuffle=False,
                                  rank=-1, drop_last=False, device=device)
    return train_loader, val_loader, tr, va, data


def save_ckpt(path, model, epoch, metrics, opt):
    """Save a checkpoint without serializing runtime-only feature-cache hooks.

    The feature-cache hooks close over a local cache list and are needed only
    during training. They must not be included in the serialized model.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")

    model_copy = deepcopy(model)

    # Remove only the runtime hooks installed on the final one-to-many
    # classifier convolutions. The live training model and its hooks remain
    # untouched, so feature caching continues after checkpointing.
    try:
        detect_head = model_copy.model[-1]
        for block in getattr(detect_head, "cv3", []):
            classifier_conv = block[-1]
            for hook_id, hook_fn in list(classifier_conv._forward_pre_hooks.items()):
                if getattr(hook_fn, "_yolo26_feature_cache_hook", False):
                    del classifier_conv._forward_pre_hooks[hook_id]
    except (AttributeError, IndexError, TypeError):
        # Checkpoint saving should still work for models without this custom
        # feature-cache installation.
        pass

    checkpoint_model = model_copy.cpu().float().eval()
    torch.save({
        "epoch": epoch,
        "model": checkpoint_model,
        "metrics": metrics,
        "opt": vars(opt),
        "method": "RCPT for YOLO26 with cached classifier features",
    }, tmp)
    tmp.replace(path)

def update_checkpoint_alias(source, target):
    """Atomically update a best-checkpoint alias from its archived epoch file."""
    source, target = Path(source), Path(target)
    temporary = target.with_name(target.name + ".tmp")
    shutil.copy2(str(source), str(temporary))
    temporary.replace(target)


def evaluate_native(wrapper, data_yaml, opt):
    """Native Ultralytics mAP evaluation; default one-to-many + NMS is intentional."""
    result = wrapper.val(data=data_yaml, imgsz=opt.imgsz, batch=opt.batch_size,
                         device=opt.device, workers=opt.workers, conf=opt.conf_thres,
                         iou=opt.nms_iou, max_det=opt.max_det, plots=False,
                         verbose=False, nms=True, split="val")
    box = result.box
    return {"precision": float(box.mp), "recall": float(box.mr),
            "map50": float(box.map50), "map5095": float(box.map)}

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", default="", help="Optional Ultralytics repository root.")
    p.add_argument("--weights", required=True,
                   help="YOLO26 checkpoint already trained on the exact dataset/classes in --data.")
    p.add_argument("--data", required=True, help="Dataset YAML; nc/names/train/val are read from this file.")
    p.add_argument("--project", default="runs/train")
    p.add_argument("--name", default="rcpt_yolo26")
    p.add_argument("--device", default="0")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--epochs", type=int, default=12)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--grad-clip", type=float, default=10.)
    p.add_argument("--step-backtracks", type=int, default=4)
    p.add_argument("--step-check-tol", type=float, default=1e-7)
    p.add_argument("--conf-thres", type=float, default=.001)
    p.add_argument("--nms-iou", type=float, default=.6)
    p.add_argument("--match-iou", type=float, default=.5)
    p.add_argument("--support-per-class", type=int, default=300)
    p.add_argument("--max-det", type=int, default=300)
    p.add_argument("--rollouts", type=int, default=4)
    p.add_argument("--temperatures", default="0.5,1.0,2.0")
    p.add_argument("--exploration-eps", type=float, default=.2)
    p.add_argument("--random-weight", type=float, default=.2)
    p.add_argument("--ece-bins", type=int, default=10)
    p.add_argument("--ece-tolerance", type=float, default=0.)
    p.add_argument("--auroc-tolerance", type=float, default=0.)
    p.add_argument("--ap-tolerance", type=float, default=0.)
    p.add_argument("--map50-tolerance", type=float, default=.005)
    p.add_argument("--map5095-tolerance", type=float, default=.005)
    p.add_argument("--checkpoint-ece-slack", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--exist-ok", action="store_true")
    opt = p.parse_args()
    if opt.repo:
        sys.path.insert(0, str(Path(opt.repo).resolve()))

    from ultralytics.data.utils import check_det_dataset
    from ultralytics.utils.torch_utils import select_device

    seed_all(opt.seed)
    opt.temperatures = [float(x) for x in opt.temperatures.split(",")]
    if not opt.temperatures or any(t <= 0 for t in opt.temperatures):
        raise ValueError("temperatures must be positive.")
    if not (0 < opt.random_weight < .5 and 0 <= opt.exploration_eps < 1):
        raise ValueError("Invalid random_weight or exploration_eps.")
    if opt.rollouts < 1 or opt.support_per_class < 1 or opt.max_det < 1:
        raise ValueError("rollouts, support-per-class, and max-det must be positive.")

    data = check_det_dataset(opt.data)
    nc = int(data["nc"])
    raw_names = data["names"]
    if isinstance(raw_names, dict):
        names = [str(raw_names[i] if i in raw_names else raw_names[str(i)]) for i in range(nc)]
    else:
        names = [str(x) for x in raw_names]
    if len(names) != nc or len(set(names)) != nc:
        raise ValueError("data.yaml names must contain exactly nc unique class names.")
    train_path, val_path = data.get("train"), data.get("val")
    if not train_path or not val_path:
        raise ValueError("data.yaml must define both train and val.")

    def normalize_split_path(paths):
        if isinstance(paths, (list, tuple)):
            if len(paths) == 1:
                return str(paths[0])
            raise NotImplementedError(
                "Multiple directories require multi-source dataset support."
            )
        return str(paths)

    train_path = normalize_split_path(train_path)
    val_path = normalize_split_path(val_path)

    out = Path(opt.project)/opt.name
    if out.exists() and not opt.exist_ok:
        raise FileExistsError("{} exists; choose another --name or pass --exist-ok.".format(out))
    out.mkdir(parents=True, exist_ok=True)
    (out/"weights").mkdir(exist_ok=True)
    shutil.copy2(opt.data, out/"data.yaml")

    device = select_device(opt.device)
    wrapper, model = make_model(opt.weights, names, device)
    device = next(model.parameters()).device
    params, hooks = freeze_except_classifier(model, nc)
    head = model.model[-1]
    classifier_feature_cache, feature_cache_hooks = install_classifier_feature_cache(head)
    if not params:
        raise RuntimeError("No trainable one-to-many classifier parameters were found.")
    optimizer = torch.optim.AdamW(params, lr=opt.lr, weight_decay=0.)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, opt.epochs, eta_min=opt.lr*.1)
    train_loader, val_loader, train_set, val_set, data_info = make_loaders(
        train_path, val_path, names, opt.imgsz, opt.batch_size, opt.workers, device)
    if len(train_set) == 0 or len(val_set) == 0:
        raise RuntimeError("Empty train or validation dataset.")
    train_files = {str(Path(x).resolve()) for x in train_set.im_files}
    val_files = {str(Path(x).resolve()) for x in val_set.im_files}
    if train_files & val_files:
        raise ValueError("Training and validation image paths overlap.")

    print("Dataset:", opt.data)
    print("Classes from data.yaml: nc={} | {}".format(nc, names))
    print("Train images: {} | Val images: {}".format(len(train_set), len(val_set)))
    print("YOLO26 score = sigmoid(class logit); no objectness multiplication.")
    print("Trainable: all classes in one-to-many final classifier output convs. Frozen: one-to-one, box regression, backbone, neck, BN.")
    print("Speed optimizations: cached classifier features for backtracking; class-wise suppression matrices reused across rollouts.")
    print("Random contexts: {} PL+STOP rollouts/image; temperature sampled from {}.".format(
        opt.rollouts, opt.temperatures))
    print("Building immutable initial-checkpoint candidate caches...")
    train_cache = cache_candidates(model, train_loader, device, nc, opt, "Cache train candidates")
    val_cache = cache_candidates(model, val_loader, device, nc, opt, "Cache val candidates")
    if len(train_cache) != len(train_set) or len(val_cache) != len(val_set):
        raise RuntimeError("Candidate cache does not cover every image.")

    baseline_prob, baseline_per = fixed_candidate_metrics(
        model, val_loader, val_cache, device, nc, opt.ece_bins)
    baseline_det = evaluate_native(wrapper, opt.data, opt)
    baseline = {**baseline_prob, **baseline_det}
    if not baseline["class_coverage_valid"]:
        raise RuntimeError("Baseline validation has insufficient class/TP-FP coverage.")
    (out/"baseline.json").write_text(
        json.dumps({"metrics":baseline,"per_class":baseline_per},indent=2),encoding="utf-8")
    records = {0: baseline}

    # Independent best checkpoints. Epoch 0 (the unchanged input checkpoint)
    # is retained as the fallback until a trained epoch improves that metric.
    best_epochs = {
        "best.pt": 0,
        "best_ece.pt": 0,             # lowest macro ECE
        "best_auroc.pt": 0,           # highest macro AUROC
        "best_pooled_ece.pt": 0,      # lowest pooled ECE
        "best_pooled_auroc.pt": 0,    # highest pooled AUROC
        "best_ap.pt": 0,              # highest macro AP
        "best_chain.pt": 0,
    }
    best_values = {
        "macro_ece": baseline["macro_ece"],
        "macro_auroc": baseline["macro_auroc"],
        "pooled_ece": baseline["pooled_ece"],
        "pooled_auroc": baseline["pooled_auroc"],
        "macro_ap": baseline["macro_ap"],
    }
    epoch_dir = out/"weights/epochs"
    epoch_dir.mkdir(parents=True, exist_ok=True)
    baseline_epoch_path = epoch_dir/"epoch000.pt"
    save_ckpt(baseline_epoch_path, model, 0, baseline, opt)
    for alias in best_epochs:
        update_checkpoint_alias(baseline_epoch_path, out/"weights"/alias)
    save_ckpt(out/"weights/last.pt", model, 0, baseline, opt)
    (out/"config.json").write_text(json.dumps(vars(opt),indent=2),encoding="utf-8")
    with (out/"epoch_metrics.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["epoch"]+list(baseline)); writer.writeheader()
        writer.writerow({"epoch":0,**baseline})

    start=time.time()
    for epoch in range(1,opt.epochs+1):
        # Keep frozen BN/backbone in eval mode while allowing classifier gradients.
        model.eval()
        losses=[]; accepted_steps=0; rejected_steps=0; step_scales=[]
        pbar=tqdm(train_loader,desc="RCPT YOLO26 {}/{}".format(epoch,opt.epochs),ncols=120)
        for batch in pbar:
            imgs=batch["img"].to(device,non_blocking=True).float()/255.
            optimizer.zero_grad(set_to_none=True)
            out_raw=raw_forward(model,imgs)
            head=model.model[-1]
            # One-time equivalence check: cached final-conv features must reproduce
            # the official one-to-many class logits exactly before using them in backtracking.
            if not getattr(main, "_feature_cache_verified", False):
                cached_scores = scores_from_cached_classifier(head, classifier_feature_cache)
                reference_scores = out_raw["scores"]
                if cached_scores.shape != reference_scores.shape or not torch.allclose(
                        cached_scores, reference_scores, rtol=1e-5, atol=1e-6):
                    raise RuntimeError("Cached classifier recomputation does not match official YOLO26 scores.")
                main._feature_cache_verified = True
                print("[PASS] Cached classifier logits match official YOLO26 one-to-many scores.")
            boxes=decode_xyxy(head,out_raw)

            # Greedy observations: immutable initial-checkpoint NMS identities and labels.
            bi,ri,ci,yy=cache_batch(batch["im_file"],train_cache,device)

            # Random observations: immutable initial-checkpoint per-class support, but
            # current model's boxes/logits are used for differentiable scoring.
            r_rows=[]; r_cls=[]; r_y=[]; r_b=[]
            for b, image_path in enumerate(batch["im_file"]):
                gt_box,gt_cls=batch_gt(batch,b,device,imgs.shape[2],imgs.shape[3])
                cached=train_cache[str(Path(image_path).resolve())]
                # Construct support ordering once, then cache its class-wise suppression geometry.
                support_rows = []
                support_classes = []
                for class_id in range(nc):
                    ids = cached["support_rows"].get(class_id, torch.empty(0, dtype=torch.long)).to(device)
                    if len(ids):
                        support_rows.append(ids)
                        support_classes.append(torch.full((len(ids),), class_id, device=device, dtype=torch.long))
                suppression_cache = None
                if support_rows:
                    flat_rows = torch.cat(support_rows)
                    flat_classes = torch.cat(support_classes)
                    suppression_cache = build_support_suppression(
                        boxes[b].detach()[flat_rows], flat_classes, nc, opt.nms_iou)
                rr,cc,ry=sample_random_paths(
                    boxes[b].detach(),cached["support_rows"],cached["support_scores"],
                    gt_box,gt_cls,nc,opt,suppression_cache=suppression_cache)
                if len(rr):
                    r_rows.append(rr);r_cls.append(cc);r_y.append(ry)
                    r_b.append(torch.full_like(rr,b))
            if r_rows:
                rb=torch.cat(r_b); rr=torch.cat(r_rows); rc=torch.cat(r_cls); ry=torch.cat(r_y)
            else:
                rb=rr=rc=torch.empty(0,device=device,dtype=torch.long)
                ry=torch.empty(0,device=device,dtype=torch.bool)
            all_b=torch.cat([bi,rb]); all_r=torch.cat([ri,rr]); all_c=torch.cat([ci,rc])
            all_y=torch.cat([yy,ry]); rand=torch.cat([torch.zeros_like(yy),torch.ones_like(ry)])
            if not len(all_y):
                continue
            logits=out_raw["scores"].transpose(1,2)[all_b,all_r,all_c]
            loss,gl,rl=observations_loss(
                logits,all_y,all_c,rand,all_b,all_r,nc,opt.random_weight)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite proper-scoring loss.")
            loss.backward()
            grad_norm=torch.nn.utils.clip_grad_norm_(params,opt.grad_clip)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError("Non-finite confidence gradient.")
            accepted,scale=checked_optimizer_step(
                model,optimizer,params,head,classifier_feature_cache,all_b,all_r,all_c,all_y,rand,
                opt,nc,float(loss.detach()))
            accepted_steps += int(accepted)
            rejected_steps += int(not accepted)
            step_scales.append(scale)
            losses.append(float(loss.detach()))
            pbar.set_postfix(loss="{:.5f}".format(losses[-1]),
                             accepted=accepted_steps,rejected=rejected_steps)
        if not losses:
            raise RuntimeError("No training observations in epoch; inspect candidates/labels.")
        scheduler.step()

        val_prob,val_per=fixed_candidate_metrics(model,val_loader,val_cache,device,nc,opt.ece_bins)
        val_det=evaluate_native(wrapper,opt.data,opt)
        metrics={**val_prob,**val_det}
        records[epoch]=metrics
        epoch_checkpoint = epoch_dir/("epoch{:03d}.pt".format(epoch))
        save_ckpt(epoch_checkpoint, model, epoch, metrics, opt)
        # "Valid" follows the v5 selection convention: class coverage is valid
        # and native mAP remains within the baseline tolerance. Individual
        # metric-best checkpoints are selected independently from this pool.
        valid_records = {
            e: m for e, m in records.items()
            if m["class_coverage_valid"]
            and all(math.isfinite(m[k]) for k in
                    ("macro_ece", "macro_auroc", "macro_ap", "pooled_ece", "pooled_auroc", "map50", "map5095"))
            and m["map50"] >= baseline["map50"] - opt.map50_tolerance
            and m["map5095"] >= baseline["map5095"] - opt.map5095_tolerance
        }

        if valid_records:
            # Independent single-metric optima (not forced to satisfy the
            # composite calibration/discrimination eligibility gate).
            metric_winners = {
                "best_ece.pt": min(valid_records, key=lambda e: (
                    valid_records[e]["macro_ece"], valid_records[e]["macro_auroc"], e)),
                "best_auroc.pt": max(valid_records, key=lambda e: (
                    valid_records[e]["macro_auroc"], valid_records[e]["macro_ap"],
                    -valid_records[e]["macro_ece"], -e)),
                "best_pooled_ece.pt": min(valid_records, key=lambda e: (
                    valid_records[e]["pooled_ece"], valid_records[e]["macro_ece"], e)),
                "best_pooled_auroc.pt": max(valid_records, key=lambda e: (
                    valid_records[e]["pooled_auroc"], valid_records[e]["macro_auroc"],
                    -valid_records[e]["macro_ece"], -e)),
                "best_ap.pt": max(valid_records, key=lambda e: (
                    valid_records[e]["macro_ap"], valid_records[e]["macro_auroc"],
                    -valid_records[e]["macro_ece"], -e)),
            }
            metric_values = {
                "best_ece.pt": ("macro_ece", "min"),
                "best_auroc.pt": ("macro_auroc", "max"),
                "best_pooled_ece.pt": ("pooled_ece", "min"),
                "best_pooled_auroc.pt": ("pooled_auroc", "max"),
                "best_ap.pt": ("macro_ap", "max"),
            }
            for filename, chosen_epoch in metric_winners.items():
                metric_key, direction = metric_values[filename]
                previous_epoch = best_epochs[filename]
                previous_value = best_values[metric_key]
                current_value = records[chosen_epoch][metric_key]
                improved = (current_value < previous_value - 1e-12 if direction == "min"
                            else current_value > previous_value + 1e-12)
                if improved:
                    source = epoch_dir/("epoch{:03d}.pt".format(chosen_epoch))
                    update_checkpoint_alias(source, out/"weights"/filename)
                    best_epochs[filename] = chosen_epoch
                    best_values[metric_key] = current_value

            # Composite best/chain use the same baseline-protected joint
            # eligibility logic as the YOLOv5 final trainer.
            eligible_records = {
                e: m for e, m in valid_records.items()
                if m["macro_ece"] <= baseline["macro_ece"] + opt.ece_tolerance
                and m["macro_auroc"] >= baseline["macro_auroc"] - opt.auroc_tolerance
                and m["macro_ap"] >= baseline["macro_ap"] - opt.ap_tolerance
            }
            if eligible_records:
                min_ece = min(m["macro_ece"] for m in eligible_records.values())
                band = {e: m for e, m in eligible_records.items()
                        if m["macro_ece"] <= min_ece + opt.checkpoint_ece_slack}
                selected = max(band, key=lambda e: (
                    band[e]["macro_ap"], band[e]["macro_auroc"], -band[e]["macro_ece"], e))
                if selected != best_epochs["best.pt"]:
                    source = epoch_dir/("epoch{:03d}.pt".format(selected))
                    update_checkpoint_alias(source, out/"weights/best.pt")
                    best_epochs["best.pt"] = selected

                chain_pool = {
                    e: m for e, m in eligible_records.items()
                    if m["macro_ece"] < baseline["macro_ece"] - 1e-6
                    and (m["macro_auroc"] > baseline["macro_auroc"] + 1e-6
                         or m["macro_ap"] > baseline["macro_ap"] + 1e-6)
                }
                if chain_pool:
                    chain_floor = min(m["macro_ece"] for m in chain_pool.values())
                    chain_band = {e: m for e, m in chain_pool.items()
                                  if m["macro_ece"] <= chain_floor + opt.checkpoint_ece_slack}
                    chain_best = max(chain_band, key=lambda e: (
                        chain_band[e]["macro_ap"], chain_band[e]["macro_auroc"],
                        -chain_band[e]["macro_ece"], e))
                    if chain_best != best_epochs["best_chain.pt"]:
                        source = epoch_dir/("epoch{:03d}.pt".format(chain_best))
                        update_checkpoint_alias(source, out/"weights/best_chain.pt")
                        best_epochs["best_chain.pt"] = chain_best

        save_ckpt(out/"weights/last.pt",model,epoch,metrics,opt)
        (out/"weights/checkpoint_selection.json").write_text(
            json.dumps({"best_epochs": best_epochs, "best_values": best_values}, indent=2),
            encoding="utf-8")
        with (out/"epoch_metrics.csv").open("a",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=["epoch"]+list(baseline))
            writer.writerow({"epoch":epoch,**metrics})
        with (out/"epoch_classwise_metrics.csv").open("a",newline="") as f:
            fields=["epoch","class_id","class_name","n","tp","fp","ece","brier","nll","auroc","ap","mean_tp","mean_fp","gap"]
            w=csv.DictWriter(f,fieldnames=fields)
            if f.tell()==0:w.writeheader()
            for c,m in val_per.items():
                w.writerow({"epoch":epoch,"class_id":c,"class_name":names[c],**m})
        print(
            "\\nEpoch {}/{} | loss={:.6f} | accepted/rejected={}/{}"
            "\\n  Detection: mAP50={:.5f} mAP50-95={:.5f}"
            "\\n  Calibration: macro-ECE={:.6f} pooled-ECE={:.6f}"
            "\\n  TP/FP: macro-AUROC={:.6f} pooled-AUROC={:.6f} | macro-AP={:.6f}"
            "\\n  Best epochs: macro-ECE={} macro-AUROC={} pooled-ECE={} pooled-AUROC={} macro-AP={} composite={}".format(
                epoch, opt.epochs, float(np.mean(losses)), accepted_steps, rejected_steps,
                metrics["map50"], metrics["map5095"],
                metrics["macro_ece"], metrics["pooled_ece"],
                metrics["macro_auroc"], metrics["pooled_auroc"], metrics["macro_ap"],
                best_epochs["best_ece.pt"], best_epochs["best_auroc.pt"],
                best_epochs["best_pooled_ece.pt"], best_epochs["best_pooled_auroc.pt"],
                best_epochs["best_ap.pt"], best_epochs["best.pt"]))
    for h in hooks + feature_cache_hooks:
        h.remove()
    print("Finished in {:.1f} min. Output: {}".format((time.time()-start)/60,out))
    print("Best checkpoint epochs:")
    for filename, selected_epoch in best_epochs.items():
        print("  {}: epoch {}".format(filename, selected_epoch))
    print("  last.pt: epoch {}".format(opt.epochs))

if __name__=="__main__":
    main()

