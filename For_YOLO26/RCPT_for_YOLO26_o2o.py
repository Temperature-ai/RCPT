#!/usr/bin/env python3
"""RCPT for the original YOLO26 one-to-one detection head.

The training support and greedy reference are fixed by the initial detector.
By default the training paths apply class-wise NMS (IoU 0.6) before the path
cap, as in the O2M RCPT implementation. The random PL+STOP behavior scores
are refreshed at the beginning of each epoch, on the same fixed support.
Every path receives independent TP/FP labels; repeated random observations
share unit exposure. Only final one2one_cv3 classifier convolutions learn.
Both evaluation cohorts and detection mAP always use the native NMS-free O2O
head, regardless of training-path mode. No network or inference changes.
The default best.pt uses native metrics; best_fixed.pt retains the previous
fixed-cohort selection protocol, and every epoch is saved.
Run with the same Ultralytics checkout and dataset as your YOLO26 training.
"""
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
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def class_names(names):
    if isinstance(names, dict):
        return [str(names[i] if i in names else names[str(i)]) for i in range(len(names))]
    return list(map(str, names))


def make_model(weights, names, device, max_det):
    from ultralytics import YOLO
    wrapper = YOLO(str(weights), task="detect")
    model = wrapper.model
    head = model.model[-1]
    for name in ("one2one_cv2", "one2one_cv3", "_get_decode_boxes", "postprocess"):
        if getattr(head, name, None) is None:
            raise RuntimeError("Expected an unfused YOLO26 checkpoint with one-to-one head: "+name)
    if class_names(model.names) != names or int(head.nc) != len(names):
        raise ValueError("Checkpoint classes/order do not match the dataset YAML.")
    # The user may have a dual-head checkpoint saved with O2M selected. Restore
    # the detector's original O2O inference branch before any baseline measurement.
    head.end2end = True
    head.export = False
    head.max_det = max_det
    head.agnostic_nms = False
    if not getattr(model, "end2end", False):
        try:
            model.end2end = True
        except AttributeError:
            pass
    if not head.end2end or not getattr(model, "end2end", False):
        raise RuntimeError("Could not enable native end-to-end inference.")
    model.to(device).float().eval()
    print("Baseline: {}".format(weights))
    print("Inference/evaluation: one-to-one, native Top-{}, no NMS".format(max_det))
    return wrapper, model


def classifier_convs(head):
    convs = [block[-1] for block in head.one2one_cv3]
    if not convs or any(not isinstance(c, torch.nn.Conv2d) or c.out_channels != head.nc for c in convs):
        raise RuntimeError("Unexpected one2one_cv3 classifier layout.")
    return convs


def freeze_except_classifier(model):
    for param in model.parameters():
        param.requires_grad_(False)
    params = []
    for conv in classifier_convs(model.model[-1]):
        for p in conv.parameters():
            p.requires_grad_(True)
            params.append(p)
    trainable_names = {name for name, p in model.named_parameters() if p.requires_grad}
    if not trainable_names or any("one2one_cv3" not in name for name in trainable_names):
        raise RuntimeError("Unexpected trainable parameters: "+str(trainable_names))
    print("Trainable parameters:", sum(p.numel() for p in params))
    print("Trainable names:", ", ".join(sorted(trainable_names)))
    return params, trainable_names


def install_feature_cache(head):
    convs = classifier_convs(head)
    cache = [None] * len(convs)
    handles = []
    for index, conv in enumerate(convs):
        def make_hook(i):
            def hook(module, inputs):
                cache[i] = inputs[0].detach()
            hook._rcpt_o2o_feature_hook = True
            return hook
        handles.append(conv.register_forward_pre_hook(make_hook(index)))
    return cache, handles


def classifier_snapshot(head):
    return [(c.weight.detach().clone(), None if c.bias is None else c.bias.detach().clone())
            for c in classifier_convs(head)]


def scores_from_features(head, features, snapshot=None):
    levels = []
    for i, (conv, feature) in enumerate(zip(classifier_convs(head), features)):
        if feature is None:
            raise RuntimeError("The one-to-one classifier hook did not run.")
        w, b = (conv.weight, conv.bias) if snapshot is None else snapshot[i]
        logits = F.conv2d(feature, w, b, stride=conv.stride, padding=conv.padding,
                          dilation=conv.dilation, groups=conv.groups)
        levels.append(logits.flatten(2))
    return torch.cat(levels, dim=2)  # [B,C,N]


def frozen_digest(model, trainable_names):
    h = hashlib.sha256()
    for key, value in model.state_dict().items():
        if key not in trainable_names:
            h.update(key.encode())
            h.update(value.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def assert_frozen(model, names, reference_digest):
    if frozen_digest(model, names) != reference_digest:
        raise RuntimeError("Frozen parameters or buffers changed.")
    if not model.model[-1].end2end:
        raise RuntimeError("The one-to-one inference branch was disabled.")


def native_postprocess(head, pred):
    # Support the instance method and older static method signatures.
    sig = inspect.signature(head.postprocess).parameters
    kwargs = {}
    if "max_det" in sig:
        kwargs["max_det"] = head.max_det
    if "nc" in sig:
        kwargs["nc"] = head.nc
    return head.postprocess(pred, **kwargs)


@torch.no_grad()
def native_topk(head, probabilities, conf):
    """Recover the actual native Top-K row/classes by passing row IDs as boxes.

    YOLO26's native end-to-end postprocess only gathers input boxes by score.
    Tagging the first box coordinate preserves the exact selected identities,
    including cases in which one row contributes two different classes.
    """
    b, n, c = probabilities.shape
    tag = probabilities.new_zeros((b,n,4))
    tag[:,:,0] = torch.arange(n, device=tag.device, dtype=tag.dtype)
    selected = native_postprocess(head, torch.cat((tag,probabilities),dim=-1))
    if selected.ndim != 3 or selected.shape[-1] != 6:
        raise RuntimeError("Expected native Top-K [B,K,6] output.")
    rows = selected[...,0].round().long()
    classes = selected[...,5].round().long()
    if ((rows < 0) | (rows >= n) | (classes < 0) | (classes >= c)).any():
        raise RuntimeError("Invalid raw row/class returned by Top-K.")
    if not torch.allclose(selected[...,0], rows.float(), atol=1e-6, rtol=0):
        raise RuntimeError("Native postprocess changed tagged box identities.")
    batch_ids = torch.arange(b,device=rows.device)[:,None]
    probs = probabilities[batch_ids,rows,classes]
    if not torch.allclose(probs,selected[...,4],atol=1e-6,rtol=1e-5):
        raise RuntimeError("Top-K score/identity mismatch.")
    # Match Ultralytics' end-to-end confidence filtering.
    return rows,classes,probs,probs > conf


@torch.no_grad()
def forward_o2o(model, imgs):
    head = model.model[-1]
    if not head.end2end:
        raise RuntimeError("Expected one-to-one end-to-end mode.")
    out = model(imgs)
    if not isinstance(out,(tuple,list)) or len(out)!=2 or not isinstance(out[1],dict):
        raise RuntimeError("Use the same Ultralytics checkout as training: expected (native, raw_dict).")
    native, raw = out
    raw = raw.get("one2one")
    if not isinstance(raw,dict) or "scores" not in raw:
        raise RuntimeError("Missing raw one2one classification logits.")
    logits = raw["scores"].float()  # [B,C,N]
    # In end-to-end mode official _get_decode_boxes returns xyxy. Do not apply
    # xywh_to_xyxy here (that was necessary for the O2M head).
    boxes = head._get_decode_boxes(raw).transpose(1,2).contiguous().float()
    if boxes.shape != (logits.shape[0],logits.shape[2],4):
        raise RuntimeError("Decoded boxes/raw scores shape mismatch.")
    if not torch.isfinite(boxes).all() or not torch.isfinite(logits).all():
        raise RuntimeError("Nonfinite model prediction.")
    return native,boxes,logits


def verify_native(head, native, boxes, logits, conf):
    """Fail early if a version-specific native output convention differs."""
    rows,cls,prob,mask = native_topk(head,logits.sigmoid().transpose(1,2),conf)
    ix = torch.arange(boxes.shape[0],device=boxes.device)[:,None]
    reconstructed = torch.cat((boxes[ix,rows],prob[...,None],cls[...,None].float()),dim=-1)
    if native.shape != reconstructed.shape or not torch.allclose(native.float(),reconstructed,atol=1e-4,rtol=1e-5):
        raise RuntimeError("Raw xyxy / Top-K reconstruction differs from native O2O inference.")
    print("[PASS] Reconstructed O2O box identities and scores match native inference.")


def batch_targets(batch, img_h, img_w):
    bi = batch["batch_idx"].view(-1).cpu().numpy().astype(np.int64)
    c = batch["cls"].view(-1).cpu().numpy().astype(np.int64)
    b = batch["bboxes"].cpu().numpy().astype(np.float32,copy=True)
    b *= np.array([img_w,img_h,img_w,img_h],dtype=np.float32)
    x = np.concatenate((b[:,:2]-b[:,2:]*.5,b[:,:2]+b[:,2:]*.5),axis=1)
    return [(x[bi==i],c[bi==i]) for i in range(len(batch["im_file"]))]


def match_path(box, cls, gt_box, gt_cls, threshold, return_matches=False):
    """Confidence/path-ordered one-to-one GT matching. Every path starts fresh."""
    labels = np.zeros(len(box),dtype=np.bool_)
    matched = np.full(len(box), -1, dtype=np.int64)
    if not len(box) or not len(gt_box):
        return (labels, matched) if return_matches else labels
    lo = np.maximum(box[:,None,:2],gt_box[None,:,:2])
    hi = np.minimum(box[:,None,2:],gt_box[None,:,2:])
    inter = np.maximum(hi-lo,0).prod(axis=2)
    a = np.maximum(box[:,2:]-box[:,:2],0).prod(axis=1)
    g = np.maximum(gt_box[:,2:]-gt_box[:,:2],0).prod(axis=1)
    iou = inter / np.maximum(a[:,None]+g[None,:]-inter,1e-9)
    eligible = (iou>=threshold) & (cls[:,None]==gt_cls[None,:])
    used = np.zeros(len(gt_box),dtype=np.bool_)
    # Skip the overwhelmingly common rows with no eligible GT.
    for d in np.flatnonzero(eligible.any(axis=1)):
        valid = eligible[d] & ~used
        if valid.any():
            best = np.where(valid,iou[d],-1.).argmax()
            labels[d] = True
            matched[d] = best
            used[best] = True
    return (labels, matched) if return_matches else labels


@torch.no_grad()
def fixed_support(reference, opt):
    """Baseline per-class top-K candidate identities, with no permanent suppression."""
    prob = reference.sigmoid().transpose(1, 2)  # [B,N,C]
    b, n, c = prob.shape
    cap = min(n, opt.support_per_class)
    sc, rr = prob.topk(cap, dim=1)
    rows = rr.transpose(1, 2).reshape(b, -1)
    classes = torch.arange(c, device=prob.device).repeat_interleave(cap)[None].expand(b, -1)
    scores = sc.transpose(1, 2).reshape(b, -1)
    return rows, classes, scores


@torch.no_grad()
def ordered_nms(boxes, classes, order, iou, max_det):
    """NMS in supplied path order, not in native confidence order.

    order indexes the support arrays. Use unique descending rank priorities
    so stochastic path order is preserved exactly. Shift all coordinates by a
    shared constant before batched_nms, whose class-offset trick assumes
    nonnegative coordinates. The original decoded boxes are never modified.
    """
    if order.numel() == 0:
        return order
    from torchvision.ops import batched_nms
    # Exact prefix expansion: lower-priority candidates cannot suppress any
    # accepted prefix candidate. Usually two path caps suffice, avoiding NMS
    # on the full per-class support for each of K random paths.
    limit = min(order.numel(), 2*max_det)
    while True:
        prefix = order[:limit]
        bb = boxes[prefix].float()
        cc = classes[prefix]
        bb = bb - bb.min().clamp(max=0)
        priority = torch.arange(limit, 0, -1, dtype=torch.float32, device=order.device)
        keep = batched_nms(bb, priority, cc, float(iou))
        if keep.numel() >= max_det or limit == order.numel():
            # batched_nms returns priority order; sort positions defensively.
            return prefix[keep.sort().values[:max_det]]
        limit = min(order.numel(), 2*limit)


@torch.no_grad()
def random_order(scores, opt):
    """PL+STOP rankings over the fixed support with refreshed behavior scores.

    NMS, when enabled, is traversed after the draw, so suppressed actions do
    not count towards the path cap. STOP still ends the traversal exactly.
    """
    b, m = scores.shape
    vals = torch.cat((scores, scores.new_full((b, 1), opt.conf_thres)), dim=1).clamp_min(1e-12)
    temp_values = vals.new_tensor(opt.temperatures)
    temperature = temp_values[torch.randint(len(temp_values), (b, opt.rollouts, 1), device=vals.device)]
    logweights = F.log_softmax(vals.log()[:, None, :] / temperature, dim=-1)
    if opt.exploration_eps:
        logweights = torch.logaddexp(
            logweights + math.log1p(-opt.exploration_eps),
            logweights.new_tensor(math.log(opt.exploration_eps / (m + 1))),
        )
    u = torch.rand_like(logweights).clamp_(1e-7, 1-1e-7)
    ranks = logweights - torch.log(-torch.log(u))
    if opt.train_path == "native":
        return ranks.topk(min(opt.max_det, m+1), dim=-1).indices
    # In NMS mode we must continue past suppressed actions until STOP/max_det.
    return ranks.argsort(dim=-1, descending=True)


def before_stop(order, stop_id):
    return order[(order == stop_id).cumsum(dim=-1) == 0]


def greedy_list(head, logits, conf):
    """Native Top-K evaluation; never invokes training NMS."""
    r,c,_,mask = native_topk(head,logits.sigmoid().transpose(1,2),conf)
    r,c,mask = (x.cpu().numpy() for x in (r,c,mask))
    return [(i,r[i,m],c[i,m]) for i,m in enumerate(mask)]


@torch.no_grad()
def training_paths(head, reference, behavior, boxes, opt):
    """Greedy and random paths on the same immutable reference support.

    Training-only class-wise NMS is applied independently to each path.
    A candidate suppressed in the greedy path can be the first selection in
    another path. No permanent NMS filtering of the random support is used.
    """
    rows, classes, ref_scores = fixed_support(reference, opt)
    b, m = rows.shape
    behavior_prob = behavior.sigmoid().transpose(1, 2)
    ii = torch.arange(b, device=rows.device)[:, None]
    sample_scores = behavior_prob[ii, rows, classes]
    orders = random_order(sample_scores, opt)
    main, alt = [], []
    if opt.train_path == "native":
        main = greedy_list(head, reference, opt.conf_thres)
    for i in range(b):
        rr, cc = rows[i], classes[i]
        if opt.train_path == "nms":
            bb = boxes[i, rr]
            candidates = torch.where(ref_scores[i] > opt.conf_thres)[0]
            candidates = candidates[ref_scores[i, candidates].argsort(descending=True)]
            selected = ordered_nms(bb, cc, candidates, opt.train_nms_iou, opt.max_det)
            main.append((i, rr[selected].cpu().numpy(), cc[selected].cpu().numpy()))
        for k in range(opt.rollouts):
            selected = before_stop(orders[i, k], m)
            if opt.train_path == "nms":
                selected = ordered_nms(bb, cc, selected, opt.train_nms_iou, opt.max_det)
            else:
                selected = selected[:opt.max_det]
            alt.append((i, rr[selected].cpu().numpy(), cc[selected].cpu().numpy()))
    return main, alt


def pack_paths(paths, boxes, targets, match_iou, device, return_details=False):
    """Flatten independently matched paths; optionally retain CPU match details."""
    bi, ri, ci, labels, matched = [], [], [], [], []
    for b,r,c in paths:
        r = np.asarray(r, dtype=np.int64)
        c = np.asarray(c, dtype=np.int64)
        if not len(r):
            continue
        gt, gc = targets[b]
        y, gt_id = match_path(boxes[b,r], c, gt, gc, match_iou, return_matches=True)
        bi.append(np.full(len(r), b, dtype=np.int64))
        ri.append(r)
        ci.append(c)
        labels.append(y)
        matched.append(gt_id)
    if ri:
        details = tuple(np.concatenate(x) for x in (bi, ri, ci, labels, matched))
    else:
        z = np.empty(0, dtype=np.int64)
        details = (z, z.copy(), z.copy(), np.empty(0, dtype=np.bool_), z.copy())
    obs = tuple(torch.as_tensor(x, device=device) for x in details[:4])
    return (obs, details) if return_details else obs


def path_diagnostics(g, r, n_rows, nc, targets, gpaths, rpaths):
    """Image-local identity / GT coverage diagnostics, not an optimization loss.

    All counts are summed across batches. Random TP observations include
    repeated appearances; unique candidate/GT counts remove repetitions.
    Identity flips require an actual TP and FP observation of the same pair.
    """
    gb, gr, gc, gy, gg = g
    rb, rr, rc, ry, rg = r
    gkey = (gb*n_rows + gr)*nc + gc
    rkey = (rb*n_rows + rr)*nc + rc
    r_unique, inverse, counts = np.unique(rkey, return_inverse=True, return_counts=True)
    r_pos = np.bincount(inverse, weights=ry.astype(np.int64), minlength=len(r_unique))
    positives = r_pos > 0
    negatives = r_pos < counts
    g_tp = np.unique(gkey[gy])
    g_fp = np.unique(gkey[~gy])
    rand_tp = r_unique[positives]
    rand_fp = r_unique[negatives]
    # GT keys must remain image local; each path has its own GT usage.
    max_gt = max(1, max((len(t[0]) for t in targets), default=0))
    g_gt = np.unique(gb[gy]*max_gt + gg[gy])
    r_gt = np.unique(rb[ry]*max_gt + rg[ry])
    return dict(
        images=int(len(targets)), gt_objects=int(sum(len(t[0]) for t in targets)),
        greedy_paths=int(len(gpaths)), random_paths=int(len(rpaths)),
        empty_greedy_paths=int(sum(len(x[1]) == 0 for x in gpaths)),
        empty_random_paths=int(sum(len(x[1]) == 0 for x in rpaths)),
        greedy_observations=int(len(gy)), greedy_tp=int(gy.sum()),
        random_observations=int(len(ry)), random_tp=int(ry.sum()),
        random_unique_candidates=int(len(r_unique)),
        random_unique_tp_candidates=int(positives.sum()),
        random_repeated_candidates=int((counts > 1).sum()),
        random_identity_flips=int((positives & negatives).sum()),
        greedy_random_identity_flips=int(len(np.union1d(
            np.intersect1d(g_tp, rand_fp), np.intersect1d(g_fp, rand_tp)))),
        random_tp_not_greedy_tp=int(len(np.setdiff1d(rand_tp, g_tp))),
        greedy_matched_gt=int(len(g_gt)),
        random_matched_gt=int(len(r_gt)),
        additional_gt_matched=int(len(np.setdiff1d(r_gt, g_gt))),
    )


def append_path_metrics(out, epoch, counts):
    row = dict(epoch=epoch, **counts)
    def ratio(a, b):
        return float(counts[a] / counts[b]) if counts[b] else 0.0
    row.update(
        greedy_tp_rate=ratio("greedy_tp", "greedy_observations"),
        random_tp_rate=ratio("random_tp", "random_observations"),
        random_flip_rate=ratio("random_identity_flips", "random_repeated_candidates"),
        additional_gt_rate=ratio("additional_gt_matched", "gt_objects"),
    )
    with (out/"path_metrics.csv").open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if not f.tell():
            writer.writeheader()
        writer.writerow(row)
    print("  training paths: greedy TP=%d/%d | random TP=%d/%d | "
          "random TP not greedy TP=%d | random TP/FP flips=%d | "
          "cross-branch flips=%d | additional GT=%d" %
          (row["greedy_tp"], row["greedy_observations"],
           row["random_tp"], row["random_observations"],
           row["random_tp_not_greedy_tp"], row["random_identity_flips"],
           row["greedy_random_identity_flips"], row["additional_gt_matched"]))
    return row


def branch_loss(logits, obs, nc, random_branch=False):
    bi,ri,ci,y = obs
    if not len(y):
        return logits.sum()*0
    errors = F.binary_cross_entropy_with_logits(logits[bi,ci,ri],y.float(),reduction="none")
    if random_branch:
        # Same image/row/class repeated in multiple sampled paths gets unit
        # aggregate exposure; conflicting labels remain independent observations.
        key = (bi*logits.shape[2]+ri)*nc+ci
        _,inv,cnt = torch.unique(key,return_inverse=True,return_counts=True)
        w = cnt[inv].float().reciprocal()
    else:
        w = torch.ones_like(errors)
    numer = errors.new_zeros(nc).scatter_add_(0,ci,errors*w)
    denom = errors.new_zeros(nc).scatter_add_(0,ci,w)
    return (numer/denom.clamp_min(1e-12)).sum()/(denom>0).sum().clamp_min(1)


def rcpt_loss(logits, main, random_obs, opt):
    g = branch_loss(logits,main,logits.shape[1])
    r = branch_loss(logits,random_obs,logits.shape[1],True)
    return (1-opt.random_weight)*g+opt.random_weight*r,g,r


def checked_step(head, features, optimizer, params, main, random_obs, opt, before):
    """Same-batch backtracking, inherited from the earlier YOLO26 trainer."""
    old = [p.detach().clone() for p in params]
    state = deepcopy(optimizer.state_dict())
    accepted = False
    try:
        optimizer.step()
        delta = [p.detach()-o for p,o in zip(params,old)]
        for attempt in range(opt.step_backtracks+1):
            scale = .5**attempt
            with torch.no_grad():
                for p,o,d in zip(params,old,delta):
                    p.copy_(o+scale*d)
                value = rcpt_loss(scores_from_features(head,features),main,random_obs,opt)[0]
            if torch.isfinite(value) and float(value)<=before+opt.step_check_tol:
                accepted=True
                return True,scale
        return False,0.
    finally:
        if not accepted:
            with torch.no_grad():
                for p,o in zip(params,old):
                    p.copy_(o)
            optimizer.load_state_dict(state)


def binary_metrics(s,y,bins):
    s=np.asarray(s,dtype=np.float64)
    y=np.asarray(y,dtype=np.int32)
    n=len(s)
    empty=dict(n=0,tp=0,fp=0,ece=float("nan"),brier=float("nan"),nll=float("nan"),
               auroc=float("nan"),ap=float("nan"),mean_tp=float("nan"),mean_fp=float("nan"),gap=float("nan"))
    if not n:
        return empty
    ids=np.minimum((np.clip(s,0,1)*bins).astype(int),bins-1)
    counts=np.bincount(ids,minlength=bins)
    abs_error=np.abs(np.bincount(ids,weights=s,minlength=bins)-np.bincount(ids,weights=y,minlength=bins))
    ece=float(abs_error.sum()/n)
    z=np.clip(s,1e-12,1-1e-12)
    pos,neg=int(y.sum()),int(n-y.sum())
    auc,ap=float("nan"),float("nan")
    if pos and neg:
        order=np.argsort(s,kind="mergesort")
        v=s[order]
        starts=np.r_[0,np.flatnonzero(np.diff(v)!=0)+1]
        ends=np.r_[starts[1:],n]
        ranks=np.repeat((starts+1+ends)*.5,ends-starts)
        auc=float((ranks[y[order]==1].sum()-pos*(pos+1)/2)/(pos*neg))
    if pos:
        order=np.argsort(-s,kind="mergesort")
        od=s[order]
        ends=np.r_[np.flatnonzero(np.diff(od)!=0),n-1]
        tp=np.cumsum(y[order])[ends]
        recall=tp/pos
        ap=float(np.sum(np.diff(np.r_[0.,recall])*(tp/(ends+1))))
    elif neg:
        ap=0.
    mt=float(s[y==1].mean()) if pos else float("nan")
    mf=float(s[y==0].mean()) if neg else float("nan")
    return dict(n=n,tp=pos,fp=neg,ece=ece,brier=float(np.mean((s-y)**2)),
                nll=float(np.mean(-y*np.log(z)-(1-y)*np.log1p(-z))),auroc=auc,ap=ap,
                mean_tp=mt,mean_fp=mf,gap=mt-mf)


def probability_metrics(chunks,nc,bins):
    if not chunks:
        raise RuntimeError("Empty validation predictions.")
    s,y,c=(np.concatenate([v[i] for v in chunks]) for i in range(3))
    per={k:binary_metrics(s[c==k],y[c==k],bins) for k in range(nc)}
    pool=binary_metrics(s,y,bins)
    active=[k for k in per if per[k]["n"]]
    both=[k for k in active if per[k]["tp"] and per[k]["fp"]]
    result={**pool,"pooled_ece":pool["ece"],"pooled_auroc":pool["auroc"]}
    for name in ("ece","brier","nll","ap","auroc"):
        keys=both if name=="auroc" else active
        result["macro_"+name]=float(np.mean([per[k][name] for k in keys])) if keys else float("nan")
    result.update(active_classes=len(active),classes_with_tp_fp=len(both),class_coverage_valid=bool(active and both))
    return result,per


@torch.no_grad()
def evaluate_probability(model,loader,head,features,snapshot,opt,device):
    """One model forward: measure fixed initial detections and native O2O detections."""
    model.eval()
    cohorts={"fixed":[],"native":[]}
    for batch in tqdm(loader,desc="RCPT val confidence",leave=False,ncols=110):
        imgs=batch["img"].to(device,non_blocking=True).float()/255.
        features[:] = [None]*len(features)
        _,boxes,live=forward_o2o(model,imgs)
        reference=scores_from_features(head,features,snapshot)
        box_cpu=boxes.cpu().numpy()
        gt=batch_targets(batch,imgs.shape[2],imgs.shape[3])
        for scope,source in (("fixed",reference),("native",live)):
            paths=greedy_list(head,source,opt.conf_thres)
            bi,ri,ci,y=pack_paths(paths,box_cpu,gt,opt.match_iou,device)
            if len(y):
                cohorts[scope].append((live[bi,ci,ri].sigmoid().cpu().numpy(),
                                       y.cpu().numpy(),ci.cpu().numpy()))
    return {k:probability_metrics(v,head.nc,opt.ece_bins) for k,v in cohorts.items()}


def detached_model_copy(model):
    m=deepcopy(model)
    for module in m.modules():
        for key,fn in list(module._forward_pre_hooks.items()):
            if getattr(fn,"_rcpt_o2o_feature_hook",False):
                del module._forward_pre_hooks[key]
    for p in m.parameters():
        p.requires_grad_(False)
    m.eval()
    return m


def evaluate_native(wrapper,model,opt):
    # Native validator may fuse a branch. Give it an isolated model copy.
    from ultralytics.models.yolo.detect import DetectionValidator
    from ultralytics.cfg import DEFAULT_CFG_DICT
    m=detached_model_copy(model)
    m.model[-1].end2end=True
    args=dict(getattr(wrapper,"overrides",{}))
    args.update(data=opt.data,imgsz=opt.imgsz,batch=opt.batch_size,device=opt.device,
                workers=opt.workers,conf=opt.conf_thres,max_det=opt.max_det,nms=False,
                agnostic_nms=False,plots=False,verbose=False,split="val",task="detect",
                mode="val",rect=True,project=str(Path(opt.project)/opt.name/"native_val"),
                name="eval",exist_ok=True)
    if "quantize" in DEFAULT_CFG_DICT:
        args.pop("half",None)
        args["quantize"]=32
    else:
        args["half"]=False
    validator=DetectionValidator(args=args)
    try:
        validator(model=m)
        if not getattr(validator,"end2end",False):
            raise RuntimeError("Native validator did not use end-to-end mode.")
        b=validator.metrics.box
        return dict(precision=float(b.mp),recall=float(b.mr),map50=float(b.map50),map5095=float(b.map))
    finally:
        del validator,m



def make_loaders(data,opt,device,stride):
    from ultralytics.data.dataset import YOLODataset
    from ultralytics.data.build import build_dataloader
    from ultralytics.cfg import get_cfg
    from ultralytics.utils import DEFAULT_CFG
    cfg=get_cfg(DEFAULT_CFG,dict(imgsz=opt.imgsz,batch=opt.batch_size,workers=opt.workers,
                                rect=False,cache=False,task="detect"))
    d=dict(nc=int(data["nc"]),names=data["names"],channels=3)
    def make(split,rect,pad,shuffle):
        ds=YOLODataset(img_path=data[split],imgsz=opt.imgsz,augment=False,hyp=cfg,
                       rect=rect,batch_size=opt.batch_size,stride=stride,pad=pad,data=d,task="detect")
        kw=dict(batch=opt.batch_size,workers=opt.workers,shuffle=shuffle,rank=-1,drop_last=False,device=device)
        accepted=inspect.signature(build_dataloader).parameters
        loader=build_dataloader(ds,**{k:v for k,v in kw.items() if k in accepted})
        return ds,loader
    tr,tl=make("train",False,0.,True)
    va,vl=make("val",True,.5,False)
    if not len(tr) or not len(va):
        raise RuntimeError("Empty dataset.")
    if {str(Path(x).resolve()) for x in tr.im_files}&{str(Path(x).resolve()) for x in va.im_files}:
        raise RuntimeError("Train and val overlap.")
    print("Train: {} images | Val: {} images".format(len(tr),len(va)))
    return tl,vl


def save_ckpt(path,model,epoch,metrics,opt):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(".tmp")
    m=detached_model_copy(model).cpu().float()
    args=dict(getattr(m,"args",{}) or {})
    args.update(task="detect",nms=False,agnostic_nms=False)
    torch.save(dict(model=m,ema=None,epoch=epoch,metrics=metrics,opt=vars(opt),
                    train_args=args,method="RCPT YOLO26 one-to-one",rcpt_version=2),tmp)
    tmp.replace(path)


def alias(source,target):
    tmp=target.with_suffix(".tmp")
    shutil.copy2(str(source),str(tmp))
    tmp.replace(target)


def write_json(path,obj):
    path.write_text(json.dumps(obj,indent=2,default=str),encoding="utf-8")


def log_epoch(out,epoch,metrics,all_prob,losses=None):
    row=dict(epoch=epoch,**metrics)
    if losses is not None:
        row.update(loss=losses[0],greedy_loss=losses[1],random_loss=losses[2],
                   accepted_steps=losses[3],rejected_steps=losses[4])
    else:
        row.update(loss=0.,greedy_loss=0.,random_loss=0.,accepted_steps=0,rejected_steps=0)
    with (out/"epoch_metrics.csv").open("a",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=list(row))
        if not f.tell(): writer.writeheader()
        writer.writerow(row)
    write_json(out/("epoch%03d.json"%epoch),dict(metrics=row,
               fixed_per_class=all_prob["fixed"][1],native_per_class=all_prob["native"][1]))
    print("\nEpoch %d | mAP50=%.6f mAP50-95=%.6f"%(epoch,row["map50"],row["map5095"]))
    for scope in ("fixed","native"):
        p=all_prob[scope][0]
        print("  %s: Macro-ECE=%.6f Pooled-ECE=%.6f Macro-AUROC=%.6f Pooled-AUROC=%.6f TP=%d FP=%d MeanTP=%.4f MeanFP=%.4f"%
              (scope,p["macro_ece"],p["pooled_ece"],p["macro_auroc"],p["pooled_auroc"],p["tp"],p["fp"],p["mean_tp"],p["mean_fp"]))


def flatten_metrics(probs,det):
    fixed=probs["fixed"][0]
    native=probs["native"][0]
    return {**fixed,**det,**{"native_"+k:v for k,v in native.items()}}


def select_fixed_epochs(records,baseline,opt):
    # Keep the earlier YOLO26 selection protocol. Every epoch is saved,
    # even if the joint validation criteria do not select a trained epoch.
    good={e:m for e,m in records.items() if m["class_coverage_valid"]
          and all(math.isfinite(m[k]) for k in ("macro_ece","macro_auroc","macro_ap","pooled_ece","pooled_auroc","map50","map5095"))
          and m["map50"]>=baseline["map50"]-opt.map50_tolerance
          and m["map5095"]>=baseline["map5095"]-opt.map5095_tolerance}
    if not good:
        return {}
    selected={}
    for filename,key,sign in (("best_ece.pt","macro_ece",1),("best_auroc.pt","macro_auroc",-1),
                              ("best_pooled_ece.pt","pooled_ece",1),("best_pooled_auroc.pt","pooled_auroc",-1),
                              ("best_ap.pt","macro_ap",-1)):
        selected[filename]=min(good,key=lambda e:(sign*good[e][key],e))
    eligible={e:m for e,m in good.items() if m["macro_ece"]<=baseline["macro_ece"]+opt.ece_tolerance
              and m["macro_auroc"]>=baseline["macro_auroc"]-opt.auroc_tolerance
              and m["macro_ap"]>=baseline["macro_ap"]-opt.ap_tolerance}
    def pick(pool):
        lo=min(m["macro_ece"] for m in pool.values())
        band={e:m for e,m in pool.items() if m["macro_ece"]<=lo+opt.checkpoint_ece_slack}
        return max(band,key=lambda e:(band[e]["macro_ap"],band[e]["macro_auroc"],-band[e]["macro_ece"],e))
    selected["best.pt"]=pick(eligible) if eligible else 0
    chain={e:m for e,m in eligible.items() if m["macro_ece"]<baseline["macro_ece"]-1e-6
           and (m["macro_auroc"]>baseline["macro_auroc"]+1e-6 or m["macro_ap"]>baseline["macro_ap"]+1e-6)}
    selected["best_chain.pt"]=pick(chain) if chain else 0
    return selected


def select_epochs(records, baseline, opt):
    """Native deployment metrics drive best.pt by default.

    AP here is detection mAP, not binary TP/FP average precision. Keep the
    original fixed-cohort policy separately for exact comparison.
    """
    fixed = select_fixed_epochs(records, baseline, opt)
    selected = {
        ("best_fixed.pt" if name == "best.pt" else "best_fixed_" + name[5:]): e
        for name, e in fixed.items()
    }
    native_keys = ("native_macro_ece", "native_pooled_ece", "native_macro_auroc",
                   "native_pooled_auroc", "native_macro_ap", "map50", "map5095")
    good = {e:m for e,m in records.items()
            if m["native_class_coverage_valid"]
            and m["native_active_classes"] == baseline["native_active_classes"]
            and m["native_classes_with_tp_fp"] == baseline["native_classes_with_tp_fp"]
            and all(math.isfinite(m[k]) for k in native_keys)
            and m["map50"] >= baseline["map50"] - opt.map50_tolerance
            and m["map5095"] >= baseline["map5095"] - opt.map5095_tolerance}
    if not good:
        good = {0:baseline}
    individual = (("best_ece.pt", "native_macro_ece", 1),
                  ("best_auroc.pt", "native_macro_auroc", -1),
                  ("best_pooled_ece.pt", "native_pooled_ece", 1),
                  ("best_pooled_auroc.pt", "native_pooled_auroc", -1),
                  ("best_ap.pt", "native_macro_ap", -1))
    for filename, key, sign in individual:
        selected[filename] = min(good, key=lambda e:(sign*good[e][key], e))
    eligible = {e:m for e,m in good.items()
                if m["native_macro_ece"] <= baseline["native_macro_ece"] + opt.ece_tolerance
                and m["native_macro_auroc"] >= baseline["native_macro_auroc"] - opt.auroc_tolerance}
    def pick(pool):
        if not pool:
            return 0
        lo = min(m["native_macro_ece"] for m in pool.values())
        band = {e:m for e,m in pool.items()
                if m["native_macro_ece"] <= lo + opt.checkpoint_ece_slack}
        return max(band, key=lambda e:(
            band[e]["native_macro_auroc"], band[e]["native_pooled_auroc"],
            -band[e]["native_macro_ece"], band[e]["map5095"], -e))
    selected["best_native.pt"] = pick(eligible)
    chain = {e:m for e,m in eligible.items()
             if m["native_macro_ece"] < baseline["native_macro_ece"] - 1e-6
             and m["native_macro_auroc"] > baseline["native_macro_auroc"] + 1e-6}
    selected["best_native_chain.pt"] = pick(chain)
    if opt.selection == "fixed":
        selected.update(fixed)
    selected["best.pt"] = selected.get("best_fixed.pt", 0) if opt.selection == "fixed" else selected["best_native.pt"]
    selected["best_chain.pt"] = selected.get("best_fixed_chain.pt", 0) if opt.selection == "fixed" else selected["best_native_chain.pt"]
    return selected


def check_path_primitives(device):
    """Small runtime check for STOP and path-ordered class-wise NMS."""
    ids = torch.tensor([2, 0, 4, 1, 3], device=device)
    assert before_stop(ids, 4).tolist() == [2, 0]
    boxes = torch.tensor([[-2., -2., 8., 8.], [-1., -1., 9., 9.],
                          [-2., -2., 8., 8.], [30., 30., 40., 40.]], device=device)
    classes = torch.tensor([0, 0, 1, 0], device=device)
    order = torch.tensor([1, 0, 2, 3], device=device)
    assert ordered_nms(boxes, classes, order, .6, 3).tolist() == [1, 2, 3]
    assert ordered_nms(boxes, classes, order, .6, 2).tolist() == [1, 2]
    print("[PASS] STOP and training-only class-wise NMS preserve path order.")


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo",default="",help="Optional local Ultralytics checkout")
    p.add_argument("--weights",required=True,help="Original dual-head YOLO26 .pt checkpoint")
    p.add_argument("--data",required=True,help="Original detection dataset YAML")
    p.add_argument("--project",default="runs/train")
    p.add_argument("--name",default="rcpt_yolo26_o2o_v2")
    p.add_argument("--device",default="0")
    p.add_argument("--imgsz",type=int,default=640)
    p.add_argument("--batch-size",type=int,default=8)
    p.add_argument("--workers",type=int,default=4)
    p.add_argument("--epochs",type=int,default=12)
    p.add_argument("--lr",type=float,default=1e-5)
    p.add_argument("--conf-thres",type=float,default=.001)
    p.add_argument("--match-iou",type=float,default=.5)
    p.add_argument("--support-per-class",type=int,default=300)
    p.add_argument("--max-det",type=int,default=300)
    p.add_argument("--rollouts",type=int,default=4)
    p.add_argument("--temperatures",default="0.5,1.0,2.0")
    p.add_argument("--exploration-eps",type=float,default=.2)
    p.add_argument("--random-weight",type=float,default=.2)
    p.add_argument("--train-path", choices=("nms", "native"), default="nms",
                   help="Training-only NMS or original NMS-free paths; evaluation always stays native")
    p.add_argument("--train-nms-iou", "--nms-iou", dest="train_nms_iou", type=float, default=.6)
    p.add_argument("--behavior-refresh", type=int, default=1,
                   help="Refresh random behavior scores every N epochs; 0 keeps baseline scores")
    p.add_argument("--selection", choices=("native", "fixed"), default="native",
                   help="Checkpoint policy for best.pt; both scopes are saved")
    p.add_argument("--grad-clip",type=float,default=10.)
    p.add_argument("--step-backtracks",type=int,default=4)
    p.add_argument("--step-check-tol",type=float,default=1e-7)
    p.add_argument("--ece-bins",type=int,default=10)
    p.add_argument("--ece-tolerance",type=float,default=0.)
    p.add_argument("--auroc-tolerance",type=float,default=0.)
    p.add_argument("--ap-tolerance",type=float,default=0.)
    p.add_argument("--map50-tolerance",type=float,default=.005)
    p.add_argument("--map5095-tolerance",type=float,default=.005)
    p.add_argument("--checkpoint-ece-slack",type=float,default=1e-4)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--check-only",action="store_true",help="One train batch plus one val batch; verify native indices and gradients. No saved run.")
    opt=p.parse_args()
    opt.temperatures=[float(v) for v in opt.temperatures.split(",")]
    if (min(opt.epochs,opt.batch_size,opt.imgsz,opt.max_det,opt.rollouts,opt.support_per_class,opt.ece_bins)<1
        or not 0<opt.conf_thres<1 or not 0<opt.match_iou<=1 or not 0<=opt.random_weight<=1
        or not 0<=opt.exploration_eps<1 or min(opt.temperatures)<=0 or opt.lr<=0
        or opt.workers<0 or opt.step_backtracks<0 or opt.behavior_refresh<0
        or not 0<opt.train_nms_iou<=1
        or min(opt.ece_tolerance,opt.auroc_tolerance,opt.ap_tolerance,
               opt.map50_tolerance,opt.map5095_tolerance,opt.checkpoint_ece_slack)<0):
        p.error("Invalid RCPT settings.")
    if opt.support_per_class<opt.max_det:
        p.error("support-per-class must be >= max-det to cover the native Top-K candidates.")
    return opt


def train_batch(model,head,features,snapshot,behavior_snapshot,batch,device,opt,verify=False):
    imgs=batch["img"].to(device,non_blocking=True).float()/255.
    with torch.no_grad():
        features[:] = [None]*len(features)
        native,boxes,raw=forward_o2o(model,imgs)
        reference=scores_from_features(head,features,snapshot)
        if verify:
            verify_native(head,native,boxes,raw,opt.conf_thres)
        behavior = reference if behavior_snapshot is snapshot else scores_from_features(head, features, behavior_snapshot)
        paths, alternate = training_paths(head, reference, behavior, boxes, opt)
        targets=batch_targets(batch,imgs.shape[2],imgs.shape[3])
        cpu_boxes=boxes.cpu().numpy()
        main, gd=pack_paths(paths,cpu_boxes,targets,opt.match_iou,device,return_details=True)
        random_obs, rd=pack_paths(alternate,cpu_boxes,targets,opt.match_iou,device,return_details=True)
        stats=path_diagnostics(gd,rd,boxes.shape[1],head.nc,targets,paths,alternate)
    current=scores_from_features(head,features)
    if verify:
        if not torch.allclose(current.detach(),raw,atol=1e-6,rtol=1e-5):
            raise RuntimeError("Cached classifier logits differ from the official one-to-one head.")
        print("[PASS] Cached classifier logits match original one-to-one logits.")
    return current,main,random_obs,stats


def main():
    opt=parse_args()
    if opt.repo:
        sys.path.insert(0,str(Path(opt.repo).resolve()))
    from ultralytics.data.utils import check_det_dataset
    from ultralytics.utils.torch_utils import select_device
    import ultralytics
    if not Path(opt.weights).is_file():
        raise FileNotFoundError(opt.weights)
    if not Path(opt.data).is_file():
        raise FileNotFoundError(opt.data)
    seed_all(opt.seed)
    device=select_device(opt.device)
    data=check_det_dataset(opt.data)
    names=class_names(data["names"])
    if len(names)!=int(data["nc"]):
        raise RuntimeError("Invalid dataset classes.")
    wrapper,model=make_model(opt.weights,names,device,opt.max_det)
    device=next(model.parameters()).device
    head=model.model[-1]
    stride=int(model.stride.max())
    if opt.imgsz%stride:
        raise ValueError("imgsz must be a multiple of the model stride.")
    params,trainable=freeze_except_classifier(model)
    snapshot=classifier_snapshot(head)
    reference_digest=frozen_digest(model,trainable)
    features,handles=install_feature_cache(head)
    optimizer=torch.optim.AdamW(params,lr=opt.lr,weight_decay=0.)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,opt.epochs,eta_min=opt.lr*.1)
    tl,vl=make_loaders(data,opt,device,stride)
    print("Ultralytics:",ultralytics.__version__,ultralytics.__file__)
    print("RCPT: K={}, eps={}, lambda_g={}, lambda_r={}, per-class support={}".format(
          opt.rollouts,opt.exploration_eps,1-opt.random_weight,opt.random_weight,opt.support_per_class))
    print("Training paths: {} | NMS IoU={} | behavior refresh={} | best.pt scope={}".format(
          opt.train_path,opt.train_nms_iou,opt.behavior_refresh,opt.selection))
    print("Both validation cohorts and detection mAP: native O2O (no NMS)")
    if opt.train_path == "nms":
        check_path_primitives(device)
    try:
        # Always verify one batch against the installed native one-to-one head.
        first=next(iter(tl))
        current,main_obs,random_obs,verify_stats=train_batch(
            model,head,features,snapshot,snapshot,first,device,opt,True)
        loss,g,r=rcpt_loss(current,main_obs,random_obs,opt)
        if len(main_obs[-1])+len(random_obs[-1]) == 0:
            raise RuntimeError("No observations in verification batch.")
        loss.backward()
        if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in params):
            raise RuntimeError("Missing or nonfinite one-to-one gradients.")
        if any(p.grad is not None for name,p in model.named_parameters() if name not in trainable):
            raise RuntimeError("A frozen parameter received gradients.")
        optimizer.zero_grad(set_to_none=True)
        assert_frozen(model,trainable,reference_digest)
        print("[PASS] Only original one-to-one classifier receives gradients.")
        print("Verify loss: %.6f | greedy observations: %d | random observations: %d"%
              (float(loss),len(main_obs[-1]),len(random_obs[-1])))
        print("Verify path diagnostics:", verify_stats)
        del first,current,loss,g,r,main_obs,random_obs,verify_stats

        if opt.check_only:
            batch=next(iter(vl))
            with torch.no_grad():
                imgs=batch["img"].to(device).float()/255.
                native,boxes,logits=forward_o2o(model,imgs)
                verify_native(head,native,boxes,logits,opt.conf_thres)
            print("Check-only passed; no checkpoint changed.")
            return

        out=Path(opt.project)/opt.name
        out.mkdir(parents=True,exist_ok=False)
        epdir=out/"weights"/"epochs"
        epdir.mkdir(parents=True)
        shutil.copy2(opt.data,out/"data.yaml")
        write_json(out/"config.json",{**vars(opt),"end2end":True,"head":"one2one",
                   "sampling":"PL+STOP on fixed reference support",
                   "inference":"native Top-K, no NMS",
                   "training_path_nms":opt.train_path == "nms",
                   "ultralytics_version":ultralytics.__version__,
                   "frozen_digest":reference_digest})
        probs=evaluate_probability(model,vl,head,features,snapshot,opt,device)
        baseline=flatten_metrics(probs,evaluate_native(wrapper,model,opt))
        if not baseline["class_coverage_valid"] or not baseline["native_class_coverage_valid"]:
            raise RuntimeError("Baseline has insufficient TP-FP validation coverage.")
        records={0:baseline}
        log_epoch(out,0,baseline,probs)
        write_json(out/"baseline.json",baseline)
        save_ckpt(epdir/"epoch000.pt",model,0,baseline,opt)
        chosen={}
        for filename,e in select_epochs(records,baseline,opt).items():
            alias(epdir/"epoch000.pt",out/"weights"/filename)
            chosen[filename]=e
        alias(epdir/"epoch000.pt",out/"weights"/"last.pt")
        write_json(out/"weights"/"checkpoint_selection.json",dict(
            selection_scope=opt.selection,best_epochs=chosen,baseline_fallback=True))
        behavior_snapshot=snapshot
        for epoch in range(1,opt.epochs+1):
            model.eval()
            if opt.behavior_refresh and epoch > 1 and (epoch-1) % opt.behavior_refresh == 0:
                behavior_snapshot=classifier_snapshot(head)
            running=np.zeros(3)
            path_counts={}
            steps=accepted=rejected=0
            pbar=tqdm(tl,desc="RCPT O2O %d/%d"%(epoch,opt.epochs),ncols=115)
            for batch in pbar:
                optimizer.zero_grad(set_to_none=True)
                logits,gobs,robs,batch_stats=train_batch(
                    model,head,features,snapshot,behavior_snapshot,batch,device,opt)
                for key,value in batch_stats.items():
                    path_counts[key]=path_counts.get(key,0)+value
                if len(gobs[-1])+len(robs[-1]) == 0:
                    continue
                loss,g,r=rcpt_loss(logits,gobs,robs,opt)
                if not torch.isfinite(loss):
                    raise FloatingPointError("Nonfinite RCPT loss.")
                loss.backward()
                gn=torch.nn.utils.clip_grad_norm_(params,opt.grad_clip)
                if not torch.isfinite(gn):
                    raise FloatingPointError("Nonfinite classifier gradient.")
                ok,scale=checked_step(head,features,optimizer,params,gobs,robs,opt,float(loss.detach()))
                accepted+=int(ok); rejected+=int(not ok)
                running+=np.array([float(loss.detach()),float(g.detach()),float(r.detach())])
                steps+=1
                pbar.set_postfix(loss="%.5f"%(running[0]/steps),accepted=accepted,rejected=rejected)
            if not steps:
                raise RuntimeError("Epoch contained no RCPT observations.")
            schedule.step()
            assert_frozen(model,trainable,reference_digest)
            probs=evaluate_probability(model,vl,head,features,snapshot,opt,device)
            current=flatten_metrics(probs,evaluate_native(wrapper,model,opt))
            if any(current[key]!=baseline[key] for key in ("n","tp","fp")):
                raise RuntimeError("Fixed baseline validation cohort drifted: check preprocessing/grid/GT.")
            records[epoch]=current
            log_epoch(out,epoch,current,probs,(*list(running/steps),accepted,rejected))
            append_path_metrics(out,epoch,path_counts)
            cp=epdir/("epoch%03d.pt"%epoch)
            save_ckpt(cp,model,epoch,current,opt)
            alias(cp,out/"weights"/"last.pt")
            new=select_epochs(records,baseline,opt)
            for filename,e in new.items():
                if chosen.get(filename)!=e:
                    alias(epdir/("epoch%03d.pt"%e),out/"weights"/filename)
            chosen=new
            write_json(out/"weights"/"checkpoint_selection.json",dict(
                       selection_scope=opt.selection,best_epochs=chosen,
                       baseline_fallback=chosen.get("best.pt",0)==0))
            print("Best epochs:",chosen)
        assert_frozen(model,trainable,reference_digest)
        print("Finished:",out.resolve())
        if chosen.get("best.pt",0)==0:
            print("WARNING: best.pt is epoch000.pt (no trained epoch passed joint validation selection). All trained epochs are retained.")
    finally:
        for h in handles:
            h.remove()


if __name__=="__main__":
    main()
