

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
import tempfile
import time
import traceback
import xml.etree.ElementTree as ET
import zipfile
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from PIL import Image
from pycocotools.coco import COCO
from torch.utils.data import DataLoader, Dataset
from torchvision.ops import box_iou

ROOT = Path(__file__).resolve().parent
BATCH, EPOCHS, CAP = 16, 12, 100
TEMPS = [0.5, 1.0, 2.0]
SETTINGS = dict(
    method="RCPT",
    match="path",
    match_iou=0.5,
    nms_iou=None,
    train_nms_iou=None,
    seed=0,
    lr=1e-5,
    bias_lr=0.005,
    trainable=["class_embed.weight", "class_embed.bias"],
    random_weight=0.2,
    batch=BATCH,
    epochs=EPOCHS,
    temperatures=TEMPS,
    rollouts=4,
    exploration=0.2,
    stop_score=0.001,
    max_det=CAP,
    selection="fixed",
    native_diagnostic=True,
    behavior_refresh=1,
    ranking_weight=0.0,
    l2_anchor=0.0,
    fixed_training_path=True,
)


def save(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fingerprint(model, *, exclude_classifier=False):
    digest = hashlib.sha256()
    for key, value in model.state_dict().items():
        if exclude_classifier and key.startswith("class_embed."):
            continue
        tensor = value.detach().cpu().contiguous()
        digest.update(key.encode())
        digest.update(str((tensor.shape, tensor.dtype)).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


# Dataset presets. All file names below are relative to the selected dataset root.
# fmt: off
PRESETS = {
    'coco': {'checkpoint_sha256': 'c22af68745c196ed944e7bd02539a5ee35feac5b5fc93f2d420bf8a249e0ece6',
             'model_slots': [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21,
                             22, 23, 24, 25, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41, 42,
                             43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61,
                             62, 63, 64, 65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84,
                             85, 86, 87, 88, 89, 90],
             'dataset': {'type': 'coco',
                         'profile': 'coco',
                         'train': {'annotations': 'annotations/instances_train2017.json',
                                   'image_roots': ['train2017'],
                                   'expected_images': 118287,
                                   'skip_degenerate_boxes': True},
                         'evaluation': {'annotations': 'annotations/instances_val2017.json',
                                        'image_roots': ['val2017'],
                                        'expected_images': 5000},
                         'names': ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus',
                                   'train', 'truck', 'boat', 'traffic light', 'fire hydrant',
                                   'stop sign', 'parking meter', 'bench', 'bird', 'cat', 'dog',
                                   'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe',
                                   'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
                                   'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat',
                                   'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
                                   'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl',
                                   'banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot',
                                   'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
                                   'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop',
                                   'mouse', 'remote', 'keyboard', 'cell phone', 'microwave', 'oven',
                                   'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase',
                                   'scissors', 'teddy bear', 'hair drier', 'toothbrush']}},
    'voc': {'checkpoint_sha256': 'cb6fda024cb4e351debd213c465435a291afdce82ee82452ab2b778ec6dea5ca',
            'dataset': {'type': 'voc',
                        'profile': 'voc07',
                        'train': {'annotations': 'ImageSets/Main/trainval.txt',
                                  'image_root': 'JPEGImages',
                                  'xml_root': 'Annotations',
                                  'expected_images': 16551},
                        'evaluation': {'annotations': 'ImageSets/Main/test.txt',
                                       'image_root': 'JPEGImages',
                                       'xml_root': 'Annotations',
                                       'expected_images': 4952},
                        'names': ['aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car',
                                  'cat', 'chair', 'cow', 'diningtable', 'dog', 'horse', 'motorbike',
                                  'person', 'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor']},
            'expected_detection': {'map5095': 0.6098299622535706, 'map50': 0.8239886164665222}},
    'aitod': {'checkpoint_sha256': '81e2ea7a8a6d88cabced9dc3866d94c0cb05cc819da6f6bcbfac2711a93f1876',
              'dataset': {'type': 'coco',
                          'profile': 'aitod_v1',
                          'train': {'annotations': 'annotations/aitod_trainval_v1.json',
                                    'image_roots': ['train/images', 'val/images'],
                                    'expected_images': 14018},
                          'evaluation': {'annotations': 'annotations/aitod_test_v1.json',
                                         'image_roots': ['test/images'],
                                         'expected_images': 14018},
                          'names': ['airplane', 'bridge', 'storage-tank', 'ship', 'swimming-pool',
                                    'vehicle', 'person', 'wind-mill']},
              'expected_detection': {'map50': 0.17784913311839554, 'map5095': 0.05417231983897211}},
    'bdd': {'checkpoint_sha256': 'e0ec1c05877299dabf3cad72a0e023241f8614d7872c91d19078abb30be2381c',
            'dataset': {'type': 'bdd2018',
                        'profile': 'coco',
                        'aliases': {'person': 'pedestrian',
                                    'motor': 'motorcycle',
                                    'bike': 'bicycle'},
                        'train': {'annotations': 'downloads/bdd100k_labels_2018.zip',
                                  'prefix': '100k/train/',
                                  'image_root': 'BDD100K/data/images_100k/100k/train',
                                  'image_count': 70000,
                                  'expected_images': 70000},
                        'evaluation': {'annotations': 'downloads/bdd100k_labels_2018.zip',
                                       'prefix': '100k/test/',
                                       'image_root': 'BDD100K/data/images_100k/100k/test',
                                       'image_count': 20000,
                                       'expected_images': 20000},
                        'names': ['pedestrian', 'rider', 'car', 'truck', 'bus', 'train',
                                  'motorcycle', 'bicycle', 'traffic light', 'traffic sign']}},
    'neu': {'checkpoint_sha256': '4872df4271606fa4d7bf457686cc169838af26f0e7061051d0cc7dcb877b571d',
            'dataset': {'type': 'coco',
                        'profile': 'coco',
                        'train': {'image_roots': ['IMAGES'], 'expected_images': 1440},
                        'evaluation': {'image_roots': ['IMAGES'], 'expected_images': 360},
                        'names': ['crazing', 'inclusion', 'patches', 'pitted_surface',
                                  'rolled-in_scale', 'scratches']},
            'expected_detection': {'map50': 0.701914450395318, 'map5095': 0.4076748845711922}},
}

# Exact stratified NEU-DET split. The remaining image numbers are used for training.
NEU_EVAL = {'crazing': [3, 4, 7, 8, 12, 13, 14, 27, 29, 36, 41, 52, 58, 63, 68, 70, 74, 76, 80, 86, 87, 88,
             89, 92, 93, 94, 95, 97, 100, 101, 103, 106, 107, 117, 120, 124, 129, 150, 162, 174,
             183, 193, 195, 196, 197, 203, 205, 206, 218, 222, 223, 234, 254, 255, 256, 257,
             260, 275, 286, 295],
 'inclusion': [2, 12, 20, 24, 35, 41, 44, 45, 46, 47, 49, 56, 57, 66, 72, 94, 98, 100, 105, 110,
               119, 128, 129, 135, 136, 140, 156, 162, 163, 170, 179, 186, 187, 194, 195, 199,
               201, 203, 207, 216, 220, 224, 225, 229, 231, 242, 258, 259, 262, 264, 269, 271,
               274, 279, 285, 291, 292, 296, 297, 300],
 'patches': [6, 12, 16, 17, 18, 19, 23, 24, 29, 35, 43, 50, 54, 57, 85, 86, 94, 96, 97, 104,
             106, 107, 112, 122, 123, 129, 130, 134, 142, 144, 145, 152, 155, 159, 161, 172,
             175, 191, 194, 196, 197, 198, 210, 221, 226, 229, 232, 233, 239, 244, 248, 249,
             250, 270, 271, 277, 285, 289, 295, 299],
 'pitted_surface': [13, 24, 29, 37, 38, 42, 44, 61, 63, 66, 69, 75, 77, 87, 92, 101, 104, 112,
                    120, 121, 125, 126, 131, 132, 135, 137, 141, 144, 146, 156, 159, 161, 175,
                    176, 182, 184, 186, 187, 190, 206, 210, 212, 217, 219, 231, 239, 243, 253,
                    255, 258, 266, 269, 270, 274, 279, 286, 288, 291, 295, 298],
 'rolled-in_scale': [12, 13, 33, 38, 43, 44, 54, 55, 62, 69, 70, 75, 84, 90, 91, 92, 98, 100,
                     109, 112, 115, 118, 124, 127, 131, 134, 142, 143, 150, 160, 170, 181, 186,
                     189, 201, 203, 207, 212, 216, 219, 221, 225, 228, 235, 240, 243, 246, 249,
                     256, 259, 260, 263, 265, 269, 271, 274, 280, 291, 296, 298],
 'scratches': [3, 6, 14, 18, 20, 23, 28, 35, 52, 59, 62, 64, 65, 76, 86, 93, 99, 113, 114, 121,
               125, 126, 128, 132, 138, 139, 142, 143, 149, 153, 154, 159, 167, 176, 183, 189,
               191, 192, 195, 198, 200, 206, 207, 213, 214, 228, 233, 234, 237, 251, 258, 261,
               269, 273, 278, 279, 283, 289, 299, 300]}
# fmt: on


def convert_neu_annotations(dataset, output):
    """Convert NEU-DET XML labels into COCO records in this run's output directory."""
    splits = {"train": "train", "evaluation": "val"}
    held_out = {f"{name}_{i}" for name, indices in NEU_EVAL.items() for i in indices}
    all_ids = {f"{name}_{i}" for name in dataset["names"] for i in range(1, 301)}
    groups = {"train": sorted(all_ids - held_out), "evaluation": sorted(held_out)}
    stems = sorted(all_ids)
    image_ids = {stem: index for index, stem in enumerate(sorted(stems), start=1)}
    classes = {name: index for index, name in enumerate(dataset["names"])}
    output.mkdir()
    for split, name in splits.items():
        root = Path(dataset[split]["image_roots"][0]).parent
        images, annotations = [], []
        for stem in groups[split]:
            doc = ET.parse(root / "ANNOTATIONS" / (stem + ".xml")).getroot()
            width, height = (int(doc.findtext("size/" + dim)) for dim in ("width", "height"))
            image_id = image_ids[stem]
            images.append(dict(id=image_id, file_name=stem + ".jpg", width=width, height=height))
            for obj in doc.findall("object"):
                x1, y1, x2, y2 = (
                    float(obj.findtext("bndbox/" + key)) for key in ("xmin", "ymin", "xmax", "ymax")
                )
                if not (0 <= x1 < x2 <= width and 0 <= y1 < y2 <= height):
                    raise ValueError(f"Invalid NEU-DET bounding box in {stem}.xml")
                difficult = int(obj.findtext("difficult", "0"))
                if difficult not in (0, 1):
                    raise ValueError(f"Invalid difficult flag in {stem}.xml")
                annotations.append(
                    dict(
                        id=len(annotations) + 1,
                        image_id=image_id,
                        category_id=classes[obj.findtext("name")],
                        bbox=[x1, y1, x2 - x1, y2 - y1],
                        area=(x2 - x1) * (y2 - y1),
                        iscrowd=difficult,
                        difficult=difficult,
                    )
                )
        target = output / (name + ".json")
        target.write_text(
            json.dumps(
                dict(
                    images=images,
                    annotations=annotations,
                    categories=[dict(id=index, name=category) for category, index in classes.items()],
                )
            )
        )
        dataset[split]["annotations"] = str(target)


def configure(args, output):
    cfg = deepcopy(PRESETS[args.dataset])
    data = cfg["dataset"]
    cfg.setdefault("model_slots", list(range(len(data["names"]))))
    cfg["checkpoint"] = str(args.weights.resolve())
    if args.weights_sha256 and args.weights_sha256 != cfg["checkpoint_sha256"]:
        cfg["checkpoint_sha256"] = args.weights_sha256
        # Reference AP is specific to the released checkpoint.
        cfg.pop("expected_detection", None)
    cfg["training"] = SETTINGS
    root = args.data_root.resolve()
    for split in ("train", "evaluation"):
        spec = data[split]
        for field in ("annotations", "image_root", "xml_root"):
            if field in spec:
                spec[field] = str(root / spec[field])
        if "image_roots" in spec:
            spec["image_roots"] = [str(root / p) for p in spec["image_roots"]]
    if args.dataset == "neu":
        convert_neu_annotations(data, output / "annotations")
    return cfg


# Detector integration. No changes to the upstream source tree are required.
def prepare_upstream(root):
    if not (root / "models/deformable_detr.py").is_file():
        raise FileNotFoundError(f"Set DETR_ROOT to a Deformable-DETR checkout. Missing model in {root}")
    sys.path.insert(0, str(root))
    prepare_transforms()


def prepare_transforms():
    # Upstream util.misc compares only the first three version characters, so
    # torchvision 0.18 is treated as 0.1. Skip its obsolete empty-tensor helper.
    with patch.object(torchvision.ops.misc, "_NewEmptyTensorOp", None, create=True):
        import util.misc as misc
    misc.interpolate = F.interpolate
    from datasets.coco import make_coco_transforms

    return make_coco_transforms("val")


class DeformableBridge:
    def __init__(self, config, device):
        from main import get_args_parser
        from models.backbone import build_backbone
        from models.deformable_detr import DeformableDETR
        from models.deformable_transformer import build_deforamble_transformer

        self.config, self.device = config, torch.device(device)
        path = Path(config["checkpoint"])
        self.checksum = sha256(path)
        if self.checksum != config["checkpoint_sha256"]:
            raise ValueError("Baseline checkpoint SHA256 differs from locked configuration")
        checkpoint = torch.load(path, map_location="cpu", weights_only=False)
        self.source_epoch = int(checkpoint.get("epoch", -1))
        args = get_args_parser().parse_args([])
        args.device = "cpu"
        state = checkpoint["model"]
        args.num_classes = state["class_embed.0.weight"].shape[0]
        expected = dict(
            backbone="resnet50",
            num_feature_levels=4,
            num_queries=300,
            with_box_refine=False,
            two_stage=False,
            enc_layers=6,
            dec_layers=6,
            hidden_dim=256,
            nheads=8,
            dim_feedforward=1024,
            enc_n_points=4,
            dec_n_points=4,
            position_embedding="sine",
            dilation=False,
        )
        for key, value in expected.items():
            if getattr(checkpoint["args"], key) != value:
                raise ValueError("Nonstandard source architecture: " + key)
        args.position_embedding_scale = checkpoint["args"].position_embedding_scale
        self.args = args
        with patch("models.backbone.is_main_process", return_value=False):
            # Upstream build() hardcodes 91 or 20 classes. Use the checkpoint width.
            self.model = DeformableDETR(
                build_backbone(args),
                build_deforamble_transformer(args),
                num_classes=args.num_classes,
                num_queries=args.num_queries,
                num_feature_levels=args.num_feature_levels,
                aux_loss=args.aux_loss,
                with_box_refine=False,
                two_stage=False,
            )
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval().requires_grad_(False)
        if not all(layer is self.model.class_embed[0] for layer in self.model.class_embed):
            raise ValueError("Expected one shared classification layer")
        self.head_active = False
        self.head = self.model.class_embed[-1]
        if type(self.head) is not torch.nn.Linear or self.head.bias is None:
            raise ValueError("Expected the original shared linear classifier with bias")
        self.slots = config["model_slots"]
        if len(self.slots) != len(config["dataset"]["names"]) or len(set(self.slots)) != len(self.slots):
            raise ValueError("Class names and model slots disagree")
        if any(slot < 0 or slot >= args.num_classes for slot in self.slots):
            raise ValueError("Invalid source classifier slot")
        self.original_fingerprint = fingerprint(self.model)
        self.feature = None
        self.hook = self.model.class_embed[-1].register_forward_pre_hook(self._capture)

    def _capture(self, module, inputs):
        # This shared layer fires six times; overwrite to retain only final decoder features.
        self.feature = inputs[0].detach()

    def enable_original_classifier(self):
        """After feature extraction, unfreeze only the existing shared linear layer."""
        if self.head_active:
            raise RuntimeError("Expected an unused native classifier")
        self.assert_frozen()
        self.frozen_fingerprint = fingerprint(self.model, exclude_classifier=True)
        self.close()
        self.head.requires_grad_(True)
        self.head_active = True
        return self.head

    @torch.no_grad()
    def extract_prepared(self, tensor, shape):
        """Run a frozen forward on an image already decoded and transformed by a worker."""
        if self.head_active:
            raise RuntimeError("Baseline extraction must finish before classifier updates")
        from models.ops.functions.ms_deform_attn_func import ms_deform_attn_core_pytorch
        from util.box_ops import box_cxcywh_to_xyxy
        from util.misc import nested_tensor_from_tensor_list

        self.feature = None

        # The original extension has no CPU kernel; use its bundled reference only for CPU checks.
        def reference_attention(value, shapes, start, locations, weights, step):
            return ms_deform_attn_core_pytorch(value, shapes, locations, weights)

        attention = (
            patch(
                "models.ops.modules.ms_deform_attn.MSDeformAttnFunction.apply",
                side_effect=reference_attention,
            )
            if self.device.type == "cpu"
            else nullcontext()
        )
        with attention:
            outputs = self.model(nested_tensor_from_tensor_list([tensor]).to(self.device))
        features = self.feature[0]
        reference = self.model.class_embed[-1](features)
        torch.testing.assert_close(reference, outputs["pred_logits"][0], rtol=1e-5, atol=1e-6)
        # A call above also fires the hook; retain the correctly batched local tensor.
        height, width = shape
        boxes = box_cxcywh_to_xyxy(outputs["pred_boxes"][0]) * features.new_tensor(
            [width, height, width, height]
        )
        if not torch.isfinite(boxes).all() or not torch.isfinite(reference).all():
            raise ValueError("Non-finite frozen detector output")
        return features.detach(), boxes.detach(), reference.detach()

    def assert_frozen(self):
        if self.head_active:
            active = {id(p) for p in self.model.parameters() if p.requires_grad}
            if (
                self.model.training
                or self.head is not self.model.class_embed[-1]
                or active != {id(self.head.weight), id(self.head.bias)}
            ):
                raise RuntimeError("Only the native shared classifier weight and bias may be updated")
            if fingerprint(self.model, exclude_classifier=True) != self.frozen_fingerprint:
                raise RuntimeError("A frozen parameter or buffer changed")
            return
        if self.model.training or any(p.requires_grad for p in self.model.parameters()):
            raise RuntimeError("Frozen detector was switched into trainable mode")
        if fingerprint(self.model) != self.original_fingerprint:
            raise RuntimeError("Baseline parameters or buffers changed")

    def export(self, path, metadata):
        state = {
            key: value.detach().cpu()
            for key, value in self.model.state_dict().items()
            if not key.startswith("class_embed.")
        }
        head_state = {key: value.detach().cpu() for key, value in self.head.state_dict().items()}
        for index in range(len(self.model.class_embed)):
            state.update({f"class_embed.{index}.{key}": value for key, value in head_state.items()})
        args = deepcopy(self.args)
        args.calibration_hidden_dim = 0
        payload = dict(
            model=state,
            args=args,
            classes=self.config["dataset"]["names"],
            format="deformable-detr-rcpt-v1",
            rcpt=metadata,
        )
        path = Path(path)
        temporary = path.with_suffix(".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)

    def close(self):
        self.hook.remove()
        self.feature = None


# Dataset indexing and ground truth.
@dataclass
class Sample:
    path: Path
    image_id: int
    shape: tuple
    boxes: torch.Tensor
    classes: torch.Tensor
    difficult: torch.Tensor
    crowd_boxes: torch.Tensor
    crowd_classes: torch.Tensor


def make_sample(path, image_id, shape, boxes, classes, difficult=None, crowd=None):
    boxes = torch.as_tensor(np.asarray(boxes, dtype=np.float32).reshape(-1, 4))
    classes = torch.as_tensor(classes, dtype=torch.long)
    difficult = (
        torch.zeros(len(boxes), dtype=torch.bool)
        if difficult is None
        else torch.as_tensor(difficult, dtype=torch.bool)
    )
    crowd = (
        torch.zeros(len(boxes), dtype=torch.bool)
        if crowd is None
        else torch.as_tensor(crowd, dtype=torch.bool)
    )
    return Sample(
        path,
        int(image_id),
        tuple(shape),
        boxes[~crowd],
        classes[~crowd],
        difficult[~crowd],
        boxes[crowd],
        classes[crowd],
    )


def voc_id(value):
    return int("2021" + str(value).replace("_", ""))


class DetectionData:
    def __init__(self, config, split, *, preview=False):
        self.config, self.split, self.names = config, split, config["names"]
        self.profile = config["profile"]
        spec = config[split]
        self.expected_images = spec["expected_images"]

        def selected(items):
            if len(items) != self.expected_images:
                raise ValueError(f"Expected {self.expected_images} {split} annotations, found {len(items)}")
            return items[:1] if preview else items

        self.skip_degenerate_boxes = spec.get("skip_degenerate_boxes", False)
        if self.skip_degenerate_boxes and (split != "train" or config["type"] != "coco"):
            raise ValueError("Skipping degenerate boxes is only supported for COCO-format training")
        self.coco, self.zip = None, None
        self.records = []
        self.source = Path(spec["annotations"])
        source_digest = sha256(self.source)
        kind = config["type"]
        if kind == "coco":
            self.coco = COCO(str(self.source))
            self.category_ids = sorted(self.coco.cats)
            if [self.coco.cats[c]["name"] for c in self.category_ids] != self.names:
                raise ValueError("Dataset category order differs from configuration")
            self.id_to_class = {c: i for i, c in enumerate(self.category_ids)}
            roots = [Path(p) for p in spec["image_roots"]]
            files = None
            for image_id in selected(sorted(self.coco.imgs)):
                meta = self.coco.imgs[image_id]
                candidates = [p / meta["file_name"] for p in roots if (p / meta["file_name"]).is_file()]
                if not candidates:
                    if files is None:
                        files = {}
                        for root in roots:
                            for path in root.rglob("*"):
                                if path.suffix.lower() in (".jpg", ".jpeg", ".png"):
                                    if path.name in files:
                                        raise ValueError("Duplicate image basename")
                                    files[path.name] = path
                    candidates = [files[meta["file_name"]]] if meta["file_name"] in files else []
                if len(candidates) != 1:
                    raise ValueError("Missing or ambiguous image: " + meta["file_name"])
                self.records.append((candidates[0].resolve(), image_id, (meta["height"], meta["width"])))
        elif kind == "voc":
            root = Path(spec["image_root"])
            stems = [s.strip() for s in self.source.read_text().splitlines() if s.strip()]
            stems = selected(stems)
            annotations = [str(Path(spec["xml_root"]) / (s + ".xml")) for s in stems]
            xml_digest = hashlib.sha256()
            self.xmls = {}
            for stem, path in zip(stems, annotations):
                raw = Path(path).read_bytes()
                xml_digest.update(stem.encode() + b"\0" + raw)
                doc = ET.fromstring(raw)
                image_id = voc_id(stem)
                self.xmls[image_id] = doc
                self.records.append(
                    (
                        (root / (stem + ".jpg")).resolve(),
                        image_id,
                        (int(doc.findtext("size/height")), int(doc.findtext("size/width"))),
                    )
                )
            source_digest += ":" + xml_digest.hexdigest()
        elif kind == "bdd2018":
            self.zip = zipfile.ZipFile(self.source)
            members = {
                Path(n).stem: n
                for n in self.zip.namelist()
                if n.startswith(spec["prefix"]) and n.endswith(".json")
            }
            names = selected(sorted(members))
            images = Path(spec["image_root"])
            if preview:
                # Avoid scanning every file in each shard for a one-image check.
                filename = names[0] + ".jpg"
                candidate = images / filename
                if not candidate.is_file():
                    for directory in sorted(images.iterdir()):
                        if (directory / filename).is_file():
                            candidate = directory / filename
                            break
                    else:
                        candidate = next(images.rglob(filename), candidate)
                files = {names[0]: candidate.resolve()}
            else:
                files = {p.stem: p.resolve() for p in images.rglob("*.jpg")}
            if not preview and (len(files) != spec["image_count"] or not set(members) <= set(files)):
                raise ValueError("BDD source inventory mismatch")
            if split == "evaluation" and set(files) != set(names):
                raise ValueError("BDD evaluation labels incomplete")
            self.members = {}
            for i, name in enumerate(names, 1):
                self.records.append((files[name], i, (720, 1280)))
                self.members[i] = members[name]
            self.category_ids = list(range(1, len(self.names) + 1))
            if split == "evaluation":
                images, annotations = [], []
                for i in range(len(self.records)):
                    sample = self[i]
                    images.append(
                        dict(id=sample.image_id, file_name=sample.path.name, width=1280, height=720)
                    )
                    for boxes, classes, crowd in [
                        (sample.boxes, sample.classes, 0),
                        (sample.crowd_boxes, sample.crowd_classes, 1),
                    ]:
                        for box, cls in zip(boxes.tolist(), classes.tolist()):
                            x, y, x2, y2 = box
                            annotations.append(
                                dict(
                                    id=len(annotations) + 1,
                                    image_id=sample.image_id,
                                    category_id=cls + 1,
                                    bbox=[x, y, x2 - x, y2 - y],
                                    area=(x2 - x) * (y2 - y),
                                    iscrowd=crowd,
                                )
                            )
                self.coco = COCO()
                self.coco.dataset = dict(
                    images=images,
                    annotations=annotations,
                    categories=[dict(id=i + 1, name=n) for i, n in enumerate(self.names)],
                )
                self.coco.createIndex()
        else:
            raise ValueError("Unsupported dataset type: " + kind)
        self.paths = [r[0] for r in self.records]
        self.ids = [r[1] for r in self.records]
        if len(set(self.paths)) != len(self.paths) or len(set(self.ids)) != len(self.ids):
            raise ValueError("Duplicate split image or ID")
        expected = 1 if preview else self.expected_images
        if len(self.records) != expected or any(not p.is_file() for p in self.paths):
            raise ValueError("Full split image count/membership mismatch")
        self.signature = dict(
            source=str(self.source),
            source_sha256=source_digest,
            images=len(self),
            image_paths_sha256=hashlib.sha256("\n".join(map(str, self.paths)).encode()).hexdigest(),
            names=self.names,
            profile=self.profile,
            spec=spec,
        )

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path, image_id, shape = self.records[index]
        boxes, classes, difficult, crowd = [], [], [], []
        if self.config["type"] == "voc":
            for obj in self.xmls[image_id].findall("object"):
                name = obj.findtext("name")
                if name not in self.names:
                    raise ValueError("Unknown VOC class")
                b = obj.find("bndbox")
                x, y, x2, y2 = [float(b.findtext(k)) for k in ["xmin", "ymin", "xmax", "ymax"]]
                boxes.append([x - 1, y - 1, x2, y2])
                classes.append(self.names.index(name))
                difficult.append(bool(int(obj.findtext("difficult", "0"))))
                crowd.append(False)
        elif self.config["type"] == "bdd2018":
            record = json.loads(self.zip.read(self.members[image_id]))
            if Path(record["name"]).stem != path.stem or len(record["frames"]) != 1:
                raise ValueError("BDD record/image mismatch")
            aliases = self.config["aliases"]
            for obj in record["frames"][0].get("objects", []):
                if "box2d" not in obj:
                    continue
                raw = np.asarray([obj["box2d"][k] for k in ["x1", "y1", "x2", "y2"]], dtype=np.float64)
                if not np.isfinite(raw).all():
                    raise ValueError("Non-finite BDD box")
                b = raw.copy()
                b[[0, 2]] = b[[0, 2]].clip(0, 1280)
                b[[1, 3]] = b[[1, 3]].clip(0, 720)
                if (raw[2:] <= raw[:2]).any() or (
                    b.astype(np.float32)[2:] <= b.astype(np.float32)[:2]
                ).any():
                    continue
                boxes.append(b)
                classes.append(self.names.index(aliases.get(obj["category"], obj["category"])))
                flag = obj.get("attributes", {}).get("crowd", False)
                if not isinstance(flag, (bool, int)):
                    raise ValueError("Unexpected BDD crowd flag")
                difficult.append(False)
                crowd.append(bool(flag))
        else:
            for ann in self.coco.imgToAnns.get(image_id, []):
                x, y, w, h = ann["bbox"]
                if not np.isfinite([x, y, w, h, ann["area"]]).all():
                    raise ValueError("Non-finite COCO GT")
                b = [max(0, x), max(0, y), min(shape[1], x + w), min(shape[0], y + h)]
                if w <= 0 or h <= 0 or b[2] <= b[0] or b[3] <= b[1] or ann["area"] <= 0:
                    if self.skip_degenerate_boxes:
                        continue
                    raise ValueError(f"Degenerate GT annotation {ann['id']} in image {image_id}")
                boxes.append(b)
                classes.append(self.id_to_class[ann["category_id"]])
                difficult.append(False)
                crowd.append(bool(ann.get("iscrowd", 0)))
        return make_sample(path, image_id, shape, boxes, classes, difficult, crowd)

    def close(self):
        if self.zip is not None:
            self.zip.close()


def load_pair(config, *, preview=False):
    train = DetectionData(config, "train", preview=preview)
    try:
        evaluation = DetectionData(config, "evaluation", preview=preview)
    except BaseException:
        train.close()
        raise
    if set(train.paths) & set(evaluation.paths) or {p.name for p in train.paths} & {
        p.name for p in evaluation.paths
    }:
        train.close()
        evaluation.close()
        raise ValueError("Training and evaluation image paths/basenames overlap")
    return train, evaluation


# Frozen feature extraction and optional three-GPU AI-TOD execution.
def keep_prepared(value):
    return value


class PreparedImages(Dataset):
    """Only image paths and shapes travel to workers, without models or annotation stores."""

    def __init__(self, records, indices):
        self.records = [records[i] for i in indices]
        self.indices = list(indices)
        self.transform = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        if self.transform is None:
            # Initialize after spawn so the unmodified upstream package can be imported.
            self.transform = prepare_transforms()
            if list(self.transform.transforms[0].sizes) != [800]:
                raise ValueError("Expected deterministic short side 800")
        path, _, shape = self.records[index]
        with Image.open(path) as image:
            image = image.convert("RGB")
            if image.size != (shape[1], shape[0]):
                raise ValueError("Image dimensions changed")
            tensor, _ = self.transform(image, None)
        return self.indices[index], tensor, shape


def linear_batch(x, weights, devices):
    # Gradients of device copies flow back to the same native weight and bias.
    # Gather before the two global macro reductions, even for the last short batch.
    w, b = weights
    if not devices:
        return F.linear(x.to(w.device), w, b)
    parts = x.tensor_split(min(len(x), len(devices)))
    return torch.cat(
        [F.linear(part.to(d), w.to(d), b.to(d)).to(w.device) for part, d in zip(parts, devices)]
    )


def check_parallel_head(head, devices):
    # Compare forward and backward without changing the classifier.
    params = tuple(v.detach().requires_grad_() for v in (head.weight, head.bias))
    for size in (16, 2):
        x = torch.randn(size, 300, head.in_features, generator=torch.Generator().manual_seed(17))
        a = linear_batch(x, params, ())
        b = linear_batch(x, params, devices)
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
        for g, h in zip(
            torch.autograd.grad(a.square().mean(), params), torch.autograd.grad(b.square().mean(), params)
        ):
            torch.testing.assert_close(g, h, rtol=1e-4, atol=1e-6)
    print("Parallel head forward and backward checks passed", flush=True)


def parallel_extract(bridges, data, split, progress, num_workers=12):
    cache = torch.empty(len(data), 300, 260, dtype=torch.float32)
    counts = [0] * len(bridges)
    lock = Lock()

    def status():
        progress(
            "extracting",
            split=split,
            images=sum(counts),
            total=len(data),
            by_device=counts.copy(),
            num_workers=num_workers,
        )

    status()

    @torch.no_grad()
    def worker(rank, bridge):
        with torch.cuda.device(bridge.device):
            indices = range(rank, len(data), len(bridges))
            workers = num_workers // len(bridges) + int(rank < num_workers % len(bridges))
            dataset = PreparedImages(data.records, indices)
            options = dict(
                batch_size=None,
                num_workers=workers,
                collate_fn=keep_prepared,
                pin_memory=True,
                generator=torch.Generator().manual_seed(rank),
            )
            if workers:
                options.update(multiprocessing_context="spawn", prefetch_factor=2)
            for i, tensor, shape in DataLoader(dataset, **options):
                x, boxes, _ = bridge.extract_prepared(tensor, shape)
                cache[i].copy_(torch.cat([x, boxes], 1).cpu())
                with lock:
                    counts[rank] += 1
                    if sum(counts) % 250 == 0 or counts[rank] in (1, 10, 50):
                        status()

    with ThreadPoolExecutor(max_workers=len(bridges)) as pool:
        jobs = [pool.submit(worker, r, b) for r, b in enumerate(bridges)]
        for job in jobs:
            job.result()
    if sum(counts) != len(data):
        raise RuntimeError("Incomplete feature coverage")
    for bridge in bridges:
        bridge.assert_frozen()
    status()
    center = None
    if split == "train":
        center = cache[:, :, :256].sum(1, dtype=torch.float64).mean(0).div(300).float()
    return cache, center


@torch.no_grad()
def extract(bridge, data, directory, split, progress, num_workers=4):
    # Store FP32 decoder features and xyxy boxes. Recompute cheap linear logits on demand.
    disk = np.memmap(directory / (split + ".f32"), dtype="float32", mode="w+", shape=(len(data), 300, 260))
    total = torch.zeros(256, dtype=torch.float64)
    progress("extracting", split=split, images=0, total=len(data), num_workers=num_workers)
    images = PreparedImages(data.records, range(len(data)))
    options = dict(
        batch_size=None,
        num_workers=num_workers,
        collate_fn=keep_prepared,
        pin_memory=True,
        generator=torch.Generator().manual_seed(0),
    )
    if num_workers:
        options.update(multiprocessing_context="spawn", prefetch_factor=2)
    for i, tensor, shape in DataLoader(images, **options):
        x, boxes, _ = bridge.extract_prepared(tensor, shape)
        sample = torch.cat([x, boxes], dim=1).cpu()
        disk[i] = sample.numpy()
        if split == "train":
            total += sample[:, :256].sum(0, dtype=torch.float64)
        if (i + 1) % 250 == 0 or i + 1 in (1, 10, 50, len(data)):
            progress("extracting", split=split, images=i + 1, total=len(data), num_workers=num_workers)
    disk.flush()
    bridge.assert_frozen()
    return torch.from_numpy(disk), (total / (len(data) * 300)).float()


# RCPT matching. Training follows path order. Evaluation uses IoU order.
@dataclass
class Context:
    queries: torch.Tensor
    classes: torch.Tensor
    labels: torch.Tensor
    boxes: torch.Tensor
    valid: torch.Tensor


@torch.no_grad()
def label_context(queries, classes, boxes, sample, threshold=0.5, *, score_ordered=False):
    """Assign one-to-one TP/FP labels, ignoring difficult or crowd regions."""
    device = boxes.device
    gt, gc = sample.boxes.to(device), sample.classes.to(device)
    difficult = sample.difficult.to(device)
    valid = torch.ones(len(boxes), dtype=torch.bool, device=device)
    if len(boxes) and len(gt) and difficult.any():
        overlaps = box_iou(boxes, gt).masked_fill(classes[:, None] != gc[None], -1)
        values, indices = overlaps.max(1)
        valid &= ~((values >= threshold) & difficult[indices])
    gt, gc = gt[~difficult], gc[~difficult]
    labels = torch.zeros(len(boxes), dtype=torch.bool, device=device)
    if len(boxes) and len(gt):
        overlaps = box_iou(gt, boxes)
        eligible = (overlaps >= threshold) & (gc[:, None] == classes[None]) & valid[None]
        rows, cols = torch.where(eligible)
        # Stable tie rule: GT index followed by candidate identity, independent of path permutation.
        r, c, scores = rows.tolist(), cols.tolist(), overlaps[rows, cols].tolist()
        qids, cids = queries.tolist(), classes.tolist()
        pairs = list(zip(r, c, scores))
        if score_ordered:
            # Give the earliest baseline detection its best available ground truth.
            def sort_key(pair):
                return (pair[1], -pair[2], pair[0])
        else:

            def sort_key(pair):
                return (-pair[2], pair[0], qids[pair[1]], cids[pair[1]])

        used_gt, used_det = set(), set()
        for g, d, _ in sorted(pairs, key=sort_key):
            if g not in used_gt and d not in used_det:
                labels[d] = True
                used_gt.add(g)
                used_det.add(d)
    crowd = sample.crowd_boxes.to(device)
    if len(boxes) and len(crowd):
        cc = sample.crowd_classes.to(device)
        lo = torch.maximum(boxes[:, None, :2], crowd[None, :, :2])
        hi = torch.minimum(boxes[:, None, 2:], crowd[None, :, 2:])
        ioa = (hi - lo).clamp_min(0).prod(-1) / (boxes[:, 2:] - boxes[:, :2]).clamp_min(1e-9).prod(-1)[
            :, None
        ]
        ignored = ((ioa >= threshold) & (classes[:, None] == cc[None])).any(1)
        valid &= labels | ~ignored
    return Context(queries, classes, labels, boxes, valid)


@torch.no_grad()
def native_context(logits, boxes, model_slots, sample, max_det=100, threshold=0.5, *, score_ordered=False):
    """Apply global Top-K across all head slots before dropping unmapped COCO IDs."""
    flat = logits.sigmoid().flatten()
    selected = flat.topk(min(max_det, flat.numel()), sorted=True).indices
    queries, slots = selected // logits.shape[1], selected % logits.shape[1]
    lookup = torch.full((logits.shape[1],), -1, dtype=torch.long, device=logits.device)
    lookup[torch.as_tensor(model_slots, device=logits.device)] = torch.arange(
        len(model_slots), device=logits.device
    )
    classes = lookup[slots]
    keep = classes >= 0
    return label_context(
        queries[keep], classes[keep], boxes[queries[keep]], sample, threshold, score_ordered=score_ordered
    )


def context_arrays(context, logits, slots):
    mask = context.valid
    q, c, y = context.queries[mask], context.classes[mask], context.labels[mask]
    device = logits.device
    scores = logits[q.to(device), torch.as_tensor(slots, device=device)[c.to(device)]].sigmoid()
    return scores.detach().cpu().numpy(), y.cpu().numpy(), c.cpu().numpy()


def sample_paths(scores, generator, temperatures, rollouts=4):
    # Gumbel top-k with an extra STOP category, exactly one draw per candidate.
    n, m = scores.shape
    shape = (n, rollouts, 1)
    temp = torch.tensor(temperatures)[torch.randint(len(temperatures), shape, generator=generator)]
    logits = torch.cat([scores, scores.new_full((n, 1), 0.001)], 1).clamp_min(1e-12).log()
    logits = logits[:, None, :] / temp
    weights = 0.8 * logits.softmax(-1) + 0.2 / (m + 1)
    u = torch.rand(weights.shape, generator=generator).clamp_(1e-7, 1 - 1e-7)
    ids = (weights.log() - (-u.log()).log()).topk(100).indices
    return ids.masked_fill((ids == m).cumsum(-1) > 0, -1)


def pack(paths, nclass):
    # One row per image. Exposures are local to a branch and image, never shared across GT matches.
    ids, labels, valid = [], [], []
    for contexts in paths:

        def padded(values):
            return F.pad(values, (0, CAP - len(values)))

        ids.append(torch.cat([padded(c.queries * nclass + c.classes) for c in contexts]))
        labels.append(torch.cat([padded(c.labels) for c in contexts]))
        valid.append(torch.cat([padded(c.valid) for c in contexts]))
    ids, labels, valid = torch.stack(ids), torch.stack(labels).float(), torch.stack(valid).float()
    counts = valid.new_zeros(len(paths), 300 * nclass)
    counts.scatter_add_(1, ids, valid)
    return ids, labels, valid / counts.gather(1, ids).clamp_min(1)


@torch.no_grad()
def branches(reference, behavior, boxes, samples, slots, draw):
    # Keep the detector's own global Top-100. PL draws use only real dataset categories
    # (e.g. the 80 valid category ids in the original 91-output COCO head).
    ids = sample_paths(behavior[:, :, slots].sigmoid().flatten(1).cpu(), draw, TEMPS)
    main, random_paths = [], []
    for ref, paths, bb, s in zip(reference.cpu(), ids, boxes, samples):
        main.append([native_context(ref, bb, slots, s, score_ordered=True)])
        contexts = []
        for path in paths:
            chosen = path[path >= 0]
            q, c = chosen // len(slots), chosen % len(slots)
            contexts.append(label_context(q, c, bb[q], s, score_ordered=True))
        random_paths.append(contexts)
    return pack(main, len(slots)), pack(random_paths, len(slots))


def macro_bce(logits, branch, batch):
    ids, labels, weights = (a[batch] for a in branch)
    nclass = logits.size(-1)
    errors = F.binary_cross_entropy_with_logits(logits.flatten(1).gather(1, ids), labels, reduction="none")
    counts = weights.new_zeros(nclass).scatter_add_(0, (ids % nclass).flatten(), weights.flatten())
    return (errors * weights / counts[ids % nclass].clamp_min(1)).sum() / counts.count_nonzero().clamp_min(
        1
    )


def original_head_optimizer(bridge, weight_lr, bias_lr):
    head = bridge.enable_original_classifier()
    optimizer = torch.optim.Adam(
        [
            dict(params=[head.weight], lr=weight_lr),
            dict(params=[head.bias], lr=bias_lr),
        ]
    )
    params = [p for group in optimizer.param_groups for p in group["params"]]
    if (
        len(params) != 2
        or params[0] is not bridge.model.class_embed[-1].weight
        or params[1] is not bridge.model.class_embed[-1].bias
    ):
        raise RuntimeError("Only the original linear weight and bias are allowed")
    return optimizer


@torch.no_grad()
def centered_step(head, optimizer, center):
    """Apply Adam on centered features but keep the stored head valid for raw inputs."""
    weight, bias = head.weight, head.bias
    if weight.grad is None or bias.grad is None or center.requires_grad:
        raise RuntimeError("Expected both native gradients and a frozen feature mean")
    # dL/dW for (x - mean) instead of x. Each original bias gets its own gradient.
    weight.grad.sub_(bias.grad[:, None] * center)
    torch.nn.utils.clip_grad_norm_([weight, bias], 10.0, error_if_nonfinite=True)
    before = weight.detach().clone()
    optimizer.step()
    # Translate the centered-coordinate optimizer step back to the raw-input bias.
    bias.sub_((weight - before) @ center)


# Evaluation and checkpoint selection.
def binary_metrics(scores, labels, bins=10):
    scores, labels = np.asarray(scores, dtype=np.float64), np.asarray(labels, dtype=bool)
    if len(scores) != len(labels) or not np.isfinite(scores).all() or ((scores < 0) | (scores > 1)).any():
        raise ValueError("Invalid calibration observations")
    n = len(scores)
    positive = int(labels.sum())
    negative = n - positive
    result = dict(n=n, tp=positive, fp=negative, ece=None, brier=None, nll=None, auroc=None, ap=None)
    if not n:
        return result
    bin_ids = np.minimum((scores * bins).astype(int), bins - 1)
    result["ece"] = float(
        sum(
            np.mean(bin_ids == i) * abs(scores[bin_ids == i].mean() - labels[bin_ids == i].mean())
            for i in range(bins)
            if (bin_ids == i).any()
        )
    )
    result["brier"] = float(np.mean((scores - labels) ** 2))
    clipped = scores.clip(1e-12, 1 - 1e-12)
    result["nll"] = float(np.mean(-(labels * np.log(clipped) + (~labels) * np.log1p(-clipped))))
    if positive and negative:
        order = np.argsort(scores, kind="mergesort")
        ordered = scores[order]
        starts = np.r_[0, np.flatnonzero(ordered[1:] != ordered[:-1]) + 1]
        ends = np.r_[starts[1:], n]
        ranks = np.empty(n)
        ranks[order] = np.repeat((starts + 1 + ends) / 2, ends - starts)
        result["auroc"] = float(
            (ranks[labels].sum() - positive * (positive + 1) / 2) / (positive * negative)
        )
    if positive:
        order = np.argsort(-scores, kind="mergesort")
        tp = np.cumsum(labels[order])
        fp = np.cumsum(~labels[order])
        ends = np.r_[np.flatnonzero(np.diff(scores[order]) != 0), n - 1]
        recall = tp[ends] / positive
        precision = tp[ends] / (tp[ends] + fp[ends])
        result["ap"] = float(np.sum(np.diff(np.r_[0, recall]) * precision))
    else:
        result["ap"] = 0.0
    return result


def probability_report(chunks, names, bins=10, reference_classes=None):
    arrays = [np.concatenate([c[i] for c in chunks]) for i in range(3)] if chunks else [np.empty(0)] * 3
    scores, labels, classes = arrays
    per_class = {
        name: binary_metrics(scores[classes == i], labels[classes == i], bins)
        for i, name in enumerate(names)
    }
    if reference_classes is None:
        reference_classes = dict(
            present=[name for name, r in per_class.items() if r["n"]],
            auc=[name for name, r in per_class.items() if r["tp"] and r["fp"]],
        )
    macro = {}
    for metric in ["ece", "brier", "nll", "ap", "auroc"]:
        scope = reference_classes["auc" if metric == "auroc" else "present"]
        values = [per_class[name][metric] for name in scope]
        macro["macro_" + metric] = (
            float(np.mean(values)) if values and all(v is not None for v in values) else None
        )
    return dict(
        pooled=binary_metrics(scores, labels, bins),
        per_class=per_class,
        reference_classes=reference_classes,
        class_coverage_valid=bool(reference_classes["present"] and reference_classes["auc"])
        and all(per_class[name]["n"] for name in reference_classes["present"]),
        **macro,
    )


class VocEvaluator:
    """VOC07 eleven-point AP at IoU 0.50 through 0.95, with VOC text precision."""

    def __init__(self, data):
        self.data = data
        self.img_ids = []
        self.predictions = [[] for _ in data.names]
        self.AP = torch.zeros(len(data.names), 10)

    def update(self, predictions):
        for image_id, pred in predictions.items():
            self.img_ids.append(image_id)
            for box, label, score in zip(
                pred["boxes"].tolist(), pred["labels"].tolist(), pred["scores"].tolist()
            ):
                x, y, x2, y2 = box
                coords = [float(f"{v:.1f}") for v in (x + 1, y + 1, x2, y2)]
                self.predictions[label].append((image_id, float(f"{score:.3f}"), coords))

    def accumulate(self):
        for label, name in enumerate(self.data.names):
            gt = {}
            total = 0
            for image_id, doc in self.data.xmls.items():
                objects = [obj for obj in doc.findall("object") if obj.findtext("name") == name]
                if not objects:
                    continue
                coords = np.array(
                    [
                        [float(obj.findtext("bndbox/" + k)) for k in ("xmin", "ymin", "xmax", "ymax")]
                        for obj in objects
                    ]
                )
                difficult = [bool(int(obj.findtext("difficult", "0"))) for obj in objects]
                total += len(objects) - sum(difficult)
                gt[image_id] = coords, difficult
            predictions = self.predictions[label]
            if not predictions or not total:
                continue
            order = np.argsort(-np.array([pred[1] for pred in predictions]))
            hits = np.zeros((10, len(order)))
            errors = np.ones_like(hits)
            assigned = [set() for _ in range(10)]
            for rank, index in enumerate(order):
                image_id, _, box = predictions[index]
                if image_id not in gt:
                    continue
                boxes, difficult = gt[image_id]
                extent = np.minimum(boxes[:, 2:], box[2:]) - np.maximum(boxes[:, :2], box[:2]) + 1
                intersection = extent.clip(min=0).prod(axis=1)
                area = (box[2] - box[0] + 1) * (box[3] - box[1] + 1)
                iou = intersection / (area + (boxes[:, 2:] - boxes[:, :2] + 1).prod(axis=1) - intersection)
                j = int(iou.argmax())
                key = (image_id, j)
                for k in range(10):
                    if iou[j] <= (50 + 5 * k) / 100:
                        break
                    if difficult[j]:
                        errors[k, rank] = 0
                    elif key not in assigned[k]:
                        hits[k, rank], errors[k, rank] = 1, 0
                        assigned[k].add(key)
            tp, fp = hits.cumsum(1), errors.cumsum(1)
            for k in range(10):
                recall = tp[k] / total
                precision = tp[k] / np.maximum(tp[k] + fp[k], 1)
                self.AP[label, k] = sum(
                    precision[recall >= r].max(initial=0) / 11 for r in np.arange(0.0, 1.1, 0.1)
                )


def detection_evaluator(data):
    if data.profile == "voc07":
        return VocEvaluator(data)
    from datasets.coco_eval import CocoEvaluator

    evaluator = CocoEvaluator(data.coco, ["bbox"])
    if data.profile == "aitod_v1":
        params = evaluator.coco_eval["bbox"].params
        params.maxDets = [1, 100, 1500]
        params.areaRng = [[0, 1e10], [0, 64], [64, 256], [256, 1024], [1024, 1e10]]
        params.areaRngLbl = ["all", "verytiny", "tiny", "small", "medium"]
    elif data.profile != "coco":
        raise ValueError("Unknown metric profile")
    return evaluator


def update_detection(evaluator, data, sample, context, logits, slots):
    q, classes = context.queries.to(logits.device), context.classes.to(logits.device)
    scores = logits[q, torch.as_tensor(slots, device=logits.device)[classes]].sigmoid()
    labels = classes.cpu()
    if data.profile != "voc07":
        labels = torch.tensor(data.category_ids)[labels]
    # Official AP receives all emitted detections, including those ignored for calibration.
    evaluator.update({sample.image_id: dict(boxes=context.boxes.cpu(), scores=scores.cpu(), labels=labels)})


def finish_detection(evaluator, data, expected_ids):
    if data.profile != "voc07":
        evaluator.synchronize_between_processes()
    evaluator.accumulate()
    ids = evaluator.img_ids.tolist() if hasattr(evaluator.img_ids, "tolist") else evaluator.img_ids
    if set(map(int, ids)) != set(expected_ids) or len(set(ids)) != len(expected_ids):
        raise RuntimeError("Incomplete detection evaluation coverage")
    if data.profile == "voc07":
        ap = evaluator.AP.numpy()
        return dict(
            map5095=float(ap.mean()),
            map50=float(ap[:, 0].mean()),
            map75=float(ap[:, 5].mean()),
            per_class={
                name: dict(map50=float(row[0]), map5095=float(row.mean()))
                for name, row in zip(data.names, ap)
            },
        )
    coco = evaluator.coco_eval["bbox"]
    precision = coco.eval["precision"]

    def valid_mean(values):
        return float(values[values > -1].mean()) if (values > -1).any() else -1.0

    result = dict(
        map5095=valid_mean(precision[:, :, :, 0, -1]),
        map50=valid_mean(precision[0, :, :, 0, -1]),
        map75=valid_mean(precision[5, :, :, 0, -1]),
    )
    for i, label in enumerate(coco.params.areaRngLbl[1:], 1):
        result["ap_" + label] = valid_mean(precision[:, :, :, i, -1])
    result["per_class"] = {
        name: dict(
            map50=valid_mean(precision[0, :, c, 0, -1]), map5095=valid_mean(precision[:, :, c, 0, -1])
        )
        for c, name in enumerate(data.names)
    }

    return result


@torch.no_grad()
def evaluate(
    data, cache, slots, weights, reference, epoch, fixed, progress, reference_classes=None, *, devices=()
):
    # Separate passes keep the COCO evaluator's peak memory bounded.
    evaluator = detection_evaluator(data)
    chunks = []
    for start in range(0, len(data), BATCH):
        block = cache[start : start + BATCH]
        x = block[:, :, :256].contiguous()
        logits = linear_batch(x, weights, devices).cpu()
        source = linear_batch(x, reference, devices).cpu() if fixed and epoch else logits
        for j, z in enumerate(logits):
            s = data[start + j]
            context = native_context(source[j], block[j, :, 256:], slots, s)
            chunks.append(context_arrays(context, z, slots))
            update_detection(evaluator, data, s, context, z, slots)
        count = start + len(block)
        if start == 0 or count % 400 == 0 or count == len(data):
            progress(
                "evaluating",
                epoch=epoch,
                track="fixed" if fixed else "native",
                images=count,
                total=len(data),
            )
    detection = finish_detection(evaluator, data, data.ids)
    return detection, probability_report(chunks, data.names, reference_classes=reference_classes)


def qualifies(row, baseline):
    if any(row["detection"][k] < baseline["detection"][k] for k in ("map50", "map5095")):
        return False
    current, original = row["fixed"], baseline["fixed"]
    if not current["class_coverage_valid"]:
        return False
    for k in ("ece", "brier", "auroc"):
        for a, b in [
            (current["macro_" + k], original["macro_" + k]),
            (current["pooled"][k], original["pooled"][k]),
        ]:
            if a is None or b is None or not (a > b if k == "auroc" else a < b):
                return False
    return True


def record(fixed, native, epoch, data):
    return dict(
        epoch=epoch,
        detection=fixed[0],
        detection_scope="fixed_rescore",
        fixed=fixed[1],
        native_detection=native[0],
        native=native[1],
        full_evaluation=True,
        evaluated_image_ids=data.ids,
    )


def fit(bridge, train, val, train_cache, val_cache, center, cfg, output, progress, devices=()):
    device, slots = bridge.device, bridge.slots
    w, b = (p.detach().clone() for p in (bridge.head.weight, bridge.head.bias))
    center = center.to(device)
    opt = original_head_optimizer(bridge, SETTINGS["lr"], SETTINGS["bias_lr"])
    head = bridge.head
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    rng, draw = torch.Generator().manual_seed(0), torch.Generator().manual_seed(0)
    initial = evaluate(val, val_cache, slots, (w, b), (w, b), 0, True, progress, devices=devices)
    baseline = record(initial, initial, 0, val)
    save(output / "baseline.json", baseline)
    for key, expected in cfg.get("expected_detection", {}).items():
        if abs(initial[0][key] - expected) > 0.0005:
            raise ValueError("Baseline discrepancy: " + key)
    weights = output / "weights"
    weights.mkdir()
    eligible, best = [], 0
    for epoch in range(1, EPOCHS + 1):
        t0 = time.time()
        behavior = tuple(v.detach().clone() for v in (head.weight, head.bias))
        totals = np.zeros(3)
        for step, batch in enumerate(torch.randperm(len(train), generator=rng).split(BATCH), 1):
            block = train_cache[batch]
            x = block[:, :, :256].contiguous()
            samples = [train[i] for i in batch.tolist()]
            source = linear_batch(x, (w, b), devices)
            scores = linear_batch(x, behavior, devices)
            main, alt = branches(source, scores, block[:, :, 256:], samples, slots, draw)
            logits = linear_batch(x, (head.weight, head.bias), devices)[:, :, slots]
            opt.zero_grad(set_to_none=True)
            losses = [
                macro_bce(logits, tuple(v.to(device) for v in branch), slice(None))
                for branch in (main, alt)
            ]
            loss = 0.8 * losses[0] + 0.2 * losses[1]
            loss.backward()
            centered_step(head, opt, center)
            totals += [float(loss), float(losses[0]), float(losses[1])]
            if step == 1 or step % 50 == 0 or step * BATCH >= len(train):
                progress(
                    "training",
                    epoch=epoch,
                    images=min(step * BATCH, len(train)),
                    total=len(train),
                    loss=float(loss),
                    bias_shift_mean=float((head.bias.detach() - b).mean()),
                    random_tp=int(alt[1].sum()),
                )
        schedule.step()
        bridge.assert_frozen()
        current = tuple(v.detach() for v in (head.weight, head.bias))
        torch.save(
            {k: v.cpu() for k, v in bridge.head.state_dict().items()}, weights / f"rcpt_head_epoch_{epoch:03d}.pt"
        )
        args = (val, val_cache, slots, current, (w, b), epoch)
        fixed = evaluate(*args, True, progress, initial[1]["reference_classes"], devices=devices)
        for key in ("n", "tp", "fp"):
            if fixed[1]["pooled"][key] != initial[1]["pooled"][key]:
                raise RuntimeError("Fixed detection cohort drift")
        save(output / f"fixed{epoch:03d}.json", dict(detection=fixed[0], fixed=fixed[1]))
        native = evaluate(*args, False, progress, devices=devices)
        row = record(fixed, native, epoch, val)
        row.update(
            losses=dict(zip(["total", "main", "random"], (totals / step).tolist())),
            epoch_seconds=time.time() - t0,
            bias_shift_mean=float((head.bias.detach() - b).mean()),
            weight_change_norm=float((current[0] - w).norm()),
        )
        save(output / f"epoch{epoch:03d}.json", row)
        if qualifies(row, baseline):
            eligible.append((fixed[1]["macro_ece"], fixed[1]["macro_brier"], epoch))
            if min(eligible)[-1] == epoch:
                best = epoch
                bridge.export(weights / "best_rcpt.pth", dict(epoch=epoch, settings=SETTINGS))
        save(
            output / "selection.json",
            dict(
                scope="fixed",
                best_epoch=best,
                baseline_fallback=not best,
                eligible_epochs=[k[-1] for k in eligible],
                baseline_checkpoint=cfg["checkpoint"],
            ),
        )
        progress(
            "epoch_complete",
            epoch=epoch,
            best_epoch=best,
            map50=fixed[0]["map50"],
            map5095=fixed[0]["map5095"],
            macro_ece=fixed[1]["macro_ece"],
        )
    bridge.export(weights / "last_rcpt.pth", dict(epoch=EPOCHS, settings=SETTINGS))
    bridge.assert_frozen()
    return best


class Progress:
    def __init__(self, output, dataset):
        self.file = output / "status.json"
        self.start = time.time()
        self.base = dict(
            dataset=dataset,
            gpu=os.getenv("CUDA_VISIBLE_DEVICES"),
            pid=os.getpid(),
            started_at=time.strftime("%Y-%m-%d %H:%M:%S"),
            epochs=EPOCHS,
        )
        self("preparing")

    def __call__(self, state, **detail):
        record = dict(self.base, state=state, elapsed=round(time.time() - self.start, 2), **detail)
        save(self.file, record)
        print(json.dumps(record, allow_nan=False), flush=True)


def parse_args():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dataset", choices=PRESETS.keys())
    parser.add_argument(
        "--detr-root", type=Path, default=ROOT.parent / "Deformable-DETR", help="Official repository root"
    )
    parser.add_argument(
        "--data-root", type=Path, help="Root of this dataset, e.g. the folder containing train2017"
    )
    parser.add_argument("--weights", type=Path, help="Trusted baseline checkpoint (.pth)")
    parser.add_argument("--weights-sha256", help="Expected digest when using a different trusted baseline")
    parser.add_argument("--output", type=Path, help="New directory for this run (must not exist)")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--extract-workers", type=int, default=4, help="Total CPU image decoding workers")
    parser.add_argument("--parallel-aitod", action="store_true", help="Use exactly three GPUs for AI-TOD")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="CPU check of checkpoint, annotation counts, one image per split and both branches. No training or run files.",
    )
    args = parser.parse_args()
    if min(args.batch_size, args.epochs) < 1 or args.extract_workers < 0:
        parser.error("Use positive batch size and epochs, and nonnegative worker count")
    if args.parallel_aitod and args.dataset != "aitod":
        parser.error("--parallel-aitod is specific to AI-TOD")
    if not args.check_only:
        if not torch.cuda.is_available():
            parser.error("Training requires CUDA. Use --check-only for a CPU check.")
        if args.parallel_aitod and torch.cuda.device_count() != 3:
            parser.error("--parallel-aitod requires three visible GPUs")
    args.data_root = args.data_root or ROOT.parent / "data" / args.dataset
    args.weights = args.weights or ROOT.parent / "weights" / "deformable_detr" / (args.dataset + ".pth")
    args.output = args.output or ROOT.parent / "runs" / (
        args.dataset + "_" + time.strftime("%Y%m%d_%H%M%S")
    )
    if not args.weights.is_file():
        parser.error(f"Missing baseline {args.weights}. Set --weights.")
    if not args.data_root.is_dir():
        parser.error(f"Missing dataset {args.data_root}. Set --data-root.")
    return args


@torch.no_grad()
def check_inputs(bridge, train, val):
    sample = val[0]
    _, tensor, shape = PreparedImages(val.records, [0])[0]
    features, boxes, logits = bridge.extract_prepared(tensor, shape)
    main, alt = branches(
        logits[None], logits[None], boxes[None], [sample], bridge.slots, torch.Generator().manual_seed(0)
    )
    losses = [macro_bce(logits[None, :, bridge.slots], branch, slice(None)) for branch in (main, alt)]
    if not all(torch.isfinite(loss) for loss in losses):
        raise ValueError("Non-finite loss")
    _ = train[0]
    PreparedImages(train.records, [0])[0]
    bridge.assert_frozen()
    print(
        json.dumps(
            dict(
                state="check_passed",
                train_annotations=train.expected_images,
                evaluation_annotations=val.expected_images,
                samples_checked_per_split=1,
                classes=len(val.names),
                features=list(features.shape),
                fingerprint=bridge.original_fingerprint,
                losses=[float(x) for x in losses],
            )
        )
    )


def main():
    global BATCH, EPOCHS
    args = parse_args()
    BATCH, EPOCHS = args.batch_size, args.epochs
    SETTINGS.update(batch=BATCH, epochs=EPOCHS)
    prepare_upstream(args.detr_root.resolve())
    torch.set_num_threads(3)
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    if args.check_only:
        with tempfile.TemporaryDirectory() as tmp:
            cfg = configure(args, Path(tmp))
            bridge = DeformableBridge(cfg, "cpu")
            train, val = load_pair(cfg["dataset"], preview=True)
            try:
                check_inputs(bridge, train, val)
            finally:
                train.close()
                val.close()
                bridge.close()
        return

    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if not args.parallel_aitod:
        data = PRESETS[args.dataset]["dataset"]
        images = sum(data[split]["expected_images"] for split in ("train", "evaluation"))
        cache_bytes = images * 300 * (256 + 4) * 4
        free = shutil.disk_usage(output.parent).free
        if free < cache_bytes:
            raise OSError(
                f"Temporary features need {cache_bytes / 1e9:.2f} GB, but only {free / 1e9:.2f} GB available. Choose --output on a larger volume."
            )
    output.mkdir(exist_ok=False)
    progress = Progress(output, args.dataset)
    try:
        cfg = configure(args, output)
        bridge = DeformableBridge(cfg, "cuda:0")
        devices = [torch.device("cuda", i) for i in range(3)] if args.parallel_aitod else []
        if devices:
            check_parallel_head(bridge.head, devices)
        progress("loading_data")
        train, val = load_pair(cfg["dataset"])
        save(
            output / "config.json",
            dict(
                config=cfg,
                settings=SETTINGS,
                train=train.signature,
                evaluation=val.signature,
                fingerprint=bridge.original_fingerprint,
                script=sha256(__file__),
                gpu=os.getenv("CUDA_VISIBLE_DEVICES"),
                parallel_aitod=args.parallel_aitod,
                extract_workers=args.extract_workers,
            ),
        )
        if devices:
            replicas = [bridge] + [DeformableBridge(cfg, d) for d in devices[1:]]
            train_cache, center = parallel_extract(replicas, train, "train", progress, args.extract_workers)
            val_cache, _ = parallel_extract(
                replicas, val, "evaluation", progress, num_workers=args.extract_workers
            )
            for replica in replicas[1:]:
                replica.close()
            del replica, replicas
            best = fit(bridge, train, val, train_cache, val_cache, center, cfg, output, progress, devices)
        else:
            with tempfile.TemporaryDirectory(prefix="features_", dir=output) as directory:
                train_cache, center = extract(
                    bridge, train, Path(directory), "train", progress, args.extract_workers
                )
                val_cache, _ = extract(
                    bridge, val, Path(directory), "evaluation", progress, args.extract_workers
                )
                best = fit(bridge, train, val, train_cache, val_cache, center, cfg, output, progress)
                del train_cache, val_cache
        bridge.close()
        train.close()
        val.close()
        progress("completed", epoch=EPOCHS, best_epoch=best)
    except BaseException:
        progress("failed", traceback=traceback.format_exc())
        raise


if __name__ == "__main__":
    main()
