import argparse
import csv
import fcntl
import hashlib
import inspect
import io
import json
import math
import random
import shutil
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, redirect_stdout
from copy import copy, deepcopy
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval
from torchvision.models.detection import (
    FasterRCNN_ResNet50_FPN_Weights,
    fasterrcnn_mobilenet_v3_large_fpn,
    fasterrcnn_resnet50_fpn,
)
from torchvision.models.detection.transform import resize_boxes
from torchvision.ops import boxes as box_ops
from torchvision.ops.misc import FrozenBatchNorm2d
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent

# Dataset paths are relative to --data-root. All label IDs inside RCPT are zero-based.
# fmt: off
PRESETS = {
    'coco': {'format': 'coco',
             'train': 'annotations/instances_train2017.json',
             'val': 'annotations/instances_val2017.json',
             'train_images': 'train2017',
             'val_images': 'val2017',
             'nc': 80,
             'names': ['person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck',
                       'boat', 'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench',
                       'bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra',
                       'giraffe', 'backpack', 'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee',
                       'skis', 'snowboard', 'sports ball', 'kite', 'baseball bat', 'baseball glove',
                       'skateboard', 'surfboard', 'tennis racket', 'bottle', 'wine glass', 'cup',
                       'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple', 'sandwich', 'orange',
                       'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair', 'couch',
                       'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse',
                       'remote', 'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink',
                       'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier',
                       'toothbrush']},
    'voc': {'format': 'voc',
            'image_dir': 'JPEGImages',
            'annotation_dir': 'Annotations',
            'train': 'ImageSets/Main/trainval.txt',
            'val': 'ImageSets/Main/test.txt',
            'test': 'ImageSets/Main/test.txt',
            'voc_coordinates': 'one_based_inclusive',
            'nc': 20,
            'names': ['aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car', 'cat', 'chair',
                      'cow', 'diningtable', 'dog', 'horse', 'motorbike', 'person', 'pottedplant',
                      'sheep', 'sofa', 'train', 'tvmonitor']},
    'aitod': {'format': 'coco',
              'evaluation_profile': 'aitod_v1',
              'train': 'annotations/aitod_trainval_v1.json',
              'train_images': ['train/images', 'val/images'],
              'val': 'annotations/aitod_test_v1.json',
              'val_images': 'test/images',
              'test': 'annotations/aitod_test_v1.json',
              'test_images': 'test/images',
              'nc': 8,
              'names': ['airplane', 'bridge', 'storage-tank', 'ship', 'swimming-pool', 'vehicle',
                        'person', 'wind-mill']},
    'bdd': {'format': 'bdd2018_zip',
            'train': 'train',
            'val': 'test',
            'test': 'test',
            'annotation_zip': 'downloads/bdd100k_labels_2018.zip',
            'train_images': 'images_100k/100k/train',
            'test_images': 'images_100k/100k/test',
            'train_annotation_prefix': '100k/train/',
            'test_annotation_prefix': '100k/test/',
            'expected_train_images': 70000,
            'minimum_annotated_train_images': 69863,
            'expected_test_images': 20000,
            'nc': 10,
            'names': ['person', 'rider', 'car', 'truck', 'bus', 'train', 'motor', 'bike',
                      'traffic light', 'traffic sign']},
    'neu': {'format': 'voc',
            'train': 'train',
            'val': 'val',
            'image_dir': 'IMAGES',
            'annotation_dir': 'ANNOTATIONS',
            'image_ext': '.jpg',
            'voc_coordinates': 'raw',
            'nc': 6,
            'names': ['crazing', 'inclusion', 'patches', 'pitted_surface', 'rolled-in_scale',
                      'scratches']},
}

# NEU-DET held-out IDs. The remaining images in each class form the training split.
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


def dataset_config(dataset, root):
    config = deepcopy(PRESETS[dataset])
    config["path"] = str(root)
    if dataset == "bdd":
        config["annotation_zip"] = str(root / config["annotation_zip"])
        config["path"] = str(root / "BDD100K/data")
    return config


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass
class Sample:
    path: Path
    boxes: torch.Tensor
    classes: torch.Tensor
    difficult: torch.Tensor
    shape: tuple
    crowd_boxes: object = None
    crowd_classes: object = None
    image_id: object = None
    coco: object = None
    category_ids: object = None


class DetectionDataset:
    """PASCAL VOC and NEU-DET use different XML coordinate conventions."""

    def __init__(self, config, split, names, preview=False):
        self.config, self.names, self.format = config, names, "voc"
        self.root = Path(config["path"])
        if config.get("voc_coordinates") == "raw":
            held_out = {f"{name}_{i}" for name, indices in NEU_EVAL.items() for i in indices}
            all_ids = {f"{name}_{i}" for name in names for i in range(1, 301)}
            stems = sorted(held_out if split == "val" else all_ids - held_out)
        else:
            stems = (self.root / config[split]).read_text().split()
        if preview:
            stems = stems[:1]
        self.paths = [self.root / config["image_dir"] / (stem + ".jpg") for stem in stems]
        self.paths = [p.resolve() for p in self.paths]
        if not self.paths or len(set(self.paths)) != len(self.paths):
            raise ValueError("{} split must contain nonempty, unique image paths".format(split))
        if any(not p.is_file() for p in self.paths):
            raise FileNotFoundError("Missing image in {} split".format(split))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError("Cannot read image: {}".format(path))
        height, width = image.shape[:2]
        boxes, classes, difficult = [], [], []
        annotation = self.root / self.config.get("annotation_dir", "Annotations") / (path.stem + ".xml")
        tree = ET.parse(str(annotation))
        for obj in tree.findall("object"):
            name = obj.findtext("name")
            if name not in self.names:
                raise ValueError("Unknown class {} in {}".format(name, annotation))
            b = obj.find("bndbox")
            values = [float(b.findtext(k)) for k in ("xmin", "ymin", "xmax", "ymax")]
            convention = self.config.get("voc_coordinates", "one_based_inclusive")
            if convention == "one_based_inclusive":
                values[0] -= 1
                values[1] -= 1
            elif convention != "raw":
                raise ValueError("voc_coordinates must be raw or one_based_inclusive")
            boxes.append(values)
            classes.append(self.names.index(name))
            difficult.append(bool(int(obj.findtext("difficult", "0"))))
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        if len(boxes):
            boxes[:, [0, 2]] = boxes[:, [0, 2]].clamp(0, width)
            boxes[:, [1, 3]] = boxes[:, [1, 3]].clamp(0, height)
            if not bool(torch.isfinite(boxes).all()) or bool((boxes[:, 2:] <= boxes[:, :2]).any()):
                raise ValueError("Invalid/subpixel annotation boxes in {}".format(annotation))
        return Sample(
            path,
            boxes,
            torch.tensor(classes, dtype=torch.long),
            torch.tensor(difficult, dtype=torch.bool),
            (height, width),
        )


def load_datasets(config, preview=False):
    names = config["names"]
    if config["format"] == "bdd2018_zip":
        train, val = BDDDetectionDataset.load_pair(config, names, preview)
    else:
        reader = CocoDetectionDataset if config["format"] == "coco" else DetectionDataset
        train, val = (reader(config, split, names, preview) for split in ("train", "val"))
    if set(train.paths) & set(val.paths):
        raise ValueError("Training and validation image paths overlap")
    return train, val, names


class CocoDetectionDataset:
    def __init__(self, config, split, names, preview=False):
        self.config, self.names = config, names
        self.evaluation_profile = config.get("evaluation_profile", "coco")
        if self.evaluation_profile not in ("coco", "aitod_v1"):
            raise ValueError("Unknown COCO-format evaluation profile: " + self.evaluation_profile)
        root = Path(config["path"])
        annotation = Path(config[split])
        self.annotation = annotation if annotation.is_absolute() else root / annotation
        directories = config[split + "_images"]
        directories = directories if isinstance(directories, list) else [directories]
        self.image_dirs = [Path(d) if Path(d).is_absolute() else root / d for d in directories]
        self.image_dir = self.image_dirs[0]
        with redirect_stdout(io.StringIO()):
            self.coco = COCO(str(self.annotation))
        self.coco.stage1_evaluation_profile = self.evaluation_profile
        self.category_ids = tuple(sorted(self.coco.getCatIds()))
        actual = [self.coco.cats[c]["name"] for c in self.category_ids]
        if actual != list(names):
            raise ValueError("COCO names must follow sorted original category IDs")
        self.id_to_contiguous = {c: i for i, c in enumerate(self.category_ids)}
        self.image_ids = sorted(self.coco.getImgIds())
        if preview:
            self.image_ids = self.image_ids[:1]
            name = self.coco.imgs[self.image_ids[0]]["file_name"]
            self.paths = [(p / name).resolve() for p in self.image_dirs if (p / name).is_file()]
            if len(self.paths) != 1:
                raise ValueError(f"Missing or duplicate image {name}")
        elif len(self.image_dirs) == 1:
            self.paths = [(self.image_dir / self.coco.imgs[i]["file_name"]).resolve() for i in self.image_ids]
        else:
            files = {}
            for directory in self.image_dirs:
                for path in directory.iterdir():
                    if path.is_file() and path.suffix.lower() in (
                        ".png",
                        ".jpg",
                        ".jpeg",
                        ".tif",
                        ".tiff",
                        ".bmp",
                    ):
                        if path.name in files:
                            raise ValueError("Duplicate filename across COCO image roots: " + path.name)
                        files[path.name] = path.resolve()
            missing = [
                self.coco.imgs[i]["file_name"]
                for i in self.image_ids
                if self.coco.imgs[i]["file_name"] not in files
            ]
            if missing:
                raise FileNotFoundError(
                    "Missing image referenced by " + str(self.annotation) + ": " + str(missing[:5])
                )
            self.paths = [files[self.coco.imgs[i]["file_name"]] for i in self.image_ids]
        if not self.paths or len(set(self.paths)) != len(self.paths):
            raise ValueError("COCO split has empty or duplicate image paths")
        if any(not p.is_file() for p in self.paths):
            raise FileNotFoundError("Missing image referenced by " + str(self.annotation))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        image_id = self.image_ids[index]
        meta = self.coco.imgs[image_id]
        h, w = int(meta["height"]), int(meta["width"])
        boxes, classes, crowd, crowd_classes = [], [], [], []
        for ann in self.coco.imgToAnns.get(image_id, []):
            x, y, bw, bh = map(float, ann["bbox"])
            if not np.isfinite([x, y, bw, bh]).all():
                raise ValueError("Non-finite COCO box")
            b = [max(0.0, x), max(0.0, y), min(float(w), x + bw), min(float(h), y + bh)]
            if bw <= 0 or bh <= 0 or b[2] <= b[0] or b[3] <= b[1] or ann.get("area", bw * bh) <= 0:
                continue
            cls = self.id_to_contiguous[ann["category_id"]]
            if ann.get("iscrowd", 0):
                crowd.append(b)
                crowd_classes.append(cls)
            else:
                boxes.append(b)
                classes.append(cls)
        return Sample(
            self.paths[index],
            torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4),
            torch.tensor(classes, dtype=torch.long),
            torch.zeros(len(boxes), dtype=torch.bool),
            (h, w),
            crowd_boxes=torch.tensor(crowd, dtype=torch.float32).reshape(-1, 4),
            crowd_classes=torch.tensor(crowd_classes, dtype=torch.long),
            image_id=image_id,
            coco=self.coco,
            category_ids=self.category_ids,
        )


BDD_NAMES = PRESETS["bdd"]["names"]


class DataNotReady(RuntimeError):
    """Data acquisition is incomplete; safe for a waiting launcher to retry."""


def inventory(config, preview=False):
    if config.get("format") != "bdd2018_zip" or config.get("names") != BDD_NAMES or config.get("nc") != 10:
        raise ValueError("Expected ten-class BDD2018 ZIP configuration")
    archive = Path(config["annotation_zip"])
    if not archive.is_file() or archive.with_suffix(archive.suffix + ".aria2").exists():
        raise DataNotReady("BDD label ZIP is still downloading or missing: " + str(archive))
    try:
        with zipfile.ZipFile(archive) as source:
            entries = source.namelist()
    except (zipfile.BadZipFile, EOFError) as exc:
        raise DataNotReady("BDD label ZIP is not complete/readable: " + str(exc)) from exc
    if len(entries) != len(set(entries)):
        raise ValueError("Duplicate archive member names")
    groups = {}
    report = {}
    for split in ("train", "test"):
        root = Path(config["path"]) / config[split + "_images"]
        prefix = config[split + "_annotation_prefix"]
        members = {Path(n).stem: n for n in entries if n.startswith(prefix) and n.endswith(".json")}
        if not members:
            raise DataNotReady(f"No {split} annotations in the BDD archive")
        if preview:
            # Check a single image in either a flat or sharded dataset.
            name = min(members)
            filename = name + ".jpg"
            image = root / filename
            if not image.is_file():
                image = next(
                    (folder / filename for folder in sorted(root.iterdir()) if (folder / filename).is_file()),
                    None,
                )
            if image is None:
                image = next(root.rglob(filename), None)
            if image is None:
                raise FileNotFoundError(filename)
            groups[split] = [(image, members[name])]
            report[split] = dict(sampled=True)
            continue
        paths = sorted(
            p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in (".jpg", ".jpeg", ".png")
        )
        images = {p.stem: p for p in paths}
        if len(images) != len(paths):
            raise ValueError("Duplicate BDD image basenames")
        expected = config["expected_" + split + "_images"]
        if len(paths) != expected:
            raise DataNotReady("{} images: {} / {}".format(split, len(paths), expected))
        orphan = set(members) - set(images)
        if orphan:
            raise ValueError("Annotations without matching " + split + " image: " + str(sorted(orphan)[:5]))
        missing = set(images) - set(members)
        if split == "test" and missing:
            raise DataNotReady("Test annotations incomplete: {} / {}".format(len(members), expected))
        if split == "train" and len(members) < config["minimum_annotated_train_images"]:
            raise DataNotReady("Training annotations incomplete: " + str(len(members)))
        selected = [(images[name], members[name]) for name in sorted(members)]
        groups[split] = selected
        report[split] = dict(
            image_files=len(images), annotation_files=len(members), missing_annotation_images=sorted(missing)
        )
    if {p.name for p, _ in groups["train"]} & {p.name for p, _ in groups["test"]}:
        raise ValueError("BDD train/test image names overlap")
    return config, groups, report


def parse_annotation(raw, image, names, width, height, invalid_annotations=None):
    record = json.loads(raw)
    if Path(str(record.get("name", ""))).stem != image.stem:
        raise ValueError("BDD annotation name differs from image: " + str(image))
    frames = record.get("frames")
    if not isinstance(frames, list) or len(frames) != 1:
        raise ValueError("Expected exactly one annotated BDD image frame")
    boxes = []
    classes = []
    crowd = []
    clipped = 0
    for obj in frames[0].get("objects", []):
        # This is the legacy pre-2018-08-28 schema. The matching official
        # ucbdrive/bdd100k label2det_v1.py uses absolute xyxy and skips x1>=x2/y1>=y2.
        if "box2d" not in obj:
            continue  # Separate lane/drivable-area polygons are not detection boxes.
        name = obj["category"]
        if name not in names:
            raise ValueError("Unknown BDD detection category: " + name)
        b = obj["box2d"]
        original = np.array([b[k] for k in ["x1", "y1", "x2", "y2"]], dtype=np.float64)
        if not np.isfinite(original).all():
            raise ValueError("Nonfinite BDD box: " + str(image))
        box = original.copy()
        box[[0, 2]] = box[[0, 2]].clip(0, width)
        box[[1, 3]] = box[[1, 3]].clip(0, height)
        reason = None
        if (original[2:] <= original[:2]).any():
            reason = "nonpositive_raw"
        elif (box[2:] <= box[:2]).any():
            reason = "outside_image"
        elif (box.astype(np.float32)[2:] <= box.astype(np.float32)[:2]).any():
            reason = "nonpositive_after_float32"
        if reason is not None:
            if invalid_annotations is not None:
                invalid_annotations.append(
                    dict(
                        image=str(image),
                        object_id=obj.get("id"),
                        category=name,
                        original_box=original.tolist(),
                        reason=reason,
                    )
                )
            continue
        clipped += int(not np.array_equal(original, box))
        flag = obj.get("attributes", {}).get("crowd", False)
        if not isinstance(flag, (bool, int)):
            raise ValueError("Unexpected BDD crowd flag")
        boxes.append(box)
        classes.append(names.index(name))
        crowd.append(bool(flag))
    return (
        torch.tensor(np.asarray(boxes, dtype=np.float32).reshape(-1, 4)),
        torch.tensor(classes, dtype=torch.long),
        torch.tensor(crowd, dtype=torch.bool),
        clipped,
    )


READER_PROTOCOL = "bdd2018-legacy-xyxy-valid-geometry-v1"


class BDDDetectionDataset:
    @classmethod
    def load_pair(cls, config, names, preview=False):
        if config.get("train") != "train" or config.get("val") != "test":
            raise ValueError("BDD Stage1 must use train for training and test for evaluation")
        if list(names) != BDD_NAMES:
            raise ValueError("BDD Stage1 category order differs from the base detector")
        config, items, report = inventory(config, preview)
        digest = sha256(config["annotation_zip"])
        return (
            cls(config, "train", names, items["train"], report["train"], digest),
            cls(config, "test", names, items["test"], report["test"], digest),
        )

    def __init__(self, config, split, names, items, audit, archive_sha256):
        self.config = config
        self.split = split
        self.names = list(names)
        self.format = "bdd2018_zip"
        self.root = Path(config["path"])
        self.annotation = Path(config["annotation_zip"])
        self.paths = [path.resolve() for path, _ in items]
        self.members = [member for _, member in items]
        self.audit = audit
        self.archive_sha256 = archive_sha256
        self.evaluation_profile = "coco"
        self.category_ids = tuple(range(1, len(names) + 1))
        self.coco = None
        self._source = zipfile.ZipFile(self.annotation)
        identity = dict(
            protocol=READER_PROTOCOL,
            archive_sha256=archive_sha256,
            split=split,
            annotation_prefix=config[split + "_annotation_prefix"],
            names=self.names,
        )
        self.annotation_fingerprint = hashlib.sha256(
            json.dumps(identity, sort_keys=True).encode()
        ).hexdigest()
        if split == "test":
            self._build_test_index()

    def __len__(self):
        return len(self.paths)

    def _read(self, index):
        boxes, classes, crowd, _ = parse_annotation(
            self._source.read(self.members[index]), self.paths[index], self.names, 1280, 720
        )
        return boxes, classes, crowd

    def _build_test_index(self):
        images = []
        annotations = []
        for index, path in enumerate(self.paths):
            boxes, classes, crowd = self._read(index)
            images.append(dict(id=index + 1, file_name=path.name, width=1280, height=720))
            for box, cls, flag in zip(boxes.tolist(), classes.tolist(), crowd.tolist()):
                x1, y1, x2, y2 = box
                annotations.append(
                    dict(
                        id=len(annotations) + 1,
                        image_id=index + 1,
                        category_id=cls + 1,
                        bbox=[x1, y1, x2 - x1, y2 - y1],
                        area=(x2 - x1) * (y2 - y1),
                        iscrowd=int(flag),
                    )
                )
        self.coco = COCO()
        self.coco.dataset = dict(
            info={},
            images=images,
            annotations=annotations,
            categories=[dict(id=i + 1, name=name) for i, name in enumerate(self.names)],
        )
        with redirect_stdout(io.StringIO()):
            self.coco.createIndex()

    def __getitem__(self, index):
        boxes, classes, crowd = self._read(index)
        regular = ~crowd
        return Sample(
            self.paths[index],
            boxes[regular],
            classes[regular],
            torch.zeros(int(regular.sum()), dtype=torch.bool),
            (720, 1280),
            crowd_boxes=boxes[crowd],
            crowd_classes=classes[crowd],
            image_id=index + 1,
            coco=self.coco,
            category_ids=self.category_ids,
        )

    def close(self):
        source = getattr(self, "_source", None)
        if source is not None:
            source.close()

    def __del__(self):
        self.close()


# Detection evaluation profiles.
def official_coco_metrics(samples, detections, return_per_class=False):
    if not samples or len(samples) != len(detections) or any(s.coco is None for s in samples):
        raise ValueError("Official COCO evaluation requires COCO samples and aligned predictions")
    gt = samples[0].coco
    if any(s.coco is not gt for s in samples):
        raise ValueError("Do not mix COCO datasets in one evaluation")
    ids = [int(s.image_id) for s in samples]
    if len(set(ids)) != len(ids):
        raise ValueError("Repeated image in COCO evaluation")
    predictions = []
    for sample, det in zip(samples, detections):
        for box, score, cls in zip(det["boxes"], det["scores"], det["classes"]):
            x1, y1, x2, y2 = map(float, box)
            predictions.append(
                dict(
                    image_id=int(sample.image_id),
                    category_id=int(sample.category_ids[int(cls)]),
                    bbox=[x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                    score=float(score),
                )
            )
    with redirect_stdout(io.StringIO()):
        if predictions:
            result = gt.loadRes(predictions)
        else:
            result = COCO()
            result.dataset = dict(
                images=[gt.imgs[i] for i in ids], categories=list(gt.cats.values()), annotations=[]
            )
            result.createIndex()
        evaluator = COCOeval(gt, result, "bbox")
        evaluator.params.imgIds = ids
        evaluator.params.catIds = list(samples[0].category_ids)
        evaluator.evaluate()
        evaluator.accumulate()
        evaluator.summarize()
    stats = evaluator.stats
    metrics = dict(
        map50=float(stats[1]),
        map5095=float(stats[0]),
        coco_ap75=float(stats[2]),
        coco_ap_small=float(stats[3]),
        coco_ap_medium=float(stats[4]),
        coco_ap_large=float(stats[5]),
        coco_ar1=float(stats[6]),
        coco_ar10=float(stats[7]),
        coco_ar100=float(stats[8]),
    )
    if not return_per_class:
        return metrics
    precision = evaluator.eval["precision"]
    i50 = int(np.flatnonzero(np.isclose(evaluator.params.iouThrs, 0.5))[0])

    def mean_valid(values):
        valid = values[values > -1]
        return float(valid.mean()) if valid.size else -1.0

    per_class = {
        gt.cats[c]["name"]: dict(
            ap50=mean_valid(precision[i50, :, k, 0, 2]), ap5095=mean_valid(precision[:, :, k, 0, 2])
        )
        for k, c in enumerate(evaluator.params.catIds)
    }
    return metrics, per_class


def aitod_metrics(samples, detections, names):
    """Official AI-TOD AP/AR settings, using upstream pycocotools matching."""
    if not samples or len(samples) != len(detections):
        raise ValueError("Incomplete evaluation predictions")
    gt = samples[0].coco
    if any(s.coco is not gt for s in samples):
        raise ValueError("Mixed annotation sets")
    ids = [int(s.image_id) for s in samples]
    if len(ids) != len(set(ids)):
        raise ValueError("Duplicate evaluation image")
    predictions = []
    for sample, det in zip(samples, detections):
        if not (len(det["boxes"]) == len(det["scores"]) == len(det["classes"])):
            raise ValueError("Misaligned detections")
        for box, score, cls in zip(det["boxes"], det["scores"], det["classes"]):
            x1, y1, x2, y2 = map(float, box)
            if not np.isfinite([x1, y1, x2, y2, score]).all():
                raise ValueError("Nonfinite prediction")
            if not 0 <= int(cls) < len(names):
                raise ValueError("Invalid prediction class")
            predictions.append(
                dict(
                    image_id=int(sample.image_id),
                    category_id=int(sample.category_ids[int(cls)]),
                    bbox=[x1, y1, max(0.0, x2 - x1), max(0.0, y2 - y1)],
                    score=float(score),
                )
            )
    with redirect_stdout(io.StringIO()):
        if predictions:
            result = gt.loadRes(predictions)
        else:
            result = COCO()
            result.dataset = dict(
                images=[gt.imgs[i] for i in ids], categories=list(gt.cats.values()), annotations=[]
            )
            result.createIndex()
        evaluator = COCOeval(gt, result, "bbox")
        evaluator.params.imgIds = ids
        evaluator.params.catIds = list(samples[0].category_ids)
        evaluator.params.maxDets = [1, 100, 1500]
        evaluator.params.areaRng = [[0, 1e10], [0, 64], [64, 256], [256, 1024], [1024, 1e10]]
        evaluator.params.areaRngLbl = ["all", "verytiny", "tiny", "small", "medium"]
        evaluator.evaluate()
        evaluator.accumulate()
    precision = evaluator.eval["precision"]
    recall = evaluator.eval["recall"]

    def mean_valid(values):
        valid = values[values > -1]
        return float(valid.mean()) if valid.size else -1.0

    i50 = int(np.flatnonzero(np.isclose(evaluator.params.iouThrs, 0.5))[0])
    i75 = int(np.flatnonzero(np.isclose(evaluator.params.iouThrs, 0.75))[0])
    metrics = dict(
        map5095=mean_valid(precision[:, :, :, 0, 2]),
        map50=mean_valid(precision[i50, :, :, 0, 2]),
        aitod_ap75=mean_valid(precision[i75, :, :, 0, 2]),
    )
    for index, label in enumerate(evaluator.params.areaRngLbl[1:], 1):
        metrics["aitod_ap_" + label] = mean_valid(precision[:, :, :, index, 2])
    for index, limit in enumerate(evaluator.params.maxDets):
        metrics["aitod_ar" + str(limit)] = mean_valid(recall[:, :, 0, index])
    per_class = {
        name: dict(ap50=mean_valid(precision[i50, :, c, 0, 2]), ap5095=mean_valid(precision[:, :, c, 0, 2]))
        for c, name in enumerate(names)
    }
    return metrics, per_class


def numpy_iou(box, boxes):
    if not len(boxes):
        return np.empty(0)
    inter = np.maximum(np.minimum(box[2:], boxes[:, 2:]) - np.maximum(box[:2], boxes[:, :2]), 0).prod(1)
    area = np.maximum(box[2:] - box[:2], 0).prod()
    areas = np.maximum(boxes[:, 2:] - boxes[:, :2], 0).prod(1)
    return inter / np.maximum(area + areas - inter, 1e-12)


def voc_ap(recall, precision, mode="integral"):
    if mode == "voc07":
        return (
            sum(
                float(precision[recall >= t].max()) if np.any(recall >= t) else 0.0
                for t in np.linspace(0, 1, 11)
            )
            / 11
        )
    r, p = np.r_[0.0, recall, 1.0], np.r_[0.0, precision, 0.0]
    p = np.maximum.accumulate(p[::-1])[::-1]
    ids = np.where(r[1:] != r[:-1])[0]
    return float(np.sum((r[ids + 1] - r[ids]) * p[ids + 1]))


def detection_metrics(samples, detections, nc, mode="integral"):
    """Score-ordered VOC matching, extended to IoU .50:.05:.95.

    This is not the COCO evaluator (no area bins or crowd/maxDets averaging).
    Difficult GT matches are ignored. Classes without ordinary GT are omitted.
    """
    if mode == "coco":
        if samples and getattr(samples[0].coco, "stage1_evaluation_profile", "coco") == "aitod_v1":
            names = [samples[0].coco.cats[c]["name"] for c in samples[0].category_ids]
            return aitod_metrics(samples, detections, names)[0]
        return official_coco_metrics(samples, detections)
    thresholds = np.linspace(0.5, 0.95, 10)
    aps, precisions, recalls = [], [], []
    for c in range(nc):
        gt = [s.boxes[s.classes == c].numpy() for s in samples]
        diff = [s.difficult[s.classes == c].numpy() for s in samples]
        total = sum(int((~d).sum()) for d in diff)
        if not total:
            continue
        preds = [
            (float(d["scores"][k]), i, d["boxes"][k])
            for i, d in enumerate(detections)
            for k in range(len(d["scores"]))
            if int(d["classes"][k]) == c
        ]
        preds.sort(key=lambda x: -x[0])
        class_aps = []
        for t_index, threshold in enumerate(thresholds):
            used = [np.zeros(len(b), dtype=bool) for b in gt]
            tp, fp = [], []
            for score, i, box in preds:
                overlaps = numpy_iou(box, gt[i])
                j = int(np.argmax(overlaps)) if len(overlaps) else -1
                if j >= 0 and overlaps[j] > threshold:
                    if diff[i][j]:
                        continue
                    positive = not used[i][j]
                    used[i][j] = True
                else:
                    positive = False
                tp.append(int(positive))
                fp.append(int(not positive))
            tp, fp = np.cumsum(tp), np.cumsum(fp)
            recall = tp / float(total)
            precision = tp / np.maximum(tp + fp, 1)
            class_aps.append(voc_ap(recall, precision, mode))
            if t_index == 0:
                precisions.append(float(precision[-1]) if len(precision) else 0.0)
                recalls.append(float(recall[-1]) if len(recall) else 0.0)
        aps.append(class_aps)
    if not aps:
        raise ValueError("Validation contains no non-difficult ground-truth objects")
    return dict(
        map50=float(np.mean(np.asarray(aps)[:, 0])),
        map5095=float(np.mean(aps)),
        precision=float(np.mean(precisions)),
        recall=float(np.mean(recalls)),
    )


# TorchVision adapter, ordered frozen inference and image prefetching.
_COCO_SLOTS = FasterRCNN_ResNet50_FPN_Weights.COCO_V1.meta["categories"]
COCO_LABEL_IDS = [i for i, name in enumerate(_COCO_SLOTS) if name not in ("__background__", "N/A")]
COCO_NAMES = [_COCO_SLOTS[i] for i in COCO_LABEL_IDS]


def project_native_logits(logits, label_ids):
    """Keep native 91-way probabilities, folding unused slots into background.

    This is an exact probability-preserving view, not an 81-way renormalization.
    The trainable head and exported detector still have all original 91 outputs.
    """
    if tuple(label_ids) == tuple(range(1, logits.shape[1])):
        return logits
    ids = torch.as_tensor(label_ids, device=logits.device, dtype=torch.long)
    unused = [i for i in range(logits.shape[1]) if i not in label_ids]
    background = torch.logsumexp(logits[:, unused], dim=1, keepdim=True)
    return torch.cat((background, logits.index_select(1, ids)), dim=1)


class NativeClassifier(torch.nn.Linear):
    def __init__(self, in_features, out_features, label_ids):
        super().__init__(in_features, out_features)
        self.label_ids = tuple(label_ids)

    def project_logits(self, logits):
        return project_native_logits(logits, self.label_ids)

    def forward(self, features):
        return self.project_logits(F.linear(features, self.weight, self.bias))


def native_detections(boxes, scores, threshold, nms_iou, max_det, resized_shape=None, original_shape=None):
    """torchvision RoI postprocessing, retaining (proposal row, class) identity.

    Arrays are in original-image continuous xyxy coordinates. Tiny-box removal
    and NMS run in the resized image frame, just as in RoIHeads; the returned
    boxes are transformed back only after selection. Background is index zero.
    """
    b = torch.as_tensor(np.asarray(boxes), dtype=torch.float32)
    s = torch.as_tensor(np.asarray(scores), dtype=torch.float32)
    if b.shape != (*s.shape, 4) or s.ndim != 2:
        raise ValueError("Expected boxes [R,C+1,4] and scores [R,C+1]")
    rows = torch.arange(len(b))[:, None].expand_as(s)[:, 1:].reshape(-1)
    labels = torch.arange(s.shape[1])[None, :].expand_as(s)[:, 1:].reshape(-1)
    b, s = b[:, 1:].reshape(-1, 4), s[:, 1:].reshape(-1)
    if resized_shape is not None:
        b = resize_boxes(b, original_shape, resized_shape)
        b = box_ops.clip_boxes_to_image(b, resized_shape)
    ids = torch.where(s > threshold)[0]
    b, s, labels, rows = b[ids], s[ids], labels[ids], rows[ids]
    ids = box_ops.remove_small_boxes(b, min_size=1e-2)
    b, s, labels, rows = b[ids], s[ids], labels[ids], rows[ids]
    ids = box_ops.batched_nms(b, s, labels, nms_iou)[:max_det]
    b, s, labels, rows = b[ids], s[ids], labels[ids], rows[ids]
    if resized_shape is not None:
        b = resize_boxes(b, resized_shape, original_shape)
    return dict(boxes=b.numpy(), scores=s.numpy(), classes=(labels - 1).numpy(), rows=rows.numpy())


def state_fingerprint(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        if name.startswith("roi_heads.box_predictor.cls_score."):
            continue
        value = value.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str((tuple(value.shape), str(value.dtype))).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def restore_checkpoint_norms(module, state, prefix="", frozen_eps=1e-5):
    """Match pretrained factories' FrozenBatchNorm without fetching ImageNet.

    weights=None factories build BatchNorm; the COCO-pretrained factory used
    upstream builds FrozenBatchNorm. Its lack of num_batches_tracked identifies
    the latter. Using ordinary BN merely in eval mode would lose this contract.
    """
    for name, child in list(module.named_children()):
        key = prefix + name + "."
        if isinstance(child, torch.nn.BatchNorm2d) and key + "num_batches_tracked" not in state:
            setattr(module, name, FrozenBatchNorm2d(child.num_features, eps=frozen_eps))
        else:
            restore_checkpoint_norms(child, state, key, frozen_eps)


class TorchvisionBridge:
    def __init__(self, opt):
        self.opt = opt
        self.device = torch.device("cpu" if opt.device == "cpu" else "cuda:" + opt.device)
        self.architecture = opt.architecture
        names = list(opt.weight_names)
        payload = torch.load(opt.weights, map_location="cpu", weights_only=True)
        if isinstance(payload, dict) and "state_dict" in payload:
            if payload.get("architecture", self.architecture) != self.architecture:
                raise ValueError(f"Expected {self.architecture} weights for {opt.dataset}")
            if payload.get("names", names) != names:
                raise ValueError("Checkpoint class order differs from the selected dataset")
            if payload.get("preprocessing", opt.preprocessing) != opt.preprocessing:
                raise ValueError(f"Expected {opt.preprocessing} preprocessing for {opt.dataset}")
            state = payload["state_dict"]
        else:
            state = payload
        outputs = state["roi_heads.box_predictor.cls_score.weight"].shape[0]
        if isinstance(payload, dict) and payload.get("model_label_ids"):
            label_ids = payload["model_label_ids"]
        elif outputs == 91 and names == COCO_NAMES:
            label_ids = COCO_LABEL_IDS
        else:
            label_ids = list(range(1, outputs))
        if (
            len(label_ids) != len(names)
            or len(set(label_ids)) != len(names)
            or any(i <= 0 or i >= outputs for i in label_ids)
        ):
            raise ValueError("Checkpoint class count differs from the selected dataset")
        self.model_label_ids = list(label_ids)
        self.num_foreground_classes = len(names)
        constructor = {
            "mobilenet_v3_large_fpn": fasterrcnn_mobilenet_v3_large_fpn,
            "resnet50_fpn": fasterrcnn_resnet50_fpn,
        }[self.architecture]
        # Full detector weights are already local. Never fetch COCO/ImageNet.
        self.model = constructor(
            weights=None,
            weights_backbone=None,
            num_classes=outputs,
            min_size=opt.imgsz,
            max_size=opt.max_size,
            box_score_thresh=opt.conf_thres,
            box_nms_thresh=opt.nms_iou,
            box_detections_per_img=opt.max_det,
        )
        restore_checkpoint_norms(
            self.model, state, frozen_eps=0.0 if self.architecture == "resnet50_fpn" else 1e-5
        )
        self.model.load_state_dict(state, strict=True)
        self.model.to(self.device).eval().requires_grad_(False)
        self.weight = self.model.roi_heads.box_predictor.cls_score.weight.detach().cpu().numpy().copy()
        self.bias = self.model.roi_heads.box_predictor.cls_score.bias.detach().cpu().numpy().copy()
        self.frozen = state_fingerprint(self.model)
        self.resize_shapes = {}
        self.meta = dict(
            backend="torchvision",
            architecture=self.architecture,
            names=names,
            torch_version=str(torch.__version__),
            torchvision_version=str(torchvision.__version__),
            frozen_fingerprint=self.frozen,
            feature_blob="roi_heads.box_head",
            coordinate_convention="zero-based continuous xyxy",
            preprocessing=opt.preprocessing,
            min_size=opt.imgsz,
            max_size=opt.max_size,
            nms_device="cpu",
            checkpoint_sha256=hashlib.sha256(Path(opt.weights).read_bytes()).hexdigest(),
        )
        self.meta["model_label_ids"] = self.model_label_ids
        self.meta["native_output_slots"] = outputs

    def prepare_image(self, path):
        if self.opt.preprocessing == "grayscale":
            image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
            if image is None:
                raise ValueError("Cannot read image: " + str(path))
            result = torch.from_numpy(image.astype(np.float32) / 255.0).unsqueeze(0).repeat(3, 1, 1)
            return result.pin_memory() if self.device.type == "cuda" else result
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Cannot read image: " + str(path))
        result = torch.from_numpy(image[:, :, ::-1].copy()).permute(2, 0, 1).float().div(255)
        return result.pin_memory() if self.device.type == "cuda" else result

    def image_tensor(self, path):
        return self.prepare_image(path).to(self.device, non_blocking=True)

    @torch.no_grad()
    def extract(self, image, as_numpy=True, prepared_image=None):
        model = self.model
        model.eval()
        original = (
            self.image_tensor(image)
            if prepared_image is None
            else prepared_image.to(self.device, non_blocking=True)
        )
        shape = tuple(original.shape[-2:])
        images, _ = model.transform([original], None)
        features = model.backbone(images.tensors)
        if isinstance(features, torch.Tensor):
            features = OrderedDict([("0", features)])
        proposals, _ = model.rpn(images, features, None)
        pooled = model.roi_heads.box_roi_pool(features, proposals, images.image_sizes)
        roi_features = model.roi_heads.box_head(pooled)
        logits, regression = model.roi_heads.box_predictor(roi_features)
        decoded = model.roi_heads.box_coder.decode(regression, proposals)
        decoded = box_ops.clip_boxes_to_image(decoded, images.image_sizes[0])
        flat = resize_boxes(decoded.reshape(-1, 4), images.image_sizes[0], shape)
        boxes = flat.reshape(decoded.shape)
        self.resize_shapes[shape] = images.image_sizes[0]
        effective_logits = project_native_logits(logits, self.model_label_ids)
        boxes = boxes[:, [0] + self.model_label_ids]
        result = dict(
            features=roi_features, logits=effective_logits, scores=effective_logits.softmax(-1), boxes=boxes
        )
        if not bool(torch.stack([torch.isfinite(v).all() for v in result.values()]).all()):
            raise FloatingPointError("Non-finite torchvision detector output")
        return dict({k: v.cpu().numpy() if as_numpy else v for k, v in result.items()}, shape=np.array(shape))

    def detections(self, boxes, scores, opt, shape=None):
        resized = self.resize_shapes[tuple(shape)] if shape is not None else None
        return native_detections(
            boxes,
            scores,
            opt.conf_thres,
            opt.nms_iou,
            opt.val_max_det,
            resized_shape=resized,
            original_shape=shape,
        )

    @torch.no_grad()
    def set_head(self, head):
        self.model.roi_heads.box_predictor.cls_score.load_state_dict(head.state_dict(), strict=True)

    def assert_frozen(self):
        if state_fingerprint(self.model) != self.frozen:
            raise RuntimeError("Frozen detector parameters or buffers changed")

    def export(self, head, path):
        self.set_head(head)
        self.assert_frozen()
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        payload = dict(
            format="stage1-torchvision-detector-v1",
            architecture=self.architecture,
            names=self.meta["names"],
            preprocessing=self.opt.preprocessing,
            model_label_ids=self.model_label_ids,
            state_dict={k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()},
            detector_options=dict(
                imgsz=self.opt.imgsz,
                max_size=self.opt.max_size,
                conf_thres=self.opt.conf_thres,
                nms_iou=self.opt.nms_iou,
                max_det=self.opt.max_det,
            ),
            frozen_fingerprint=self.frozen,
        )
        try:
            torch.save(payload, temporary)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    def close(self):
        pass

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()


class ParallelFrozenBridge:
    def __init__(self, opt):
        self.primary = TorchvisionBridge(opt)
        self.devices = [int(value) for value in opt.forward_devices.split(",")]
        if len(self.devices) < 2 or len(set(self.devices)) != len(self.devices):
            raise ValueError("Frozen pipeline needs at least two distinct CUDA devices")
        if str(self.devices[0]) != opt.device:
            raise ValueError("First forward device must own the classifier")
        self.bridges = [self.primary]
        for device in self.devices[1:]:
            other = copy(self.primary)
            other.opt = deepcopy(opt)
            other.opt.device = str(device)
            other.device = torch.device("cuda:" + str(device))
            with torch.cuda.device(device):
                other.model = deepcopy(self.primary.model).to(other.device).eval().requires_grad_(False)
            other.resize_shapes = {}
            self.bridges.append(other)
        self.streams = []
        for device in self.devices:
            torch.cuda.synchronize(device)
            self.streams.append(torch.cuda.Stream(device=device))
        self.primary.meta["forward_devices"] = self.devices
        self.primary.meta["parallel_mode"] = "ordered-frozen-inference-single-classifier"

    def __getattr__(self, name):
        return getattr(self.primary, name)

    def __enter__(self):
        return self

    def __exit__(self, *args):
        for bridge in self.bridges:
            bridge.close()

    def set_head(self, head):
        for device, bridge in zip(self.devices, self.bridges):
            with torch.cuda.device(device):
                bridge.set_head(head)
        for device in self.devices:
            torch.cuda.synchronize(device)

    def assert_frozen(self):
        for bridge in self.bridges:
            bridge.assert_frozen()

    def export(self, head, path):
        return self.primary.export(head, path)

    def prepared_outputs(self, dataset, indices):
        def compute(index, slot):
            bridge = self.bridges[slot]
            stream = self.streams[slot]
            with torch.cuda.device(self.devices[slot]), torch.cuda.stream(stream):
                sample = dataset[index]
                image = bridge.prepare_image(sample.path)
                result = bridge.extract(sample.path, as_numpy=False, prepared_image=image)
                shape = tuple(result["shape"])
                resized = bridge.resize_shapes[shape]
                event = torch.cuda.Event()
                event.record(stream)
                return sample, result, resized, event, slot

        pools = [
            ThreadPoolExecutor(max_workers=1, thread_name_prefix="frozen-gpu" + str(d)) for d in self.devices
        ]
        iterator = iter(enumerate(indices))
        pending = deque()

        def submit_next():
            try:
                position, index = next(iterator)
            except StopIteration:
                return False
            slot = position % len(pools)
            pending.append(pools[slot].submit(compute, index, slot))
            return True

        try:
            for _ in range(2 * len(pools)):
                if not submit_next():
                    break
            while pending:
                sample, result, resized, event, slot = pending.popleft().result()
                submit_next()
                with torch.cuda.device(self.devices[0]):
                    stream = torch.cuda.current_stream(self.devices[0])
                    stream.wait_event(event)
                    if slot:
                        source_result = result
                        result = {
                            key: (
                                value.to(self.device, non_blocking=True)
                                if isinstance(value, torch.Tensor)
                                else value
                            )
                            for key, value in source_result.items()
                        }
                        # Finish the small cross-GPU copies before source buffers can be reclaimed.
                        stream.synchronize()
                        del source_result
                    for value in result.values():
                        if isinstance(value, torch.Tensor):
                            value.record_stream(stream)
                    self.primary.resize_shapes[tuple(result["shape"])] = resized
                    yield sample, result
        finally:
            for future in pending:
                future.cancel()
            for pool in pools:
                pool.shutdown(wait=True)


def prepared_samples(dataset, indices, bridge, workers=0, depth=4):
    prepare = getattr(bridge, "prepare_image", None)
    if not workers or prepare is None:
        for index in indices:
            sample = dataset[index]
            yield sample, None
        return

    def load(index):
        sample = dataset[index]
        return sample, prepare(sample.path)

    iterator = iter(indices)
    pending = deque()
    with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="stage1-read") as pool:
        try:
            for _ in range(max(workers, depth)):
                try:
                    pending.append(pool.submit(load, next(iterator)))
                except StopIteration:
                    break
            while pending:
                value = pending.popleft().result()
                try:
                    pending.append(pool.submit(load, next(iterator)))
                except StopIteration:
                    pass
                yield value
        finally:
            for future in pending:
                future.cancel()


def extract_prepared(bridge, sample, image=None, as_numpy=False):
    if not hasattr(bridge, "prepare_image"):
        return bridge.extract(sample.path)
    if image is None:
        return bridge.extract(sample.path, as_numpy=as_numpy)
    return bridge.extract(sample.path, as_numpy=as_numpy, prepared_image=image)


def prepared_outputs(dataset, indices, bridge, workers=0):
    if hasattr(bridge, "prepared_outputs"):
        yield from bridge.prepared_outputs(dataset, indices)
        return
    prepared = prepared_samples(dataset, indices, bridge, workers)
    try:
        for sample, image in prepared:
            yield sample, extract_prepared(bridge, sample, image, as_numpy=False)
    finally:
        prepared.close()


# Persist only frame identities, boxes and labels. Features are recomputed per image.
FIELDS = ("rows", "classes", "boxes", "labels", "reference_scores")


def atomic_json(path, data):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def save_entries(path, entries):
    values = list(entries.values())
    arrays = {key: np.concatenate([v[key] for v in values]) for key in FIELDS}
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(
            handle,
            paths=np.asarray(list(entries)),
            offsets=np.r_[0, np.cumsum([len(v["rows"]) for v in values])],
            shapes=np.stack([v["shape"] for v in values]),
            **arrays,
        )
    temporary.replace(path)


def load_entries(path):
    entries = {}
    with np.load(path, allow_pickle=False) as data:
        arrays = {key: data[key] for key in FIELDS}
        paths, offsets, shapes = data["paths"], data["offsets"], data["shapes"]
        for i, name in enumerate(paths):
            lo, hi = map(int, offsets[i : i + 2])
            entry = {key: arrays[key][lo:hi].copy() for key in FIELDS}
            entry["shape"] = shapes[i].copy()
            entries[str(name)] = entry
    return entries


def annotation_signature(dataset):
    """Fingerprint the actual labels and the reader convention, without decoding images."""
    if getattr(dataset, "format", None) == "bdd2018_zip":
        return dataset.annotation_fingerprint
    annotation = getattr(dataset, "annotation", None)
    if annotation is not None:
        return hashlib.sha256(Path(annotation).read_bytes()).hexdigest()
    if getattr(dataset, "format", None) != "voc":
        raise ValueError("Persistent lazy frame cache supports COCO JSON or VOC XML datasets")
    directory = Path(dataset.root) / dataset.config.get("annotation_dir", "Annotations")
    digest = hashlib.sha256()
    reader = dict(
        format="voc",
        coordinates=dataset.config.get("voc_coordinates", "one_based_inclusive"),
        annotation_directory=str(directory.resolve()),
    )
    digest.update(json.dumps(reader, sort_keys=True).encode())
    for image in dataset.paths:
        path = directory / (Path(image).stem + ".xml")
        content = path.read_bytes()
        digest.update(str(path.resolve()).encode() + b"\0")
        digest.update(len(content).to_bytes(8, "big") + content)
    return digest.hexdigest()


def dataset_signature(dataset):
    signature = dict(
        annotation_sha256=annotation_signature(dataset),
        image_paths_sha256=hashlib.sha256("\n".join(map(str, dataset.paths)).encode()).hexdigest(),
        images=len(dataset),
        names=list(dataset.names),
    )
    profile = getattr(dataset, "evaluation_profile", "coco")
    if profile != "coco":
        signature["evaluation_profile"] = profile
    return signature


def training_signature(dataset, bridge, opt):
    data = dataset_signature(dataset)
    # Keep the existing COCO key byte-for-byte compatible with saved shards.
    format_name = getattr(dataset, "format", None)
    protocol = (
        "fixed-greedy-voc-v1"
        if format_name == "voc"
        else "fixed-greedy-bdd2018-v1"
        if format_name == "bdd2018_zip"
        else "fixed-greedy-ioa-crowd-v1"
    )
    return dict(
        protocol=protocol,
        source_checkpoint=bridge.meta["checkpoint_sha256"],
        frozen_fingerprint=bridge.frozen,
        annotation_sha256=data["annotation_sha256"],
        image_paths_sha256=data["image_paths_sha256"],
        images=data["images"],
        names=data["names"],
        architecture=opt.architecture,
        preprocessing=opt.preprocessing,
        imgsz=opt.imgsz,
        max_size=opt.max_size,
        conf_thres=opt.conf_thres,
        nms_iou=opt.nms_iou,
        max_det=opt.val_max_det,
        match_iou=opt.match_iou,
    )


class FrameCache(dict):
    def __init__(self, root, signature, flush_images=512):
        super().__init__()
        encoded = json.dumps(signature, sort_keys=True, separators=(",", ":")).encode()
        self.directory = Path(root) / hashlib.sha256(encoded).hexdigest()
        self.directory.mkdir(parents=True, exist_ok=True)
        self.lock = (self.directory / "cache.lock").open("a")
        try:
            fcntl.flock(self.lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self.lock.close()
            raise RuntimeError("Another process is filling this exact frame cache")
        self.signature = signature
        self.pending = {}
        self.flush_images = flush_images
        self.shards = []
        self.counts = dict(observations=0, tp=0, fp=0, array_bytes=0)
        self.manifest = self.directory / "manifest.json"
        if self.manifest.exists():
            previous = json.loads(self.manifest.read_text())
            if previous["signature"] != signature:
                raise ValueError("Frame cache signature mismatch")
            for name in previous["shards"]:
                if Path(name).name != name:
                    raise ValueError("Invalid cache shard filename")
                for key, value in load_entries(self.directory / name).items():
                    self._insert(key, value, pending=False)
                self.shards.append(name)
        self.loaded_images = len(self)
        self._write_manifest()

    def _insert(self, key, value, pending=True):
        if key in self:
            raise ValueError("Attempted to replace a fixed frame identity")
        dict.__setitem__(self, key, value)
        n = len(value["labels"])
        tp = int(value["labels"].sum())
        self.counts["observations"] += n
        self.counts["tp"] += tp
        self.counts["fp"] += n - tp
        self.counts["array_bytes"] += sum(v.nbytes for v in value.values())
        if pending:
            self.pending[key] = value

    def __setitem__(self, key, value):
        self._insert(key, value)
        if len(self.pending) >= self.flush_images:
            self.flush()

    def summary(self):
        return dict(
            mode="lazy",
            images=len(self),
            loaded_images=self.loaded_images,
            expected_images=self.signature["images"],
            complete=len(self) == self.signature["images"],
            cache_directory=str(self.directory),
            **self.counts,
        )

    def _write_manifest(self):
        atomic_json(
            self.manifest,
            dict(
                signature=self.signature, shards=self.shards, persisted_images=len(self) - len(self.pending)
            ),
        )

    def flush(self):
        if not self.pending:
            return
        name = "frames_{:06d}.npz".format(len(self.shards))
        save_entries(self.directory / name, self.pending)
        self.shards.append(name)
        self.pending.clear()
        self._write_manifest()

    def close(self):
        self.flush()
        if not self.lock.closed:
            fcntl.flock(self.lock, fcntl.LOCK_UN)
            self.lock.close()


def capture_rng():
    state = np.random.get_state()
    return dict(
        python=random.getstate(),
        torch=torch.get_rng_state(),
        numpy=[state[0], state[1].tolist(), state[2], state[3], state[4]],
        cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    )


def restore_rng(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"].cpu())
    name, keys, position, has_gauss, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, has_gauss, cached))
    if state["cuda"] and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([value.cpu() for value in state["cuda"]])


def restore_optimizer(head, optimizer, scheduler, checkpoint, records, seed):
    head.load_state_dict(checkpoint["cls_state_dict"], strict=True)
    optimizer.load_state_dict(checkpoint["optimizer"])
    if "scheduler_state" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler_state"])
        scheduler_source = "saved scheduler"
    else:
        steps = sum(int(records[e]["optimizer_steps"]) > 0 for e in records if e > 0)
        for base, group in zip(scheduler.base_lrs, optimizer.param_groups):
            expected = (
                scheduler.eta_min
                + (base - scheduler.eta_min) * (1 + math.cos(math.pi * steps / scheduler.T_max)) / 2
            )
            if not math.isclose(group["lr"], expected, rel_tol=1e-9, abs_tol=1e-14):
                raise ValueError("Legacy optimizer LR disagrees with original cosine schedule")
        scheduler.last_epoch = steps
        scheduler._step_count = steps + 1
        scheduler._last_lr = [group["lr"] for group in optimizer.param_groups]
        scheduler_source = "reconstructed cosine position, checked against saved optimizer LR"
    if "rng_state" in checkpoint:
        restore_rng(checkpoint["rng_state"])
        rng_source = "saved RNG states"
    else:
        # Old checkpoints did not save the sampler RNG. Do not claim bitwise replay.
        resume_seed = seed + int(checkpoint["epoch"])
        random.seed(resume_seed)
        np.random.seed(resume_seed)
        torch.manual_seed(resume_seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(resume_seed)
        rng_source = "legacy RNG absent; reseeded at epoch boundary with seed+completed_epoch"
    return dict(
        scheduler=scheduler_source,
        rng=rng_source,
        optimizer_steps_per_parameter=[int(s["step"].item()) for s in optimizer.state.values()],
        lr=[g["lr"] for g in optimizer.param_groups],
    )


def resume_stage1(source, destination, opt, bridge, head, optimizer, scheduler, train_set, cohort):
    source, destination = Path(source).resolve(), Path(destination).resolve()
    if source == destination:
        raise ValueError("Resume must use a new output directory")
    previous = json.loads((source / "config.json").read_text())
    allowed = {
        "name",
        "project",
        "device",
        "forward_devices",
        "exist_ok",
        "reuse_baseline_run",
        "resume_run",
        "performance_revision",
        "prefetch_workers",
        "head_parity_interval",
    }
    for key, value in previous.items():
        if key not in allowed and getattr(opt, key, None) != value:
            raise ValueError("Resume changes experiment setting: " + key)
    path = source / "weights/last.pt"
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    epoch = int(checkpoint["epoch"])
    if not 0 < epoch < opt.epochs:
        raise ValueError("Checkpoint has no remaining epochs")
    if (
        checkpoint["format"] != "stage1-torchvision-classifier-v1"
        or checkpoint["names"] != previous["weight_names"]
    ):
        raise ValueError("Wrong checkpoint format or class order")
    for key in ("checkpoint_sha256", "frozen_fingerprint"):
        if checkpoint["detector"][key] != bridge.meta[key]:
            raise ValueError("Frozen detector changed: " + key)
    manifest = json.loads((source / "train_data.json").read_text())
    if manifest["images"] != list(map(str, train_set.paths)):
        raise ValueError("Training image order or membership changed")
    previous_cache = json.loads((source / "cohort_info.json").read_text())["training"]
    if Path(previous_cache["cache_directory"]).resolve() != cohort.directory.resolve() or len(cohort) != len(
        train_set
    ):
        raise ValueError("Original complete fixed-frame cache is required")
    records = {}
    history = destination / "history"
    history.mkdir()
    for file in source.glob("*.csv"):
        shutil.copyfile(file, history / file.name)
    for index in range(epoch + 1):
        archive = source / "weights" / ("epoch%03d.pt" % index)
        saved = torch.load(archive, map_location="cpu", weights_only=True)
        if saved["epoch"] != index:
            raise ValueError("Archived epoch number mismatch")
        records[index] = saved["metrics"]
        if index > 0 and "scheduler_state" not in checkpoint and "optimizer_steps" not in records[index]:
            # Accepted steps are logged separately from validation metrics.
            rows = list(csv.DictReader((source / "epoch_metrics.csv").open()))
            records[index] = dict(
                records[index],
                optimizer_steps=int(next(r["optimizer_steps"] for r in rows if int(r["epoch"]) == index)),
            )
        shutil.copyfile(archive, destination / "weights" / archive.name)
    archived_last = source / "weights" / ("epoch%03d.pt" % epoch)
    if hashlib.sha256(path.read_bytes()).digest() != hashlib.sha256(archived_last.read_bytes()).digest():
        raise ValueError("Last checkpoint is not the final completed epoch archive")
    shutil.copyfile(path, destination / "weights/last.pt")
    recovery = restore_optimizer(head, optimizer, scheduler, checkpoint, records, opt.seed)
    behavior = {
        key: value.to(next(head.parameters()).device)
        for key, value in checkpoint["behavior_state_dict"].items()
    }
    report = dict(
        source=str(source),
        checkpoint=str(path),
        checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        completed_epoch=epoch,
        next_epoch=epoch + 1,
        total_epochs=opt.epochs,
        source_preserved=True,
        partial_next_epoch_restarted=True,
        training_images=len(train_set),
        fixed_cache_images=len(cohort),
        **recovery,
    )
    (destination / "resume_record.json").write_text(json.dumps(report, indent=2) + "\n")
    return epoch, records, behavior, report


# RCPT candidate selection, matching, optimization and evaluation.
@torch.no_grad()
def candidate_inverse_counts(obs, nc, mask=None):
    """Encode (image, RoI row, class) injectively for CUDA's 1-D unique kernel."""
    rows = obs.raw_rows if mask is None else obs.raw_rows[mask]
    if not len(rows):
        empty = rows.new_empty(0)
        return empty, empty
    images = obs.image_ids if mask is None else obs.image_ids[mask]
    classes = obs.classes if mask is None else obs.classes[mask]
    keys = (images * (rows.max() + 1) + rows) * nc + classes
    _, inverse, counts = torch.unique(keys, return_inverse=True, return_counts=True)
    return inverse, counts


@torch.no_grad()
def class_macro_weights(obs, nc, dtype):
    """Cache detached masks once per batch, including random unit exposure."""
    key = (nc, dtype, obs.classes.device)
    cached = getattr(obs, "_macro_weights", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    member = obs.classes[None, :] == torch.arange(nc, device=obs.classes.device)[:, None]
    random = obs.random_context
    if random is None:
        random = torch.zeros_like(obs.classes, dtype=torch.bool)
    g = (member & ~random[None, :]).to(dtype)
    r = (member & random[None, :]).to(dtype)
    inverse, counts = candidate_inverse_counts(obs, nc, random)
    exposure = torch.ones(len(obs.classes), device=obs.classes.device, dtype=dtype)
    exposure[random] = counts[inverse].to(dtype).reciprocal()
    result = (g, r * exposure[None, :], r)
    obs._macro_weights = (key, result)
    return result


def macro_mean(values, weights):
    """Mean within each present class, then mean across present classes."""
    counts = weights.sum(1)
    present = counts > 0
    # Use 1 only for empty classes; fractional exposure sums must not be clamped.
    denominator = torch.where(present, counts, torch.ones_like(counts))
    means = (weights * values[None, :]).sum(1) / denominator
    return means.sum() / present.sum().clamp_min(1)


@torch.no_grad()
def reference_indices(boxes, reference_scores, nc, cap):
    valid = torch.isfinite(boxes[:, 1:]).all(2) & torch.isfinite(reference_scores[:, 1:])
    ranked = reference_scores[:, 1:].transpose(0, 1).masked_fill(~valid.transpose(0, 1), -float("inf"))
    k = min(len(boxes), cap)
    # torch 1.10 supports stable ordering through sort, but not argsort.
    order = torch.sort(ranked, dim=1, descending=True, stable=True).indices[:, :k]
    counts = valid.sum(0).clamp_max(k)
    keep = torch.arange(k, device=boxes.device)[None, :] < counts[:, None]
    classes = torch.arange(nc, device=boxes.device)[:, None].expand(nc, k)[keep]
    rows = order[keep]
    return rows, classes, counts.cpu().tolist()


@torch.no_grad()
def batched_class_suppression(pool, nms_iou, chunk_classes=8):
    """Same per-class IoUs, in bounded batches; never global N x N."""
    classes = list(pool.class_indices)
    counts = [len(pool.class_indices[c]) for c in classes]
    maximum = max(counts, default=0)
    if not maximum:
        return {c: np.zeros((0, 0), dtype=bool) for c in classes}
    index = np.zeros((len(classes), maximum), dtype=np.int64)
    for i, c in enumerate(classes):
        index[i, : counts[i]] = pool.class_indices[c]
    padded = pool.boxes[torch.as_tensor(index, device=pool.boxes.device)].float()
    chunks = []
    for start in range(0, len(classes), chunk_classes):
        a = padded[start : start + chunk_classes]
        lo = torch.maximum(a[:, :, None, :2], a[:, None, :, :2])
        hi = torch.minimum(a[:, :, None, 2:], a[:, None, :, 2:])
        wh = (hi - lo).clamp_min(0)
        inter = wh[..., 0] * wh[..., 1]
        area = (a[..., 2] - a[..., 0]).clamp_min(0) * (a[..., 3] - a[..., 1]).clamp_min(0)
        overlap = inter / (area[:, :, None] + area[:, None, :] - inter).clamp_min(1e-9)
        chunks.append(overlap > float(nms_iou))
    matrices = torch.cat(chunks).cpu().numpy()
    result = {}
    for i, c in enumerate(classes):
        matrix = matrices[i, : counts[i], : counts[i]]
        np.fill_diagonal(matrix, True)
        result[c] = matrix
    return result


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


def box_iou_xyxy(box1, box2):
    """Pairwise IoU in the torchvision continuous-edge pixel convention."""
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


def clip_boxes_to_shape(boxes, height, width):
    if boxes.numel() == 0:
        return boxes.reshape(0, 4)
    result = boxes.clone()
    result[:, [0, 2]] = result[:, [0, 2]].clamp(0, float(width))
    result[:, [1, 3]] = result[:, [1, 3]].clamp(0, float(height))
    return result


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


def build_class_suppression(pool, nms_iou):
    """Same compact per-class matrices, with batched GPU computation."""
    return batched_class_suppression(pool, nms_iou)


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
        pool.behavior_scores, temperature, conf_threshold, exploration_eps
    )
    if not bool(torch.isfinite(logw).all()):
        raise FloatingPointError("Non-finite behavior PL weights.")
    u = torch.rand_like(logw).clamp_(1e-7, 1 - 1e-7)
    order = torch.argsort(logw - torch.log(-torch.log(u)), descending=True).cpu().tolist()
    n = int(pool.scores.numel())
    active = np.ones(n, dtype=bool)
    classes_cpu = pool_cpu_classes(pool)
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
    """One deterministic diagnostic context from the same pre-NMS pool."""
    order = torch.argsort(pool.behavior_scores, descending=True).cpu().tolist()
    active = np.ones(len(order), dtype=bool)
    classes_cpu = pool_cpu_classes(pool)
    behavior_cpu = pool.behavior_scores.cpu().numpy()
    kept = []
    for action in order:
        if float(behavior_cpu[action]) <= conf_threshold:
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


def pool_cpu_classes(pool):
    if not hasattr(pool, "_cpu_classes"):
        pool._cpu_classes = pool.classes.cpu().numpy()
    return pool._cpu_classes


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
        return dict(
            n=0,
            tp=0,
            fp=0,
            ece=1.0,
            brier=1.0,
            nll=float("nan"),
            bias=float("nan"),
            auroc=0.5,
            ap=0.0,
            mean_tp=np.nan,
            mean_fp=np.nan,
            gap=np.nan,
            hist_overlap=1.0,
        )

    ece = 0.0
    bin_ids = np.minimum((np.clip(scores, 0, 1) * bins).astype(int), bins - 1)
    for bin_id in range(bins):
        mask = bin_ids == bin_id
        if mask.any():
            ece += mask.mean() * abs(scores[mask].mean() - labels[mask].mean())
    brier = float(np.mean((scores - labels) ** 2))
    clipped = np.clip(scores, 1e-12, 1 - 1e-12)
    nll = float(np.mean(-labels * np.log(clipped) - (1 - labels) * np.log1p(-clipped)))
    bias = float(np.mean(scores - labels))

    n_pos, n_neg = int(labels.sum()), int((1 - labels).sum())
    auroc, ap = 0.5, 0.0
    if n_pos and n_neg:
        order_asc = np.argsort(scores, kind="mergesort")
        sorted_scores = scores[order_asc]
        ranks = np.empty(n, dtype=np.float64)
        starts = np.r_[0, np.flatnonzero(sorted_scores[1:] != sorted_scores[:-1]) + 1]
        ends = np.r_[starts[1:], n]
        ranks[order_asc] = np.repeat((starts + 1 + ends) / 2.0, ends - starts)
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
        n=n,
        tp=n_pos,
        fp=n_neg,
        ece=float(ece),
        brier=brier,
        nll=nll,
        bias=bias,
        auroc=auroc,
        ap=ap,
        mean_tp=mean_tp,
        mean_fp=mean_fp,
        gap=(mean_tp - mean_fp) if n_pos and n_neg else float("nan"),
        hist_overlap=overlap,
    )


@dataclass
class PathObservations:
    image_ids: torch.Tensor
    raw_rows: torch.Tensor
    classes: torch.Tensor
    labels: torch.Tensor
    groups: torch.Tensor
    random_context: torch.Tensor = None


@torch.no_grad()
def observation_context_diagnostics(observations, scores, logits, nc, errors=None):
    """Audit label conflicts and report greedy/random risk separately.

    A context conflict is a candidate seen as both TP and FP. It is a diagnostic,
    not proof of harm or benefit. More changed output sets alone are not counted
    as evidence that probability targets became more informative.
    """
    if not len(scores):
        return dict(
            conflicting_candidate_fraction=0.0,
            greedy_FP_promoted_fraction=0.0,
            greedy_TP_demoted_fraction=0.0,
            greedy_NLL=float("nan"),
            random_NLL=float("nan"),
        )
    inverse, counts = candidate_inverse_counts(observations, nc)
    n = len(counts)
    count = torch.zeros(n, device=scores.device).scatter_add_(0, inverse, torch.ones_like(scores))
    positive = torch.zeros(n, device=scores.device).scatter_add_(0, inverse, observations.labels.float())
    conflict = (positive > 0) & (positive < count)
    random = observations.random_context
    if random is None:
        random = torch.zeros_like(observations.labels)

    def seen(mask):
        result = torch.zeros(n, device=scores.device)
        return result.scatter_add_(0, inverse, mask.float()) > 0

    greedy_fp = seen((~random) & (~observations.labels))
    greedy_tp = seen((~random) & observations.labels)
    random_tp = seen(random & observations.labels)
    random_fp = seen(random & (~observations.labels))
    if errors is None:
        errors = F.binary_cross_entropy_with_logits(logits, observations.labels.float(), reduction="none")
    g, _, r = class_macro_weights(observations, nc, errors.dtype)
    return dict(
        conflicting_candidate_fraction=float(conflict.float().mean()),
        greedy_FP_promoted_fraction=float((greedy_fp & random_tp).sum()) / max(int(greedy_fp.sum()), 1),
        greedy_TP_demoted_fraction=float((greedy_tp & random_fp).sum()) / max(int(greedy_tp.sum()), 1),
        greedy_NLL=(float(macro_mean(errors, g)) if bool((~random).any()) else float("nan")),
        random_NLL=(float(macro_mean(errors, r)) if bool(random.any()) else float("nan")),
    )


def fixed_class_metrics(per_class, baseline_classes, auc_classes):
    active_ok = bool(baseline_classes) and all(per_class[c]["n"] > 0 for c in baseline_classes)
    auc_ok = bool(auc_classes) and all(per_class[c]["tp"] > 0 and per_class[c]["fp"] > 0 for c in auc_classes)
    result = {}
    for key in ("ece", "brier", "nll", "ap"):
        result["macro_" + key] = (
            float(np.mean([per_class[c][key] for c in baseline_classes])) if active_ok else float("nan")
        )
    result["macro_auroc"] = (
        float(np.mean([per_class[c]["auroc"] for c in auc_classes])) if auc_ok else float("nan")
    )
    result["class_coverage_valid"] = active_ok and auc_ok
    return result


def probability_key(metrics, proper_loss=None):
    return (metrics["macro_ece"], -metrics["macro_auroc"], -metrics["macro_ap"])


def checkpoint_eligibility(metrics, baseline, opt):
    keys = ("macro_ece", "macro_auroc", "macro_ap", "map50", "map5095")
    if not metrics["class_coverage_valid"] or not all(math.isfinite(metrics[k]) for k in keys):
        return False, False
    calibration_ok = metrics["macro_ece"] <= baseline["macro_ece"] + opt.ece_tolerance
    discrimination_ok = (
        metrics["macro_auroc"] >= baseline["macro_auroc"] - opt.auroc_tolerance
        and metrics["macro_ap"] >= baseline["macro_ap"] - opt.ap_tolerance
    )
    detection_ok = (
        metrics["map50"] >= baseline["map50"] - opt.map50_tolerance
        and metrics["map5095"] >= baseline["map5095"] - opt.map5095_tolerance
    )
    eligible = calibration_ok and discrimination_ok and detection_ok
    chain_observed = (
        eligible
        and metrics["macro_ece"] < baseline["macro_ece"] - opt.improvement_delta
        and (
            metrics["macro_auroc"] > baseline["macro_auroc"] + opt.improvement_delta
            or metrics["macro_ap"] > baseline["macro_ap"] + opt.improvement_delta
        )
    )
    return eligible, chain_observed


def checkpoint_selection(records, baseline, opt):
    """Calibration first, then discrimination within an explicit ECE budget.

    Retain the selected checkpoints and the three-metric Pareto frontier.
    The selection budget is a preference, not a significance test.
    """
    valid = {
        int(epoch): m
        for epoch, m in records.items()
        if m.get("class_coverage_valid", False)
        and all(math.isfinite(m[k]) for k in ("macro_ece", "macro_auroc", "macro_ap", "map50", "map5095"))
        and m["map50"] >= baseline["map50"] - opt.map50_tolerance
        and m["map5095"] >= baseline["map5095"] - opt.map5095_tolerance
    }
    eligible = {epoch: m for epoch, m in valid.items() if checkpoint_eligibility(m, baseline, opt)[0]}
    if not eligible:
        raise ValueError("No baseline-eligible checkpoint records.")
    floor = min(m["macro_ece"] for m in eligible.values())
    limit = floor + opt.checkpoint_ece_slack
    band = [e for e, m in eligible.items() if m["macro_ece"] <= limit + 1e-15]

    def rank_key(e):
        m = eligible[e]
        if opt.checkpoint_rank == "auroc":
            return (-m["macro_auroc"], -m["macro_ap"], m["macro_ece"], e)
        return (-m["macro_ap"], -m["macro_auroc"], m["macro_ece"], e)

    def dominates(a, b):
        return (
            a["macro_ece"] <= b["macro_ece"]
            and a["macro_auroc"] >= b["macro_auroc"]
            and a["macro_ap"] >= b["macro_ap"]
            and (
                a["macro_ece"] < b["macro_ece"]
                or a["macro_auroc"] > b["macro_auroc"]
                or a["macro_ap"] > b["macro_ap"]
            )
        )

    # Raw single-metric optima and Pareto tradeoffs are diagnostic records.
    # They must not disappear merely because another main metric regresses.
    pareto = sorted(
        e for e, m in valid.items() if not any(other != e and dominates(n, m) for other, n in valid.items())
    )
    chain_pool = [e for e, m in eligible.items() if checkpoint_eligibility(m, baseline, opt)[1]]
    if chain_pool:
        chain_floor = min(eligible[e]["macro_ece"] for e in chain_pool)
        chain_pool = [
            e
            for e in chain_pool
            if eligible[e]["macro_ece"] <= chain_floor + opt.checkpoint_ece_slack + 1e-15
        ]
    return dict(
        best=min(band, key=rank_key),
        chain=min(chain_pool, key=rank_key) if chain_pool else None,
        best_ece=min(valid, key=lambda e: (*probability_key(valid[e]), e)),
        best_auroc=min(
            valid, key=lambda e: (-valid[e]["macro_auroc"], -valid[e]["macro_ap"], valid[e]["macro_ece"], e)
        ),
        best_ap=min(
            valid, key=lambda e: (-valid[e]["macro_ap"], -valid[e]["macro_auroc"], valid[e]["macro_ece"], e)
        ),
        minimum_eligible_ece=floor,
        ece_limit=limit,
        ece_slack=opt.checkpoint_ece_slack,
        rank_priority=opt.checkpoint_rank,
        valid_epochs=sorted(valid),
        eligible_epochs=sorted(eligible),
        calibration_band_epochs=sorted(band),
        pareto_epochs=pareto,
    )


def atomic_checkpoint_copy(source, target):
    source, target = Path(source), Path(target)
    temporary = target.with_name(target.name + ".tmp")
    try:
        shutil.copyfile(source, temporary)
        temporary.replace(target)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_checkpoint_aliases(weights_dir, selection):
    weights_dir = Path(weights_dir)
    roles = dict(
        best="best.pt",
        best_ece="best_ece.pt",
        best_auroc="best_auroc.pt",
        best_ap="best_ap.pt",
        chain="best_chain.pt",
    )
    for role, name in roles.items():
        epoch = selection[role]
        if epoch is not None:
            source = weights_dir / "epoch{:03d}.pt".format(epoch)
            if not source.is_file():
                raise FileNotFoundError("Missing archived checkpoint for {}: {}".format(role, source))
            atomic_checkpoint_copy(source, weights_dir / name)
        elif (weights_dir / name).exists():
            (weights_dir / name).unlink()
    (weights_dir / "checkpoint_selection.json").write_text(json.dumps(selection, indent=2), encoding="utf-8")


def append_csv(path, row):
    exists = path.is_file()
    fields = list(row)
    if exists:
        with path.open(encoding="utf-8", newline="") as source:
            fields = next(csv.reader(source))
        if set(fields) != set(row):
            raise ValueError("CSV schema changed for {}".format(path))
    with path.open("a", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def subset_observations(obs, mask):
    return PathObservations(
        *(
            getattr(obs, name)[mask]
            for name in ("image_ids", "raw_rows", "classes", "labels", "groups", "random_context")
        )
    )


def concatenate_observations(a, b):
    return PathObservations(
        *(
            torch.cat((getattr(a, name), getattr(b, name)))
            for name in ("image_ids", "raw_rows", "classes", "labels", "groups", "random_context")
        )
    )


def observation_losses(scores, logits, obs, nc, random_weight, return_errors=False):
    """Macro-average each branch first, then apply fixed G/R coefficients.

    For a sampled candidate the mean of its path-label log scores is used.
    This estimates its sampled-context average, not a context-dependent head.
    The greedy native context anchors this auxiliary probability supervision.
    Missing classes never renormalize a random-only class from rho to 1.
    An entirely empty branch contributes a connected zero, without changing
    the configured coefficient of the other branch.
    """
    if obs.random_context is None or any(t.requires_grad for t in (obs.labels, obs.classes)):
        raise ValueError("Detached labels and explicit context flags are required.")
    nll = F.binary_cross_entropy_with_logits(logits, obs.labels.to(logits.dtype), reduction="none")
    brier = (scores - obs.labels.to(scores.dtype)).square()
    g, r, _ = class_macro_weights(obs, nc, logits.dtype)
    greedy, sampled = macro_mean(nll, g), macro_mean(nll, r)
    proper = (1 - random_weight) * greedy + random_weight * sampled
    mixed_brier = (1 - random_weight) * macro_mean(brier, g) + random_weight * macro_mean(brier, r)
    result = (proper, mixed_brier, greedy, sampled)
    return result + (nll,) if return_errors else result


def objective_on_observations(scores, logits, observations, nc, opt, n_images):
    proper, brier, _, _ = observation_losses(scores, logits, observations, nc, opt.random_weight)
    return proper, proper, proper * 0, brier, proper


def build_reference_support(boxes, reference_scores, current_scores, behavior_scores, nc, cap):
    """Fixed membership per image/class, before final detection NMS.

    RPN's native proposal NMS already ran. A candidate is (RoI row, class),
    with its own class-specific regressed box. Background is never emitted.
    """
    if boxes.shape != (*reference_scores.shape, 4) or reference_scores.shape[1] != nc + 1:
        raise ValueError("Expected class-specific boxes and probabilities including background")
    rows, classes, counts = reference_indices(boxes, reference_scores, nc, cap)
    offsets = np.r_[0, np.cumsum(counts)]
    class_indices = {c: np.arange(offsets[c], offsets[c + 1], dtype=np.int64) for c in range(nc)}
    local = np.concatenate([np.arange(k, dtype=np.int64) for k in counts])
    return CandidatePool(
        boxes[rows, classes + 1].detach(),
        current_scores[rows, classes + 1],
        classes,
        class_indices,
        local,
        dict(enumerate(counts)),
        rows,
        behavior_scores[rows, classes + 1].detach(),
    )


def native_probabilities_for_observations(raw, observations, nc):
    """Exact Bernoulli logit of a native multiclass softmax probability.

    z_c - logsumexp(z_other) includes the background competitor and avoids
    clamping saturated probabilities or introducing independent sigmoid heads.
    """
    all_logits = torch.cat(raw, 0)
    offsets = torch.tensor([0] + [len(x) for x in raw[:-1]], device=all_logits.device).cumsum(0)
    rows = offsets[observations.image_ids] + observations.raw_rows
    selected = all_logits[rows]
    labels = observations.classes + 1
    if selected.shape[1] != nc + 1:
        raise ValueError("Classification output must include background")
    chosen = selected.gather(1, labels[:, None]).squeeze(1)
    mask = torch.arange(nc + 1, device=selected.device)[None] == labels[:, None]
    logits = chosen - torch.logsumexp(selected.masked_fill(mask, -float("inf")), 1)
    return logits.sigmoid(), logits


def raw_from_features(features, head, behavior=None):
    if behavior is None:
        return [head(f) for f in features]
    values = [F.linear(f, behavior["weight"], behavior["bias"]) for f in features]
    return [head.project_logits(v) for v in values] if hasattr(head, "project_logits") else values


def snapshot_behavior(head):
    return {k: v.detach().clone() for k, v in head.state_dict().items()}


def empty_observations(device):
    i = torch.empty(0, device=device, dtype=torch.long)
    b = torch.empty(0, device=device, dtype=torch.bool)
    return PathObservations(i, i.clone(), i.clone(), b, i.clone(), b.clone())


def path_labels(boxes, classes, sample, threshold):
    """Preserve experiment's IoU-ordered one-to-one labels; ignore difficult GT.

    Detection AP is evaluated separately with VOC's score-ordered matcher.
    """
    gt = sample.boxes.to(boxes.device)
    gc = sample.classes.to(boxes.device)
    difficult = sample.difficult.to(boxes.device)
    valid = torch.ones(len(boxes), device=boxes.device, dtype=torch.bool)
    if len(boxes) and bool(difficult.any()):
        overlaps = box_iou_xyxy(boxes, gt).masked_fill(classes[:, None] != gc[None], -1.0)
        values, indices = overlaps.max(1)
        valid = ~((values >= threshold) & difficult[indices])
    labels = torch.zeros_like(valid)
    labels[valid] = match_tp_flags(boxes[valid], classes[valid], gt[~difficult], gc[~difficult], threshold)
    if getattr(sample, "crowd_boxes", None) is not None and len(sample.crowd_boxes) and len(boxes):
        crowd = sample.crowd_boxes.to(boxes.device)
        cc = sample.crowd_classes.to(boxes.device)
        lo = torch.maximum(boxes[:, None, :2], crowd[None, :, :2])
        hi = torch.minimum(boxes[:, None, 2:], crowd[None, :, 2:])
        inter = (hi - lo).clamp_min(0).prod(2)
        area = (boxes[:, 2:] - boxes[:, :2]).clamp_min(0).prod(1).clamp_min(1e-9)
        overlap = (inter / area[:, None] >= threshold) & (classes[:, None] == cc[None])
        valid &= labels | ~overlap.any(1)
    return labels, valid


@torch.no_grad()
def collect_path_observations(pools, samples, nc, opt, temperatures):
    fields = [[] for _ in range(6)]
    stats = dict(
        pool=0,
        paths=0,
        random_paths=0,
        changed_paths=0,
        stopped_paths=0,
        novel_tp=0,
        greedy_tp=0,
        greedy_fn=0,
        random_tp=0,
        random_fn=0,
        jaccard_sum=0.0,
        emitted=0,
    )
    for b, (pool, sample) in enumerate(zip(pools, samples)):
        suppressions = build_class_suppression(pool, opt.nms_iou)
        greedy = greedy_pool_path(pool, suppressions, opt.conf_thres, opt.max_det)
        greedy_set = set(greedy)
        paths = [(greedy, False, False)]
        for _ in range(opt.rollouts):
            chosen, stopped = sample_pl_nms(
                pool,
                suppressions,
                random.choice(temperatures),
                opt.conf_thres,
                opt.exploration_eps,
                opt.max_det,
            )
            paths.append((chosen, True, stopped))
        stats["pool"] += len(pool.scores)
        for chosen, is_random, stopped in paths:
            ids = torch.as_tensor(chosen, device=pool.boxes.device, dtype=torch.long)
            labels, valid = path_labels(pool.boxes[ids], pool.classes[ids], sample, opt.match_iou)
            tp, fn = int(labels.sum()), int((~sample.difficult).sum()) - int(labels.sum())
            stats["paths"] += 1
            stats["emitted"] += len(chosen)
            if is_random:
                selected, union = set(chosen), set(chosen) | greedy_set
                stats["random_paths"] += 1
                stats["changed_paths"] += int(selected != greedy_set)
                stats["stopped_paths"] += int(stopped)
                stats["jaccard_sum"] += len(selected & greedy_set) / len(union) if union else 1.0
                stats["novel_tp"] += sum(int(i) not in greedy_set for i in ids[labels].cpu().tolist())
                stats["random_tp"] += tp
                stats["random_fn"] += fn
            else:
                stats["greedy_tp"] += tp
                stats["greedy_fn"] += fn
            ids, labels = ids[valid], labels[valid]
            if len(ids):
                values = (
                    torch.full_like(ids, b),
                    pool.raw_indices[ids],
                    pool.classes[ids],
                    labels,
                    (pool.behavior_scores[ids] * opt.ece_bins).long().clamp(0, opt.ece_bins - 1),
                    torch.full_like(labels, is_random),
                )
                for target, value in zip(fields, values):
                    target.append(value.detach())
    observations = (
        PathObservations(*(torch.cat(v) for v in fields))
        if fields[0]
        else empty_observations(pools[0].boxes.device)
    )
    return observations, stats


@torch.no_grad()
def native_observations(detections, samples, device, opt):
    fields = [[] for _ in range(6)]
    for b, (det, sample) in enumerate(zip(detections, samples)):
        boxes = torch.as_tensor(det["boxes"], device=device)
        classes = torch.as_tensor(det["classes"], device=device, dtype=torch.long)
        labels, valid = path_labels(boxes, classes, sample, opt.match_iou)
        rows = torch.as_tensor(det["rows"], device=device, dtype=torch.long)[valid]
        scores = torch.as_tensor(det["scores"], device=device)[valid]
        values = (
            torch.full_like(rows, b),
            rows,
            classes[valid],
            labels[valid],
            (scores * opt.ece_bins).long().clamp(0, opt.ece_bins - 1),
            torch.zeros_like(labels[valid]),
        )
        for target, value in zip(fields, values):
            target.append(value)
    return (
        PathObservations(*(torch.cat(v).detach() for v in fields))
        if fields[0]
        else empty_observations(device)
    )


def fixed_cohort_entry(det, sample, opt):
    """Freeze baseline native identities and IoU-first labels, not just a count."""
    labels, valid = path_labels(
        torch.from_numpy(det["boxes"]), torch.from_numpy(det["classes"]), sample, opt.match_iou
    )
    valid = valid.numpy()
    return dict(
        rows=det["rows"][valid].copy(),
        classes=det["classes"][valid].copy(),
        boxes=det["boxes"][valid].copy(),
        labels=labels.numpy()[valid].copy(),
        reference_scores=det["scores"][valid].copy(),
        shape=np.asarray(sample.shape),
    )


def check_fixed_identity(entry, boxes, sample):
    if tuple(entry["shape"]) != sample.shape:
        raise RuntimeError("Fixed cohort image shape changed: " + str(sample.path))
    rows = torch.as_tensor(entry["rows"], dtype=torch.long, device=boxes.device)
    classes = torch.as_tensor(entry["classes"], dtype=torch.long, device=boxes.device)
    if len(rows) and (int(rows.max()) >= len(boxes) or int(rows.min()) < 0):
        raise RuntimeError("Fixed RoI identity is no longer present: " + str(sample.path))
    expected = torch.as_tensor(entry["boxes"], device=boxes.device)
    if not torch.allclose(boxes[rows, classes + 1], expected, atol=1e-4, rtol=2e-5):
        raise RuntimeError("Fixed RoI geometry changed: " + str(sample.path))


@torch.no_grad()
def capture_training_cohort(bridge, dataset, opt):
    cohort = {}
    for i in tqdm(range(len(dataset)), desc="Capture baseline training frames", leave=False):
        sample = dataset[i]
        extracted = bridge.extract(sample.path)
        det = bridge.detections(extracted["boxes"], extracted["scores"], opt, shape=sample.shape)
        cohort[str(sample.path)] = fixed_cohort_entry(det, sample, opt)
    bridge.assert_frozen()
    return cohort


@torch.no_grad()
def ensure_lazy_training_frames(cohort, samples, boxes, reference_probabilities, bridge, opt):
    """Use the frozen reference head, never the current head, for cache misses."""
    for sample, geometry, probability in zip(samples, boxes, reference_probabilities):
        key = str(sample.path)
        if key not in cohort:
            det = bridge.detections(
                geometry.detach().cpu().numpy(), probability.detach().cpu().numpy(), opt, shape=sample.shape
            )
            cohort[key] = fixed_cohort_entry(det, sample, opt)


def reuse_baseline_reference(source, head, bridge, val_set, names, opt):
    """Validate a previous no-update baseline instead of repeating 5000 images."""
    source = Path(source).resolve()
    old = json.loads((source / "config.json").read_text())
    for key in (
        "architecture",
        "weight_names",
        "preprocessing",
        "imgsz",
        "max_size",
        "conf_thres",
        "nms_iou",
        "max_det",
        "val_max_det",
        "match_iou",
        "ece_bins",
        "ap_mode",
        "data",
        "selection_metrics",
    ):
        if old.get(key) != getattr(opt, key):
            raise ValueError("Cannot reuse baseline: changed " + key)
    if Path(old["weights"]).resolve() != Path(opt.weights).resolve():
        raise ValueError("Cannot reuse baseline from another source checkpoint")
    cfg_mtime = (source / "config.json").stat().st_mtime
    if Path(opt.weights).stat().st_mtime > cfg_mtime:
        raise ValueError("Baseline weights changed after original evaluation")
    signature_path = source / "validation_reference.json"
    if signature_path.is_file():
        expected = dict(
            dataset=dataset_signature(val_set), source_checkpoint=bridge.meta["checkpoint_sha256"]
        )
        if json.loads(signature_path.read_text()) != expected:
            raise ValueError("Baseline validation annotations, coordinate convention or checkpoint differ")
    else:
        raise ValueError("Baseline reuse requires validation_reference.json from this release")
    cohort = load_entries(source / "fixed_validation_cohort.npz")
    if set(cohort) != set(map(str, val_set.paths)):
        raise ValueError("Baseline validation image membership differs")
    tracks = json.loads((source / "validation/epoch000.json").read_text())
    for values in tracks.values():
        values["per_class"] = {int(c): m for c, m in values["per_class"].items()}
    primary = tracks[opt.selection_metrics]
    if (
        sum(len(v["labels"]) for v in cohort.values()) != primary["metrics"]["n"]
        or sum(int(v["labels"].sum()) for v in cohort.values()) != primary["metrics"]["tp"]
    ):
        raise ValueError("Baseline cache counts do not match stored evaluation")
    bridge.set_head(head)
    # Verify actual current reference predictions, geometry and labels on samples.
    for index in sorted({0, len(val_set) // 2, len(val_set) - 1}):
        sample = val_set[index]
        out = bridge.extract(sample.path)
        det = bridge.detections(out["boxes"], out["scores"], opt, shape=sample.shape)
        current = fixed_cohort_entry(det, sample, opt)
        previous = cohort[str(sample.path)]
        for key in ("rows", "classes", "labels", "shape"):
            np.testing.assert_array_equal(current[key], previous[key])
        for key in ("boxes", "reference_scores"):
            np.testing.assert_allclose(current[key], previous[key], atol=1e-4, rtol=3e-5)
    per_class = primary["per_class"]
    fixed_classes = (
        [c for c, m in per_class.items() if m["n"]],
        [c for c, m in per_class.items() if m["tp"] and m["fp"]],
    )
    metrics = dict(primary["metrics"])
    for name, values in tracks.items():
        metrics.update({name + "_" + k: v for k, v in values["metrics"].items()})
    bridge.assert_frozen()
    return metrics, per_class, fixed_classes, cohort, tracks


def save_fixed_cohort(path, cohort):
    entries = list(cohort.values())
    offsets = np.r_[0, np.cumsum([len(e["rows"]) for e in entries])]
    arrays = {
        key: np.concatenate([e[key] for e in entries])
        for key in ("rows", "classes", "boxes", "labels", "reference_scores")
    }
    np.savez_compressed(
        path,
        paths=np.asarray(list(cohort)),
        offsets=offsets,
        shapes=np.stack([e["shape"] for e in entries]),
        **arrays,
    )
    return dict(
        images=len(entries),
        observations=len(arrays["labels"]),
        tp=int(arrays["labels"].sum()),
        fp=int((~arrays["labels"]).sum()),
    )


def fixed_greedy_observations(cohort, samples, boxes, device, opt):
    fields = [[] for _ in range(6)]
    for b, (sample, geometry) in enumerate(zip(samples, boxes)):
        entry = cohort[str(sample.path)]
        check_fixed_identity(entry, geometry, sample)
        rows = torch.as_tensor(entry["rows"], device=device, dtype=torch.long)
        labels = torch.as_tensor(entry["labels"], device=device, dtype=torch.bool)
        values = (
            torch.full_like(rows, b),
            rows,
            torch.as_tensor(entry["classes"], device=device, dtype=torch.long),
            labels,
            (torch.as_tensor(entry["reference_scores"], device=device) * opt.ece_bins)
            .long()
            .clamp(0, opt.ece_bins - 1),
            torch.zeros_like(labels),
        )
        for target, value in zip(fields, values):
            target.append(value.detach())
    return PathObservations(*(torch.cat(v) for v in fields)) if fields[0] else empty_observations(device)


def checked_optimizer_step(optimizer, parameters, features, head, observations, nc, before_proper, opt):
    old = [p.detach().clone() for p in parameters]
    old_state = deepcopy(optimizer.state_dict())
    accepted = False
    try:
        optimizer.step()
        delta = [p.detach().clone() - q for p, q in zip(parameters, old)]
        with torch.no_grad():
            for attempt in range(opt.step_backtracks + 1):
                scale = 0.5**attempt
                for p, q, change in zip(parameters, old, delta):
                    p.copy_(q + scale * change)
                raw = raw_from_features(features, head)
                prob, logits = native_probabilities_for_observations(raw, observations, nc)
                result = objective_on_observations(prob, logits, observations, nc, opt, len(features))
                if bool(torch.isfinite(result[1])) and float(result[1]) <= before_proper + opt.step_check_tol:
                    accepted = True
                    return True, scale
        return False, 0.0
    finally:
        if not accepted:
            with torch.no_grad():
                for p, q in zip(parameters, old):
                    p.copy_(q)
            optimizer.load_state_dict(old_state)


def make_head(bridge, device):
    outputs, features = bridge.weight.shape
    if hasattr(bridge, "model_label_ids"):
        head = NativeClassifier(features, outputs, bridge.model_label_ids).to(device)
    else:
        head = torch.nn.Linear(features, outputs).to(device)
    with torch.no_grad():
        head.weight.copy_(torch.as_tensor(bridge.weight, device=device))
        head.bias.copy_(torch.as_tensor(bridge.bias, device=device))
    return head


@torch.no_grad()
def check_head_parity(head, feature, extracted):
    """Reject incorrect feature taps/classifier mappings before optimization."""
    values = head(feature)
    if isinstance(extracted["logits"], torch.Tensor):
        if not torch.allclose(values, extracted["logits"], atol=3e-4, rtol=3e-4):
            raise RuntimeError("Classifier logits disagree with the native detector")
        if not torch.allclose(values.softmax(1), extracted["scores"], atol=3e-5, rtol=3e-4):
            raise RuntimeError("Classifier softmax disagrees with the native detector")
        return
    logits = values.cpu().numpy()
    probabilities = torch.softmax(values, 1).cpu().numpy()
    if not np.allclose(logits, extracted["logits"], atol=3e-4, rtol=3e-4):
        raise RuntimeError(
            "Classifier logits disagree with the native detector: check RoI features and weight mapping"
        )
    if not np.allclose(probabilities, extracted["scores"], atol=3e-5, rtol=3e-4):
        raise RuntimeError("Classifier softmax disagrees with the native detector")


@torch.no_grad()
def summarize_probability_points(points, nc, opt, fixed_classes=None):
    classes = np.concatenate([v[0] for v in points]) if points else np.empty(0, dtype=np.int64)
    labels = np.concatenate([v[1] for v in points]) if points else np.empty(0, dtype=bool)
    scores = np.concatenate([v[2] for v in points]) if points else np.empty(0, dtype=np.float64)
    overall = binary_metrics(scores, labels, opt.ece_bins)
    per_class = {
        c: binary_metrics(scores[classes == c], labels[classes == c], bins=opt.ece_bins) for c in range(nc)
    }
    if fixed_classes is None:
        fixed_classes = (
            [c for c in per_class if per_class[c]["n"]],
            [c for c in per_class if per_class[c]["tp"] and per_class[c]["fp"]],
        )
    overall.update(fixed_class_metrics(per_class, *fixed_classes))
    overall["max_class_ece"] = max(m["ece"] for m in per_class.values())
    overall["min_class_ece"] = min(m["ece"] for m in per_class.values())
    overall["n_classes_with_predictions"] = sum(m["n"] > 0 for m in per_class.values())
    overall["n_classes_with_both_tp_fp"] = sum(m["tp"] > 0 and m["fp"] > 0 for m in per_class.values())
    return overall, per_class, fixed_classes


def evaluate_model(
    head,
    bridge,
    dataset,
    device,
    names,
    opt,
    fixed_classes=None,
    fixed_cohort=None,
    capture_fixed=False,
    tracks=None,
    detection_evaluator=None,
):
    evaluation_started = time.perf_counter()
    bridge.set_head(head)
    nc = len(names)
    samples, detections, native_points, fixed_points = [], [], [], []
    prepared = prepared_outputs(dataset, range(len(dataset)), bridge, getattr(opt, "prefetch_workers", 0))
    for i, (sample, extracted) in enumerate(
        tqdm(prepared, total=len(dataset), desc="Native validation", leave=False, mininterval=1.0)
    ):
        interval = getattr(opt, "head_parity_interval", 1)
        if i % interval == 0 or i == len(dataset) - 1:
            feature = torch.as_tensor(extracted["features"], device=device)
            check_head_parity(head, feature, extracted)
        extracted = {
            key: (value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else value)
            for key, value in extracted.items()
            if key != "features"
        }
        det = bridge.detections(extracted["boxes"], extracted["scores"], opt, shape=sample.shape)
        flags, valid = path_labels(
            torch.from_numpy(det["boxes"]), torch.from_numpy(det["classes"]), sample, opt.match_iou
        )
        valid, flags = valid.numpy(), flags.numpy()
        native_points.append((det["classes"][valid], flags[valid], det["scores"][valid]))
        if fixed_cohort is not None:
            if capture_fixed:
                fixed_cohort[str(sample.path)] = fixed_cohort_entry(det, sample, opt)
            entry = fixed_cohort[str(sample.path)]
            check_fixed_identity(entry, torch.from_numpy(extracted["boxes"]), sample)
            fixed_scores = extracted["scores"][entry["rows"], entry["classes"] + 1]
            fixed_points.append((entry["classes"], entry["labels"], fixed_scores))
        samples.append(sample)
        detections.append(det)
    inference_finished = time.perf_counter()
    native, native_class, fixed_classes = summarize_probability_points(native_points, nc, opt, fixed_classes)
    native_summary_finished = time.perf_counter()
    evaluator = detection_evaluator or detection_metrics
    detection = evaluator(samples, detections, nc, opt.ap_mode)
    detection_finished = time.perf_counter()
    native.update(detection)
    all_tracks = dict(
        native=dict(
            metrics=native, per_class={c: dict(m, class_name=names[c]) for c, m in native_class.items()}
        )
    )
    if fixed_cohort is not None:
        fixed, fixed_class, _ = summarize_probability_points(fixed_points, nc, opt, fixed_classes)
        fixed.update(detection)
        all_tracks["fixed"] = dict(
            metrics=fixed, per_class={c: dict(m, class_name=names[c]) for c, m in fixed_class.items()}
        )
    scope = getattr(opt, "selection_metrics", "native")
    if scope not in all_tracks:
        raise RuntimeError("Requested probability metric cohort is unavailable: " + scope)
    overall = dict(all_tracks[scope]["metrics"])
    per_class = all_tracks[scope]["per_class"]
    if fixed_cohort is not None:
        for track, values in all_tracks.items():
            overall.update({track + "_" + k: v for k, v in values["metrics"].items()})
    if tracks is not None:
        tracks.update(all_tracks)
    summary_seconds = (native_summary_finished - inference_finished) + (
        time.perf_counter() - detection_finished
    )
    print(
        "Evaluation timing: {} images; inference/matching {:.1f}s; probability metrics {:.1f}s; detection AP {:.1f}s.".format(
            len(dataset),
            inference_finished - evaluation_started,
            summary_seconds,
            detection_finished - native_summary_finished,
        ),
        flush=True,
    )
    bridge.assert_frozen()
    return overall, per_class, fixed_classes


def save_checkpoint(
    path, head, optimizer, epoch, opt, metrics, baseline, behavior, names, bridge, scheduler=None
):
    payload = dict(
        format="stage1-torchvision-classifier-v1",
        epoch=int(epoch),
        cls_state_dict={k: v.detach().cpu().clone() for k, v in head.state_dict().items()},
        optimizer=optimizer.state_dict(),
        opt=vars(opt).copy(),
        names=list(names),
        metrics=metrics,
        baseline_metrics=baseline,
        behavior_state_dict={k: v.detach().cpu() for k, v in behavior.items()},
        detector=dict(weights=str(Path(opt.weights).resolve()), **bridge.meta),
        date=datetime.now().isoformat(),
        rng_state=capture_rng(),
        note="Classifier experiment checkpoint; use exported *_detector.pt for torchvision inference. Epoch-boundary resume uses a new directory.",
    )
    if scheduler is not None:
        payload["scheduler_state"] = scheduler.state_dict()
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    try:
        torch.save(payload, temporary)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def log_classwise(save_dir, epoch, per_class, filename="epoch_classwise_metrics.csv"):
    for c, m in per_class.items():
        append_csv(
            save_dir / filename,
            dict(
                epoch=epoch,
                class_id=c,
                class_name=m["class_name"],
                n_detections=m["n"],
                n_TP=m["tp"],
                n_FP=m["fp"],
                ECE=m["ece"],
                Brier=m["brier"],
                NLL=m["nll"],
                signed_bias=m["bias"],
                TP_FP_AUROC=m["auroc"],
                TP_FP_AP=m["ap"],
                mean_conf_TP=m["mean_tp"],
                mean_conf_FP=m["mean_fp"],
                TP_minus_FP_conf=m["gap"],
                hist_overlap=m["hist_overlap"],
            ),
        )


def export_selected(bridge, head, weights_dir, opt):
    if opt.no_export:
        return
    bridge.export(head, weights_dir / "last_detector.pt")
    state = snapshot_behavior(head)
    try:
        load_options = (
            {"weights_only": True} if "weights_only" in inspect.signature(torch.load).parameters else {}
        )
        best = torch.load(weights_dir / "best.pt", map_location="cpu", **load_options)
        head.load_state_dict(best["cls_state_dict"])
        bridge.export(head, weights_dir / "best_detector.pt")
    finally:
        head.load_state_dict(state)
        bridge.set_head(head)


def log_validation_tracks(save_dir, epoch, tracks):
    directory = save_dir / "validation"
    directory.mkdir(exist_ok=True)
    (directory / "epoch{:03d}.json".format(epoch)).write_text(json.dumps(tracks, indent=2))
    for name, values in tracks.items():
        log_classwise(save_dir, epoch, values["per_class"], "epoch_" + name + "_classwise_metrics.csv")


def train(opt, bridge_factory=None, *, datasets=None, detection_evaluator=None, export_each_epoch=True):
    seed_everything(opt.seed)
    train_set, val_set, names = load_datasets(opt.data) if datasets is None else datasets
    nc = len(names)
    device = torch.device("cpu" if opt.device == "cpu" else "cuda:" + opt.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; use --device cpu or fix the NVIDIA driver")
    save_dir = Path(opt.project) / opt.name
    if save_dir.exists() and (not opt.exist_ok or any(save_dir.iterdir())):
        raise FileExistsError("Choose an empty new run directory, including when resuming: " + str(save_dir))
    temperatures = parse_float_list(opt.temperatures, "--temperatures")
    if bridge_factory is None or getattr(opt, "forward_devices", ""):
        if getattr(opt, "forward_devices", "") and bridge_factory in (None, TorchvisionBridge):
            bridge_factory = ParallelFrozenBridge
        elif bridge_factory is None:
            bridge_factory = TorchvisionBridge
    with bridge_factory(opt) as bridge, ExitStack() as cache_cleanup:
        if getattr(bridge, "num_foreground_classes", len(bridge.bias) - 1) != nc:
            raise ValueError(
                "Detector classifier has {} foreground classes; dataset has {}. "
                "Use a detector trained for the same classes/order.".format(len(bridge.bias) - 1, nc)
            )
        if bridge.meta.get("names", names) != names:
            raise ValueError("Detector and dataset class names/order differ")
        head = make_head(bridge, device)
        reference = deepcopy(head).requires_grad_(False)
        optimizer = torch.optim.AdamW(head.parameters(), lr=opt.lr, weight_decay=0.0)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, opt.schedule_epochs, eta_min=opt.lr * 0.1
        )
        behavior = snapshot_behavior(head)
        validation_cohort = (
            {} if opt.greedy_supervision == "fixed" or opt.selection_metrics == "fixed" else None
        )
        tracks = {}
        if opt.reuse_baseline_run:
            baseline, per_class, fixed_classes, validation_cohort, tracks = reuse_baseline_reference(
                opt.reuse_baseline_run, head, bridge, val_set, names, opt
            )
            print("Reused verified baseline and validation frames: " + opt.reuse_baseline_run, flush=True)
        else:
            baseline, per_class, fixed_classes = evaluate_model(
                head,
                bridge,
                val_set,
                device,
                names,
                opt,
                fixed_cohort=validation_cohort,
                capture_fixed=validation_cohort is not None,
                tracks=tracks,
                detection_evaluator=detection_evaluator,
            )
        if hasattr(opt, "expected_baseline_map50"):
            for key in ("map50", "map5095"):
                expected = getattr(opt, "expected_baseline_" + key)
                if not math.isclose(baseline[key], expected, rel_tol=0.0, abs_tol=5e-4):
                    raise RuntimeError(
                        "Initial {} differs from recorded base detector: {} vs {}".format(
                            key, baseline[key], expected
                        )
                    )
            print(
                f"Initial test AP: mAP50={baseline['map50']:.6f}, mAP50:95={baseline['map5095']:.6f}",
                flush=True,
            )
        if not baseline["class_coverage_valid"]:
            raise RuntimeError(
                "Baseline needs both TP and FP observations; check weights, class order and validation data"
            )
        weights_dir = save_dir / "weights"
        weights_dir.mkdir(parents=True)
        (save_dir / "config.json").write_text(json.dumps(vars(opt), indent=2))
        atomic_json(
            save_dir / "validation_reference.json",
            dict(dataset=dataset_signature(val_set), source_checkpoint=bridge.meta["checkpoint_sha256"]),
        )
        if opt.reuse_baseline_run:
            atomic_json(
                save_dir / "baseline_reuse.json",
                dict(
                    source=opt.reuse_baseline_run,
                    source_checkpoint=bridge.meta["checkpoint_sha256"],
                    sample_predictions_checked=3,
                    complete_validation_membership_checked=True,
                    optimizer_steps=0,
                ),
            )
        log_validation_tracks(save_dir, 0, tracks)
        cohort_info = {}
        if validation_cohort is not None:
            cohort_info["validation"] = save_fixed_cohort(
                save_dir / "fixed_validation_cohort.npz", validation_cohort
            )
        training_cohort = None
        if opt.greedy_supervision == "fixed":
            bridge.set_head(reference)
            if opt.greedy_cache_mode == "lazy":
                signature = training_signature(train_set, bridge, opt)
                training_cohort = FrameCache(
                    Path(opt.project) / "greedy_frame_cache",
                    signature,
                    flush_images=opt.greedy_cache_flush_images,
                )
                cache_cleanup.callback(training_cohort.close)
                cohort_info["training"] = training_cohort.summary()
                print(
                    "Lazy greedy frames: {} cached images; no full training prepass.".format(
                        len(training_cohort)
                    ),
                    flush=True,
                )
            else:
                training_cohort = capture_training_cohort(bridge, train_set, opt)
                cohort_info["training"] = save_fixed_cohort(
                    save_dir / "fixed_training_cohort.npz", training_cohort
                )
        (save_dir / "cohort_info.json").write_text(
            json.dumps(
                dict(
                    cohort_info,
                    source_checkpoint=bridge.meta["checkpoint_sha256"],
                    greedy_supervision=opt.greedy_supervision,
                    selection_probability_metrics=opt.selection_metrics,
                    detection_metrics="native output",
                ),
                indent=2,
            )
        )
        (save_dir / "train_data.json").write_text(
            json.dumps(
                dict(
                    n_train_images=len(train_set),
                    batch_size=opt.batch_size,
                    guard_images=0,
                    fixed_candidate_validation=validation_cohort is not None,
                    greedy_supervision=opt.greedy_supervision,
                    cohorts=cohort_info,
                    max_batches=opt.max_batches,
                    images=[str(p) for p in train_set.paths],
                ),
                indent=2,
            )
        )
        (save_dir / "baseline.json").write_text(
            json.dumps(
                dict(
                    metrics=baseline,
                    per_class=per_class,
                    fixed_classes=fixed_classes,
                    ap_mode=opt.ap_mode,
                    tracks=tracks,
                    probability_metrics_scope=opt.selection_metrics,
                    map5095_definition=(
                        (
                            "AI-TOD AP/AR parameters via pycocotools; maxDets=[1,100,1500]"
                            if getattr(val_set, "evaluation_profile", "coco") == "aitod_v1"
                            else "Official pycocotools COCO AP"
                        )
                        if opt.ap_mode == "coco"
                        else "VOC matching/AP averaged over IoU .50:.05:.95; not COCO AP"
                    ),
                ),
                indent=2,
            )
        )
        save_checkpoint(
            weights_dir / "epoch000.pt",
            head,
            optimizer,
            0,
            opt,
            baseline,
            baseline,
            behavior,
            names,
            bridge,
            scheduler,
        )
        records = {0: baseline}
        selection = checkpoint_selection(records, baseline, opt)
        write_checkpoint_aliases(weights_dir, selection)
        log_classwise(save_dir, 0, per_class)
        start_epoch = 0
        if getattr(opt, "resume_run", None):
            if not isinstance(training_cohort, FrameCache):
                raise ValueError("Resume requires the original lazy fixed-frame cache")
            start_epoch, records, behavior, recovery = resume_stage1(
                opt.resume_run, save_dir, opt, bridge, head, optimizer, scheduler, train_set, training_cohort
            )
            selection = checkpoint_selection(records, baseline, opt)
            write_checkpoint_aliases(weights_dir, selection)
            print("RESUMED_STAGE1 " + json.dumps(recovery), flush=True)
        print(
            "Full training set: {} images. Only the final classifier, including background, is optimized.".format(
                len(train_set)
            )
        )
        print(
            "Native score: softmax(class); branch weights {:.2f}/{:.2f}; no held-out training guard.".format(
                1 - opt.random_weight, opt.random_weight
            )
        )
        print(
            "Detection AP: {}.".format(
                (
                    "AI-TOD AP/AR with maxDets=[1,100,1500]"
                    if getattr(val_set, "evaluation_profile", "coco") == "aitod_v1"
                    else "official pycocotools COCO AP"
                )
                if opt.ap_mode == "coco"
                else opt.ap_mode + " VOC matching at IoU .50:.05:.95"
            )
        )
        print(
            "Greedy supervision: {}; checkpoint probability metrics: {}; keep all epochs: {}.".format(
                opt.greedy_supervision, opt.selection_metrics, opt.save_all_epochs
            )
        )
        start = time.time()
        for epoch in range(start_epoch, opt.epochs):
            epoch_started = time.time()
            if epoch == 0 or (opt.behavior_refresh > 0 and epoch % opt.behavior_refresh == 0):
                behavior = snapshot_behavior(head)
            order = list(range(len(train_set)))
            random.shuffle(order)
            prepared = iter(prepared_outputs(train_set, order, bridge, getattr(opt, "prefetch_workers", 0)))
            totals, scales, seen, unique = {}, [], 0, set()
            steps, rejected, empty = 0, 0, 0
            branch_counts = dict(greedy_n=0, greedy_tp=0, greedy_fp=0, random_n=0, random_tp=0, random_fp=0)
            loader = tqdm(
                range(0, len(order), opt.batch_size),
                desc="Probability epoch {}/{}".format(epoch + 1, opt.epochs),
                mininterval=1.0,
            )
            for batch_i, offset in enumerate(loader):
                if opt.max_batches and batch_i >= opt.max_batches:
                    break
                batch = [next(prepared) for _ in order[offset : offset + opt.batch_size]]
                samples = [item[0] for item in batch]
                features, boxes = [], []
                for sample, extracted in batch:
                    if tuple(extracted["shape"]) != sample.shape:
                        raise ValueError("Image changed during loading: " + str(sample.path))
                    features.append(torch.as_tensor(extracted["features"], device=device).detach())
                    boxes.append(torch.as_tensor(extracted["boxes"], device=device).detach())
                seen += len(samples)
                unique.update(str(s.path) for s in samples)
                optimizer.zero_grad(set_to_none=True)
                with torch.no_grad():
                    ref = [reference(f).softmax(1) for f in features]
                    beh = [x.softmax(1) for x in raw_from_features(features, head, behavior)]
                if isinstance(training_cohort, FrameCache):
                    ensure_lazy_training_frames(training_cohort, samples, boxes, ref, bridge, opt)
                raw = raw_from_features(features, head)
                probs = [x.softmax(1) for x in raw]
                pools = [
                    build_reference_support(b, r, p, h, nc, opt.support_max_det_per_class)
                    for b, r, p, h in zip(boxes, ref, probs, beh)
                ]
                if any(len(p.scores) > opt.max_nms for p in pools):
                    raise RuntimeError("Reference support exceeds --max-nms; increase the explicit cap")
                observations, stats = collect_path_observations(pools, samples, nc, opt, temperatures)
                if training_cohort is not None:
                    greedy = fixed_greedy_observations(training_cohort, samples, boxes, device, opt)
                else:
                    dets = [
                        bridge.detections(b.cpu().numpy(), p.detach().cpu().numpy(), opt, shape=s.shape)
                        for b, p, s in zip(boxes, probs, samples)
                    ]
                    greedy = native_observations(dets, samples, device, opt)
                sampled = subset_observations(observations, observations.random_context)
                for name, branch in [("greedy", greedy), ("random", sampled)]:
                    branch_counts[name + "_n"] += len(branch.labels)
                    branch_counts[name + "_tp"] += int(branch.labels.sum())
                    branch_counts[name + "_fp"] += int((~branch.labels).sum())
                observations = concatenate_observations(greedy, sampled)
                for key, value in stats.items():
                    totals[key] = totals.get(key, 0.0) + value
                if not len(observations.labels):
                    empty += 1
                    continue
                p, logits = native_probabilities_for_observations(raw, observations, nc)
                proper, brier, greedy_nll, random_nll, errors = observation_losses(
                    p, logits, observations, nc, opt.random_weight, return_errors=True
                )
                loss, nll = proper, proper
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Non-finite probability loss")
                diagnostics = observation_context_diagnostics(
                    observations, p.detach(), logits.detach(), nc, errors=errors.detach()
                )
                for name, value in diagnostics.items():
                    if math.isfinite(value):
                        totals["diag_" + name] = totals.get("diag_" + name, 0.0) + value
                        totals["diag_count_" + name] = totals.get("diag_count_" + name, 0) + 1
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(head.parameters(), opt.grad_clip)
                if not bool(torch.isfinite(norm)):
                    raise FloatingPointError("Non-finite classification gradient")
                accepted, scale = checked_optimizer_step(
                    optimizer,
                    list(head.parameters()),
                    features,
                    head,
                    observations,
                    nc,
                    float(proper.detach()),
                    opt,
                )
                steps += int(accepted)
                rejected += int(not accepted)
                if batch_i == 0 or (batch_i + 1) % 100 == 0:
                    (save_dir / "training_status.json").write_text(
                        json.dumps(
                            dict(
                                state="training",
                                epoch=epoch + 1,
                                images_seen=seen,
                                accepted_steps=steps,
                                rejected_steps=rejected,
                                loss=float(loss.detach()),
                                greedy_cached_images=(
                                    len(training_cohort) if training_cohort is not None else 0
                                ),
                                greedy_cache_mode=opt.greedy_cache_mode,
                                train_elapsed_seconds=time.time() - epoch_started,
                                images_per_second=seen / max(time.time() - epoch_started, 1e-9),
                                performance_revision=getattr(opt, "performance_revision", "unknown"),
                                **branch_counts,
                            ),
                            indent=2,
                        )
                    )
                scales.append(scale)
                for key, value in dict(
                    loss=loss,
                    path_NLL=nll,
                    path_Brier=brier,
                    greedy_NLL=greedy_nll,
                    random_candidate_NLL=random_nll,
                ).items():
                    totals[key] = totals.get(key, 0.0) + float(value.detach())
                loader.set_postfix(
                    loss="{:.5f}".format(float(loss.detach())),
                    accepted=steps,
                    rejected=rejected,
                    refresh=False,
                )
            prepared.close()
            if not opt.max_batches and (seen != len(train_set) or len(unique) != len(train_set)):
                raise RuntimeError("Training loader did not visit the full dataset")
            if training_cohort is not None and not opt.max_batches:
                if isinstance(training_cohort, FrameCache):
                    training_cohort.flush()
                    if len(training_cohort) != len(train_set):
                        raise RuntimeError("Incomplete lazy training frame coverage")
                    cohort_info["training"] = training_cohort.summary()
                    atomic_json(
                        save_dir / "cohort_info.json",
                        dict(
                            cohort_info,
                            source_checkpoint=bridge.meta["checkpoint_sha256"],
                            greedy_supervision=opt.greedy_supervision,
                            selection_probability_metrics=opt.selection_metrics,
                            detection_metrics="native output",
                        ),
                    )
                for key in ("n", "tp", "fp"):
                    expected = cohort_info["training"]["observations" if key == "n" else key]
                    if branch_counts["greedy_" + key] != expected:
                        raise RuntimeError("Fixed greedy {} count changed during training".format(key))
            if not scales:
                raise RuntimeError("No emitted training observations; inspect checkpoint/data/thresholds")
            bridge.assert_frozen()
            if steps:
                scheduler.step()
            tracks = {}
            metrics, per_class, _ = evaluate_model(
                head,
                bridge,
                val_set,
                device,
                names,
                opt,
                fixed_classes,
                fixed_cohort=validation_cohort,
                tracks=tracks,
                detection_evaluator=detection_evaluator,
            )
            log_validation_tracks(save_dir, epoch + 1, tracks)
            records[epoch + 1] = metrics
            selection = checkpoint_selection(records, baseline, opt)
            save_checkpoint(
                weights_dir / "last.pt",
                head,
                optimizer,
                epoch + 1,
                opt,
                metrics,
                baseline,
                behavior,
                names,
                bridge,
                scheduler,
            )
            # Keep all roles as well as Pareto: a representative ECE-band choice
            # or diagnostic optimum must never refer to a deleted epoch file.
            keep = {0, *selection["pareto_epochs"]}
            keep.update(
                selection[k]
                for k in ("best", "chain", "best_ece", "best_auroc", "best_ap")
                if selection[k] is not None
            )
            if opt.save_all_epochs:
                keep.update(range(epoch + 2))
            if epoch + 1 in keep:
                atomic_checkpoint_copy(
                    weights_dir / "last.pt", weights_dir / "epoch{:03d}.pt".format(epoch + 1)
                )
            write_checkpoint_aliases(weights_dir, selection)
            for path in weights_dir.glob("epoch*.pt"):
                if path.stem[5:].isdigit() and int(path.stem[5:]) not in keep:
                    path.unlink()
            if export_each_epoch:
                export_selected(bridge, head, weights_dir, opt)
            count = len(scales)
            row = dict(
                epoch=epoch + 1,
                loss=totals["loss"] / count,
                proper_score=totals["path_NLL"] / count,
                path_NLL=totals["path_NLL"] / count,
                path_Brier=totals["path_Brier"] / count,
                greedy_NLL=totals["greedy_NLL"] / count,
                random_candidate_NLL=totals["random_candidate_NLL"] / count,
                optimizer_steps=steps,
                rejected_steps=rejected,
                mean_step_scale=float(np.mean(scales)),
                train_images_seen=seen,
                train_unique_images_seen=len(unique),
                empty_batches=empty,
                changed_path_fraction=totals["changed_paths"] / max(totals["random_paths"], 1),
                mean_path_jaccard=totals["jaccard_sum"] / max(totals["random_paths"], 1),
                novel_TP_per_random_path=totals["novel_tp"] / max(totals["random_paths"], 1),
                emitted_per_path=totals["emitted"] / max(totals["paths"], 1),
                eligible=int(checkpoint_eligibility(metrics, baseline, opt)[0]),
                best_epoch=selection["best"],
                chain_epoch=selection["chain"] or 0,
                lr=optimizer.param_groups[0]["lr"],
            )
            row.update({"train_" + key: value for key, value in branch_counts.items()})
            for name in diagnostics:
                if name in ("greedy_NLL", "random_NLL"):
                    continue
                n = totals.get("diag_count_" + name, 0)
                row[name] = totals.get("diag_" + name, 0.0) / n if n else float("nan")
            row.update({"val_" + k: v for k, v in metrics.items()})
            append_csv(save_dir / "epoch_metrics.csv", row)
            log_classwise(save_dir, epoch + 1, per_class)
            print(
                "Epoch {}: ECE={:.6f} TP/FP AUROC={:.6f} AP={:.6f} mAP50={:.6f} mAP50:95={:.6f} best={}".format(
                    epoch + 1,
                    metrics["macro_ece"],
                    metrics["macro_auroc"],
                    metrics["macro_ap"],
                    metrics["map50"],
                    metrics["map5095"],
                    selection["best"],
                )
            )
            if validation_cohort is not None:
                native_metrics = tracks["native"]["metrics"]
                print(
                    "Native output: pooled AUROC={:.6f} ECE={:.6f}; fixed frames: pooled AUROC={:.6f} ECE={:.6f}.".format(
                        native_metrics["auroc"],
                        native_metrics["ece"],
                        metrics["fixed_auroc"],
                        metrics["fixed_ece"],
                    )
                )
        if not export_each_epoch:
            export_selected(bridge, head, weights_dir, opt)
        print("Finished in {:.1f} min; checkpoints: {}".format((time.time() - start) / 60, weights_dir))
        (save_dir / "training_status.json").write_text(
            json.dumps(
                dict(
                    state="completed",
                    epochs=opt.epochs,
                    elapsed_minutes=(time.time() - start) / 60,
                    best_epoch=selection["best"],
                    greedy_supervision=opt.greedy_supervision,
                    selection_metrics=opt.selection_metrics,
                ),
                indent=2,
            )
        )
    return save_dir


def parse_opt(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("dataset", choices=PRESETS)
    parser.add_argument("--data-root", type=Path, help="Root of the selected dataset")
    parser.add_argument("--weights", type=Path, help="Local full detector weights (.pt or .pth)")
    parser.add_argument("--output", type=Path, help="New output directory for this run")
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Load the dataset and baseline and check two real forwards without training",
    )
    parser.add_argument("--device", help="Logical GPU index or cpu. Checks default to cpu.")
    parser.add_argument(
        "--forward-devices",
        default="",
        help="CUDA devices for ordered frozen inference, e.g. 0,1; classifier remains on --device",
    )
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--schedule-epochs", type=int, default=None)
    parser.add_argument(
        "--batch-size",
        type=int,
        default=1,
        help="Images per optimizer step; Frozen detector forwards one at a time",
    )
    parser.add_argument("--imgsz", type=int, help="Torchvision short-side resize target")
    parser.add_argument("--max-size", type=int, help="Native long-side resize cap")
    parser.add_argument("--exist-ok", action="store_true", help="Allow an existing empty run directory")
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="Save small classifier .pt files without full detector state dict copies",
    )
    parser.add_argument("--lr", type=float, default=1e-5)
    parser.add_argument("--grad-clip", type=float, default=10.0)
    parser.add_argument("--conf-thres", type=float, default=0.001)
    parser.add_argument("--nms-iou", type=float, default=0.5)
    parser.add_argument("--match-iou", type=float, default=0.5)
    parser.add_argument(
        "--support-max-det-per-class",
        "--max-candidates-per-class",
        dest="support_max_det_per_class",
        type=int,
        default=300,
    )
    parser.add_argument("--max-nms", type=int, default=30000)
    parser.add_argument("--max-det", type=int)
    parser.add_argument("--val-max-det", type=int)
    parser.add_argument("--rollouts", type=int, default=4)
    parser.add_argument("--temperatures", default="0.5,1.0,2.0")
    parser.add_argument("--exploration-eps", type=float, default=0.2)
    parser.add_argument("--behavior-refresh", type=int, default=1)
    parser.add_argument("--proper-loss", choices=("log",), default="log")
    parser.add_argument("--random-weight", type=float, default=0.2)
    parser.add_argument("--step-backtracks", type=int, default=4)
    parser.add_argument("--step-check-tol", type=float, default=1e-7)
    parser.add_argument("--ece-bins", type=int, default=10)
    parser.add_argument("--ap-mode", choices=("coco", "integral", "voc07"))
    parser.add_argument("--map50-tolerance", type=float, default=0.005)
    parser.add_argument("--map5095-tolerance", type=float, default=0.005)
    parser.add_argument("--ece-tolerance", type=float, default=0.0)
    parser.add_argument("--auroc-tolerance", type=float, default=0.01)
    parser.add_argument("--ap-tolerance", type=float, default=0.0)
    parser.add_argument("--improvement-delta", type=float, default=1e-6)
    parser.add_argument("--checkpoint-ece-slack", type=float, default=1e-4)
    parser.add_argument("--checkpoint-rank", choices=("ap", "auroc"), default="ap")
    parser.add_argument(
        "--max-batches", type=int, default=0, help="Smoke-test limit; 0 visits every training image"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--greedy-supervision",
        choices=("native", "fixed"),
        default="fixed",
        help="fixed keeps baseline native frame identities and labels throughout training",
    )
    parser.add_argument(
        "--selection-metrics",
        choices=("native", "fixed"),
        default="fixed",
        help="Probability metric cohort for checkpoint selection; detection mAP is always native",
    )
    parser.add_argument(
        "--save-all-epochs",
        action="store_true",
        default=True,
        help="Retain every classifier epoch checkpoint",
    )
    parser.add_argument(
        "--greedy-cache-mode",
        choices=("eager", "lazy"),
        help="lazy builds fixed frames on first visit from the frozen reference head",
    )
    parser.add_argument("--greedy-cache-flush-images", type=int, default=512)
    parser.add_argument(
        "--prefetch-workers",
        type=int,
        default=2,
        help="Bounded ordered CPU image preparation threads; 0 disables",
    )
    parser.add_argument(
        "--head-parity-interval",
        type=int,
        default=256,
        help="Check native classifier agreement initially, periodically and on final evaluation image",
    )
    parser.add_argument(
        "--reuse-baseline-run",
        default=None,
        help="Verify/reuse a completed baseline evaluation from this run directory",
    )
    parser.add_argument(
        "--resume-run",
        default=None,
        help="Continue final completed epoch into a new directory, retaining optimizer and selection history",
    )
    opt = parser.parse_args(argv)
    ds = opt.dataset
    opt.architecture = "mobilenet_v3_large_fpn" if ds == "neu" else "resnet50_fpn"
    opt.preprocessing = "grayscale" if ds == "neu" else "rgb"
    if opt.imgsz is None:
        opt.imgsz = 720 if ds == "bdd" else 800
    if opt.max_size is None:
        opt.max_size = 1280 if ds == "bdd" else 1333
    if opt.max_det is None:
        opt.max_det = 1500 if ds == "aitod" else 100
    if opt.val_max_det is None:
        opt.val_max_det = opt.max_det
    opt.device = opt.device or ("cpu" if opt.check_only else "0")
    opt.greedy_cache_mode = opt.greedy_cache_mode or ("eager" if ds == "neu" else "lazy")
    opt.ap_mode = opt.ap_mode or {"voc": "voc07", "neu": "integral"}.get(ds, "coco")
    opt.data_root = str((opt.data_root or ROOT / "data" / ds).expanduser().resolve())
    opt.data = dataset_config(ds, Path(opt.data_root))
    opt.weight_names = list(opt.data["names"])
    filename = "coco.pth" if ds == "coco" else ds + ".pt"
    opt.weights = str((opt.weights or ROOT / "weights" / "faster_rcnn" / filename).expanduser().resolve())
    output = opt.output or ROOT / "runs" / (
        "faster_rcnn_" + ds + "_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    )
    output = output.expanduser().resolve()
    opt.project, opt.name = str(output.parent), output.name
    del opt.output
    if not Path(opt.weights).is_file():
        parser.error("Missing --weights file " + opt.weights)
    if not Path(opt.data_root).is_dir():
        parser.error("Missing --data-root directory " + opt.data_root)

    opt.performance_revision = "prefetch-unique-v2"
    if opt.forward_devices:
        devices = opt.forward_devices.split(",")
        if (
            len(devices) < 2
            or any(not value.isdigit() for value in devices)
            or len(set(devices)) != len(devices)
            or devices[0] != opt.device
        ):
            parser.error("forward devices must be distinct CUDA indices, starting with --device")
        opt.performance_revision = "ordered-frozen-pipeline-v3"
    if opt.prefetch_workers < 0 or opt.head_parity_interval < 1:
        parser.error("prefetch workers must be nonnegative and parity interval positive")
    if opt.greedy_cache_flush_images < 1:
        parser.error("greedy cache flush images must be positive")
    if opt.reuse_baseline_run:
        opt.reuse_baseline_run = str(Path(opt.reuse_baseline_run).expanduser().resolve())
    if opt.resume_run:
        opt.resume_run = str(Path(opt.resume_run).expanduser().resolve())
        if opt.reuse_baseline_run and opt.reuse_baseline_run != opt.resume_run:
            parser.error("Resume baseline must come from the same source run")
        opt.reuse_baseline_run = opt.resume_run
    if Path(opt.weights).suffix not in (".pt", ".pth"):
        parser.error("--weights must be a full TorchVision detector (.pt or .pth)")
    if opt.schedule_epochs is None:
        opt.schedule_epochs = opt.epochs
    if opt.schedule_epochs < opt.epochs:
        parser.error("--schedule-epochs must be >= --epochs")
    for key in (
        "epochs",
        "batch_size",
        "imgsz",
        "max_size",
        "support_max_det_per_class",
        "max_nms",
        "max_det",
        "val_max_det",
        "rollouts",
    ):
        if getattr(opt, key) < 1:
            parser.error("--{} must be positive".format(key.replace("_", "-")))
    for key in (
        "behavior_refresh",
        "step_backtracks",
        "step_check_tol",
        "map50_tolerance",
        "map5095_tolerance",
        "ece_tolerance",
        "auroc_tolerance",
        "ap_tolerance",
        "improvement_delta",
        "max_batches",
        "checkpoint_ece_slack",
    ):
        if not math.isfinite(getattr(opt, key)) or getattr(opt, key) < 0:
            parser.error("--{} must be finite and nonnegative".format(key.replace("_", "-")))
    if not (
        0 < opt.random_weight < 0.5
        and 0 <= opt.exploration_eps < 1
        and 0 < opt.conf_thres < 1
        and 0 < opt.nms_iou < 1
        and 0 < opt.match_iou <= 1
        and opt.max_det == opt.val_max_det
    ):
        parser.error("Invalid sampling/threshold settings; max-det must equal val-max-det")
    if not all(math.isfinite(v) and v > 0 for v in (opt.lr, opt.grad_clip)) or opt.ece_bins < 2:
        parser.error("Invalid learning rate, gradient clip or bin count")
    for value in (opt.device,):
        if value != "cpu" and not value.isdigit():
            parser.error("Devices must be cpu or one GPU index")
    parse_float_list(opt.temperatures, "--temperatures")
    return opt


def check_baseline(opt, bridge_factory, datasets):
    train_set, evaluation_set, names = datasets
    with bridge_factory(opt) as bridge, torch.no_grad():
        if names != bridge.meta["names"]:
            raise ValueError("Baseline class order differs from the dataset")
        head = make_head(bridge, bridge.device)
        for split, dataset in [("train", train_set), ("evaluation", evaluation_set)]:
            sample = dataset[0]
            extracted = bridge.extract(sample.path)
            features = torch.as_tensor(extracted["features"], device=bridge.device)
            check_head_parity(head, features, extracted)
            detections = bridge.detections(extracted["boxes"], extracted["scores"], opt, shape=sample.shape)
            print(f"{split} sample {sample.path.name} emitted {len(detections['scores'])} detections")
        bridge.assert_frozen()


def main():
    opt = parse_opt()
    print(f"RCPT {opt.dataset} | {opt.architecture} | {opt.imgsz}/{opt.max_size} | {opt.device}")
    if opt.check_only:
        torch.set_num_threads(2)
        check_baseline(opt, TorchvisionBridge, load_datasets(opt.data, preview=True))
        print("Baseline and sample checks passed.")
    else:
        if opt.device != "cpu" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable. Use --device cpu for CPU execution.")
        train(opt)


if __name__ == "__main__":
    main()

