"""VisDrone loading.

VID (default): <root>/VisDrone2019-VID-train/sequences/<clip>/<frame>.jpg
               <root>/VisDrone2019-VID-train/annotations/<clip>.txt
               (line: frame,target_id,x,y,w,h,score,category,truncation,occlusion)
               held-in pool = VID-train clips, zero-day pool = VID-val clips.
DET:           <root>/VisDrone2019-DET-train/images/*.jpg + annotations/*.txt
               (line: x,y,w,h,score,category,truncation,occlusion)
               held-in pool = DET-train, zero-day pool = DET-val.
Every pool entry carries a `clip` id; windows never cross clips and splits are by clip
(for DET every image is its own clip for splitting, but windows run over sorted images
inside a split, as in the submitted paper).
"""
import os
import glob
from collections import defaultdict
import numpy as np
try:
    from PIL import Image
except ImportError:          # environments without Pillow: decode with torchvision instead
    Image = None

IMNET_SIZE = 224


def load_image(path):
    """-> float32 CHW array in [0,1] (no normalisation: it lives inside the model)."""
    if Image is not None:
        im = Image.open(path).convert("RGB").resize((IMNET_SIZE, IMNET_SIZE), Image.BILINEAR)
        return (np.asarray(im, dtype=np.float32) / 255.0).transpose(2, 0, 1)
    import torch
    import torch.nn.functional as F
    from torchvision.io import read_image, ImageReadMode
    x = read_image(path, ImageReadMode.RGB).float()[None] / 255.0
    x = F.interpolate(x, size=(IMNET_SIZE, IMNET_SIZE), mode="bilinear", align_corners=False, antialias=True)
    return x[0].numpy().astype(np.float32)


def load_batch(paths):
    return np.stack([load_image(p) for p in paths])


def _dominant(counts):
    return int(counts[1:].argmax()) if counts[1:].sum() > 0 else -1


# ----------------------------------------------------------------------------- DET
def _det_label(ann_path, n_classes):
    counts = np.zeros(n_classes + 1, dtype=int)
    if os.path.exists(ann_path):
        for line in open(ann_path):
            p = line.strip().split(",")
            if len(p) >= 6 and 1 <= int(p[5]) <= n_classes:
                counts[int(p[5])] += 1
    return _dominant(counts)


def _det_pool(folder, n, rng, n_classes):
    imgs = sorted(glob.glob(os.path.join(folder, "images", "*.jpg")))
    if not imgs:
        raise FileNotFoundError(f"No images in {folder}/images")
    labs = np.array([_det_label(os.path.join(folder, "annotations",
                                             os.path.splitext(os.path.basename(p))[0] + ".txt"), n_classes)
                     for p in imgs])
    ok = np.where(labs >= 0)[0]
    if len(ok) < n:
        raise ValueError(f"{folder}: need {n} labelled images, found {len(ok)}")
    pick = np.sort(rng.choice(ok, n, replace=False))
    return dict(paths=[imgs[i] for i in pick], labels=labs[pick], clip=np.arange(len(pick)))


# ----------------------------------------------------------------------------- VID
def _vid_frame_labels(ann_path, n_classes):
    per = defaultdict(lambda: np.zeros(n_classes + 1, dtype=int))
    for line in open(ann_path):
        p = line.strip().split(",")
        if len(p) >= 8:
            c = int(p[7])
            if 1 <= c <= n_classes:
                per[int(p[0])][c] += 1
    return {f: _dominant(c) for f, c in per.items()}


def _vid_pool(folder, frames_per_clip, step, rng, n_classes):
    clips = sorted(d for d in os.listdir(os.path.join(folder, "sequences"))
                   if os.path.isdir(os.path.join(folder, "sequences", d)))
    if not clips:
        raise FileNotFoundError(f"No clips in {folder}/sequences")
    paths, labels, clip_ids = [], [], []
    for ci, c in enumerate(clips):
        frames = sorted(glob.glob(os.path.join(folder, "sequences", c, "*.jpg")))
        lab = _vid_frame_labels(os.path.join(folder, "annotations", c + ".txt"), n_classes)
        sub = frames[::step]
        need = frames_per_clip
        if len(sub) < need:            # short clip: take what exists
            start = 0; need = len(sub)
        else:                          # random contiguous segment (fixed by POOL_SEED)
            start = rng.randint(0, len(sub) - need + 1)
        seg = sub[start:start + need]
        for p in seg:
            fidx = int(os.path.splitext(os.path.basename(p))[0])
            l = lab.get(fidx, -1)
            # frames without objects keep the clip's previous label (needed to keep the clip contiguous)
            labels.append(l if l >= 0 else (labels[-1] if labels and clip_ids[-1] == ci else 0))
            paths.append(p); clip_ids.append(ci)
    return dict(paths=paths, labels=np.array(labels), clip=np.array(clip_ids), clip_names=clips)


# ----------------------------------------------------------------------------- UAVDT (video)
def _uavdt_pool(root, clips):
    """<root>/<clip>/imgXXXXXX.jpg, frames already sub-sampled (every 5th, 20 contiguous).
    UAVDT-M has no per-frame class labels in this release, so labels are filled later with the
    attacked classifier's own clean prediction (standard untargeted-attack setting)."""
    paths, clip_ids = [], []
    for ci, c in enumerate(clips):
        fr = sorted(glob.glob(os.path.join(root, c, "*.jpg")))
        paths += fr; clip_ids += [ci] * len(fr)
    return dict(paths=paths, labels=np.full(len(paths), -1), clip=np.array(clip_ids), clip_names=list(clips))


def build_pool(data_root, prof, pool_seed):
    rng = np.random.RandomState(pool_seed)
    if prof.dataset == "uavdt":
        import json as _j
        sp = _j.load(open(os.path.join(data_root, "split.json")))
        return {"heldin": _uavdt_pool(data_root, sp["heldin"]), "zeroday": _uavdt_pool(data_root, sp["zeroday"])}
    if prof.dataset == "det":
        return {"heldin": _det_pool(os.path.join(data_root, "VisDrone2019-DET-train"),
                                    prof.n_train + prof.n_cal + prof.n_test, rng, prof.n_classes),
                "zeroday": _det_pool(os.path.join(data_root, "VisDrone2019-DET-val"),
                                     prof.n_zeroday, rng, prof.n_classes)}
    return {"heldin": _vid_pool(os.path.join(data_root, "VisDrone2019-VID-train"),
                                prof.frames_per_clip, prof.frame_step, rng, prof.n_classes),
            "zeroday": _vid_pool(os.path.join(data_root, "VisDrone2019-VID-val"),
                                 prof.zd_frames_per_clip, prof.frame_step, rng, prof.n_classes)}
