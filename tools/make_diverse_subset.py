"""Make a copy of a dataset without redundant train images (same picture AND same labels).

Steps:
  1. List the images of every split of the first dataset root (full images).
  2. Order the images of each thinned split: originals before offline augmented copies, then more objects first.
  3. Go through them in that order. An image is dropped when an image already kept
       - looks the same: mean abs difference of grayscale thumbnails < duplicates.max_mean_abs_diff, and
       - has the same labels: same objects per class, every box matched with IoU >= duplicates.label_iou.
     Near-identical images with different labels are kept (same blister, other cavities filled).
  4. Optional: drop offline augmented copies whose original is kept (augmented_copies.drop).
  5. Optional: cap each name family to family.max_per_family images (farthest-point sampling).
  6. Write every dataset root with this selection (images hard links, labels copies), the data yamls and
     diverse_report.csv (every image: kept or the reason it was dropped and the image that replaces it).

Splits not in dataset.dedup_splits (val) are copied whole. Source datasets are only read.
Settings: Config/make_diverse_subset.yaml. Run from the repo root: python tools/make_diverse_subset.py
"""
from datetime import datetime
from collections import Counter, defaultdict
import csv
import os
import re
import shutil
import sys

import numpy as np
from loguru import logger
from omegaconf import OmegaConf

from make_group_split import count_classes, mean_abs_diff, prepare_logger, thumbnails


def list_images(root, cfg_ds):
    """(stem, split, image file) of every image of the output splits."""
    items = []
    for split in cfg_ds.splits:
        folder = os.path.join(root, split, cfg_ds.images_dir)
        items += [(os.path.splitext(f)[0], split, f) for f in sorted(os.listdir(folder))]
    return items


def read_boxes(label_path):
    """List of (class, x1, y1, x2, y2) in normalized coordinates, one per polygon line."""
    boxes = []
    if os.path.exists(label_path):
        with open(label_path) as f:
            for line in f:
                v = line.split()
                if len(v) >= 5:
                    xy = np.asarray(v[1:], np.float32).reshape(-1, 2)
                    boxes.append((int(v[0]), *xy.min(0), *xy.max(0)))
    return boxes


def box_iou(a, b):
    w = min(a[3], b[3]) - max(a[1], b[1])
    h = min(a[4], b[4]) - max(a[2], b[2])
    inter = max(w, 0) * max(h, 0)
    union = (a[3] - a[1]) * (a[4] - a[2]) + (b[3] - b[1]) * (b[4] - b[2]) - inter
    return inter / union if union > 0 else 0.0


def same_labels(a, b, min_iou):
    """Same objects per class and every box of a matched (greedy, best IoU first) to its own box of b."""
    if Counter(x[0] for x in a) != Counter(x[0] for x in b):
        return False
    pairs = sorted(((box_iou(x, y), i, j) for i, x in enumerate(a) for j, y in enumerate(b) if x[0] == y[0]),
                   reverse=True)
    used_a, used_b = set(), set()
    for iou, i, j in pairs:
        if iou < min_iou:
            break
        if i not in used_a and j not in used_b:
            used_a.add(i)
            used_b.add(j)
    return len(used_a) == len(a)


def original_stem(stem, rules):
    """Stem of the original image of an offline augmented copy (the stem itself when it is not a copy)."""
    prev = None
    while prev != stem:
        prev = stem
        for pattern, repl in rules:
            stem = re.sub(pattern, repl, stem)
    return stem


def farthest_points(vecs, k):
    """Indices (into vecs) of k mutually most different rows, starting from the row closest to the mean."""
    chosen = [int(np.argmax(vecs @ vecs.mean(0)))]
    dist = 1 - vecs @ vecs[chosen[0]]
    while len(chosen) < k:
        j = int(np.argmax(dist))
        chosen.append(j)
        dist = np.minimum(dist, 1 - vecs @ vecs[j])
    return chosen


def select(items, boxes, thumbs, vecs, config):
    """Return (reason, replaced_by index, difference) per image; reason 'kept' for kept images."""
    dup, aug, fam = config.duplicates, config.augmented_copies, config.family
    rules = [tuple(r) for r in aug.original_rules]
    result = [('kept', -1, '')] * len(items)
    for split in config.dataset.dedup_splits:
        idx = [i for i, it in enumerate(items) if it[1] == split]
        is_copy = {i: original_stem(items[i][0], rules) != items[i][0] for i in idx}
        order = sorted(idx, key=lambda i: (is_copy[i], -len(boxes[i]), items[i][0]))
        kept = []
        for i in order:
            hit = None
            if kept:
                k = np.asarray(kept)
                for j in k[np.argsort(-(vecs[k] @ vecs[i]))[:dup.candidates]]:
                    d = mean_abs_diff(thumbs[i], thumbs[j])
                    if d < dup.max_mean_abs_diff and same_labels(boxes[i], boxes[j], dup.label_iou):
                        hit = (int(j), d)
                        break
            if hit:
                result[i] = ('duplicate', hit[0], f'{hit[1]:.2f}')
            else:
                kept.append(i)

        if aug.drop:
            kept_by_stem = {items[i][0]: i for i in kept}
            for i in list(kept):
                orig = original_stem(items[i][0], rules)
                if is_copy[i] and orig in kept_by_stem:
                    result[i] = ('augmented_copy', kept_by_stem[orig], '')
                    kept.remove(i)

        if fam.max_per_family > 0:
            sys.path.insert(0, fam.viewer_dir)
            from dataset_io import name_family
            families = defaultdict(list)
            for i in kept:
                families[name_family(items[i][0])].append(i)
            for members in families.values():
                if len(members) <= fam.max_per_family:
                    continue
                keep = {members[c] for c in farthest_points(vecs[members], fam.max_per_family)}
                for i in members:
                    if i not in keep:
                        j = max(keep, key=lambda m: float(vecs[m] @ vecs[i]))
                        result[i] = ('family_cap', j, '')
        n = Counter(result[i][0] for i in idx)
        logger.info(f'{split}: {len(idx)} images, kept {n["kept"]}, dropped: duplicate {n["duplicate"]}, '
                    f'augmented_copy {n["augmented_copy"]}, family_cap {n["family_cap"]}')
    return result


def write_dataset(src_root, out_root, items, keep, cfg_ds, yaml_stem, pc_root):
    """Hard-link the kept images (copy their labels) of src_root into out_root; write data yamls."""
    n_cls = len(cfg_ds.class_names)
    counts = {s: [0] * n_cls for s in cfg_ds.splits}
    n_img = Counter()
    for (stem, split, f), k in zip(items, keep):
        if not k:
            continue
        src_img = os.path.join(src_root, split, cfg_ds.images_dir, f)
        if not os.path.exists(src_img):  # other roots may use another extension
            cands = [x for x in os.listdir(os.path.join(src_root, split, cfg_ds.images_dir))
                     if os.path.splitext(x)[0] == stem]
            if not cands:
                raise SystemExit(f'Image {stem} missing in {src_root}/{split}')
            f = cands[0]
            src_img = os.path.join(src_root, split, cfg_ds.images_dir, f)
        src_lbl = os.path.join(src_root, split, cfg_ds.labels_dir, stem + '.txt')
        for sub in (cfg_ds.images_dir, cfg_ds.labels_dir):
            os.makedirs(os.path.join(out_root, split, sub), exist_ok=True)
        os.link(src_img, os.path.join(out_root, split, cfg_ds.images_dir, f))
        if os.path.exists(src_lbl):
            dst_lbl = os.path.join(out_root, split, cfg_ds.labels_dir, stem + '.txt')
            shutil.copyfile(src_lbl, dst_lbl) if cfg_ds.label_mode == 'copy' else os.link(src_lbl, dst_lbl)
        counts[split] = [a + b for a, b in zip(counts[split], count_classes(src_lbl, n_cls))]
        n_img[split] += 1
    names = '\n'.join(f'  {i}: {n}' for i, n in enumerate(cfg_ds.class_names))
    for suffix, path in (('', pc_root), ('_laptop', out_root)):
        with open(os.path.join(out_root, f'{yaml_stem}{suffix}.yaml'), 'w') as f:
            f.write(f'# {os.path.basename(src_root)} without redundant train images (tools/make_diverse_subset.py):\n'
                    f'# no two train images with the same picture AND the same labels. Val unchanged.\n'
                    f'# Train 2-class with --no-overlap, max_det 1000.\n'
                    f'path: {path}\ntrain: train/{cfg_ds.images_dir}\nval: val/{cfg_ds.images_dir}\n\nnames:\n{names}\n')
    for s in cfg_ds.splits:
        logger.info(f'{out_root}: {s} {n_img[s]} images, objects per class {dict(zip(cfg_ds.class_names, counts[s]))}')


def main(config):
    ds, dup = config.dataset, config.duplicates
    for out in ds.output_roots:
        if os.path.exists(out):
            raise SystemExit(f'Output exists, not overwriting: {out}')
    root = ds.roots[0]
    items = list_images(root, ds)
    logger.info(f'{len(items)} images in {root} ({dict(Counter(s for _, s, _ in items))})')
    boxes = [read_boxes(os.path.join(root, s, ds.labels_dir, stem + '.txt')) for stem, s, _ in items]
    thumbs, vecs = thumbnails(root, items, ds, dup.thumb_width)

    result = select(items, boxes, thumbs, vecs, config)
    keep = [r[0] == 'kept' for r in result]
    for src, out, stem, pc in zip(ds.roots, ds.output_roots, ds.yaml_stems, ds.pc_roots):
        write_dataset(src, out, items, keep, ds, stem, pc)

    sys.path.insert(0, config.family.viewer_dir)
    from dataset_io import name_family
    report = os.path.join(ds.output_roots[0], 'diverse_report.csv')
    with open(report, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image', 'split', 'family', 'result', 'replaced_by', 'mean_abs_diff', 'objects'])
        for (stem, split, fname), (reason, j, d), b in zip(items, result, boxes):
            w.writerow([fname, split, name_family(stem), reason, items[j][2] if j >= 0 else '', d, len(b)])
    fam_before = Counter(name_family(s) for (s, sp, _), k in zip(items, keep) if sp in ds.dedup_splits)
    fam_after = Counter(name_family(s) for (s, sp, _), k in zip(items, keep) if sp in ds.dedup_splits and k)
    logger.info(f'Families in {list(ds.dedup_splits)}: {len(fam_before)} before, {len(fam_after)} after '
                f'(a name family disappears only when all its images are the same pictures as images of other families, '
                f'e.g. "0003_vflip" or the camera index in "_india_2_")')
    for name, n in fam_before.most_common(10):
        logger.info(f'  {n:4d} -> {fam_after[name]:4d}  {name[:90]}')
    OmegaConf.save(config, os.path.join(ds.output_roots[0], 'make_diverse_subset_config.yaml'))
    logger.info(f'Report: {report}')
    return {'kept': sum(keep), 'total': len(items)}


if __name__ == '__main__':
    config = OmegaConf.load('Config/make_diverse_subset.yaml')
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join('bin', f'Run_{timestamp}_{config.get("model_name", "MakeDiverseSubset")}')
    os.makedirs(run_dir, exist_ok=True)
    config.dataset.save_path = run_dir
    OmegaConf.save(config, os.path.join(run_dir, 'config_used.yaml'))
    prepare_logger(run_dir, 'make_diverse_subset.log')
    main(config)
