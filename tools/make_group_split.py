"""Make a leakage-free train/val split: near-duplicate images always land on the same side.

Steps:
  1. Pool all images of the source splits of the first dataset root.
  2. Group them: union of (a) near-duplicates by pixel difference of grayscale thumbnails and
     (b) same group key from the file-name rules (series of captures of one lot).
  3. Shuffle groups (seed) and put whole groups into val until val_fraction is reached.
  4. Write every dataset root with this split (hard links), data yamls and split_report.csv.
  5. Check: for every new val image, the pixel difference to its closest train image.

Source datasets are only read. Images are hard links; labels are copies (dataset.label_mode) so editing them
in the output never changes the source. Settings: Config/make_group_split.yaml.
Run from the repo root: python tools/make_group_split.py
"""
from datetime import datetime
from collections import Counter, defaultdict
import csv
import os
import random
import re
import shutil

import cv2
import numpy as np
from loguru import logger
from omegaconf import OmegaConf


def prepare_logger(log_dir, log_filename):
    """Configure loguru logger with file output."""
    log_path = os.path.join(log_dir, log_filename)
    logger.remove()
    logger.add(log_path, format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}")
    logger.add(lambda msg: print(msg, end=""))


class UnionFind:
    def __init__(self, n):
        self.parent = list(range(n))

    def find(self, i):
        while self.parent[i] != i:
            self.parent[i] = self.parent[self.parent[i]]
            i = self.parent[i]
        return i

    def union(self, a, b):
        self.parent[self.find(a)] = self.find(b)


def pool_images(root, cfg_ds):
    """List (stem, split, image file) of every image in the source splits."""
    items = []
    for split in cfg_ds.source_splits:
        folder = os.path.join(root, split, cfg_ds.images_dir)
        for f in sorted(os.listdir(folder)):
            items.append((os.path.splitext(f)[0], split, f))
    stems = [s for s, _, _ in items]
    if len(stems) != len(set(stems)):
        raise SystemExit(f'Same file stem in more than one split of {root}; cannot pool.')
    return items


def thumbnails(root, items, cfg_ds, width):
    """Grayscale thumbnail of fixed width and a normalized 32x32 vector per image."""
    thumbs, vecs = [], []
    for stem, split, f in items:
        im = cv2.imread(os.path.join(root, split, cfg_ds.images_dir, f), cv2.IMREAD_GRAYSCALE)
        if im is None:
            raise SystemExit(f'Cannot read image {f}')
        h, w = im.shape
        t = cv2.resize(im, (width, max(1, round(width * h / w))), interpolation=cv2.INTER_AREA)
        v = cv2.resize(t, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        v -= v.mean()
        thumbs.append(t)
        vecs.append(v / (np.linalg.norm(v) + 1e-6))
    return thumbs, np.stack(vecs)


def mean_abs_diff(a, b):
    if a.shape != b.shape:
        return float('inf')
    return float(np.abs(a.astype(np.int16) - b.astype(np.int16)).mean())


def closest(i, candidates_idx, thumbs, vecs, k):
    """(difference, index) of the closest image among candidates_idx, checking the k most correlated."""
    cand = np.asarray(candidates_idx)
    if len(cand) == 0:
        return float('inf'), -1
    corr = vecs[cand] @ vecs[i]
    best = (float('inf'), -1)
    for j in cand[np.argsort(-corr)[:k]]:
        if j != i:
            best = min(best, (mean_abs_diff(thumbs[i], thumbs[j]), int(j)))
    return best


def name_key(stem, rules):
    for pattern, repl in rules:
        stem = re.sub(pattern, repl, stem)
    return stem


def build_groups(items, thumbs, vecs, cfg_dup):
    """Union of pixel near-duplicates and name-rule groups. Return group id per image and edge counts."""
    n = len(items)
    uf = UnionFind(n)
    pixel_edges = 0
    for i in range(n):
        corr = vecs @ vecs[i]
        for j in np.argsort(-corr)[1:cfg_dup.candidates + 1]:
            if mean_abs_diff(thumbs[i], thumbs[j]) < cfg_dup.max_mean_abs_diff:
                if uf.find(i) != uf.find(int(j)):
                    pixel_edges += 1
                uf.union(i, int(j))
    keys = defaultdict(list)
    for i, (stem, _, _) in enumerate(items):
        keys[name_key(stem, [tuple(r) for r in cfg_dup.name_rules])].append(i)
    name_groups, ignored = 0, 0
    for key, idx in keys.items():
        if len(idx) < 2:
            continue
        if len(idx) > cfg_dup.name_group_max_size:
            ignored += 1
            logger.info(f'Name key ignored (too generic, {len(idx)} images): {key[:100]}')
            continue
        name_groups += 1
        for j in idx[1:]:
            uf.union(idx[0], j)
    roots = [uf.find(i) for i in range(n)]
    relabel = {r: g for g, r in enumerate(sorted(set(roots)))}
    logger.info(f'Pixel merges: {pixel_edges}, name groups used: {name_groups}, name keys ignored: {ignored}')
    return [relabel[r] for r in roots]


def assign_split(group_of, cfg_split):
    """Shuffle groups and fill val with whole groups. Return 'train'/'val' per image."""
    members = defaultdict(list)
    for i, g in enumerate(group_of):
        members[g].append(i)
    groups = sorted(members)
    random.Random(cfg_split.seed).shuffle(groups)
    target = round(cfg_split.val_fraction * len(group_of))
    split, n_val = ['train'] * len(group_of), 0
    for g in groups:
        size = len(members[g])
        if size > cfg_split.max_val_group_size or n_val + size > target:
            continue
        for i in members[g]:
            split[i] = 'val'
        n_val += size
        if n_val >= target:
            break
    return split


def count_classes(label_path, n_classes):
    c = [0] * n_classes
    if os.path.exists(label_path):
        with open(label_path) as f:
            for line in f:
                if line.strip():
                    c[int(line.split()[0])] += 1
    return c


def write_dataset(src_root, out_root, items, new_split, cfg_ds, yaml_stem, pc_root):
    """Hard-link images and labels of src_root into out_root with the new split; write data yamls."""
    src_files = {}
    for split in cfg_ds.source_splits:
        for f in os.listdir(os.path.join(src_root, split, cfg_ds.images_dir)):
            src_files[os.path.splitext(f)[0]] = (split, f)
    missing = [s for s, _, _ in items if s not in src_files]
    if missing:
        raise SystemExit(f'{len(missing)} images missing in {src_root}, e.g. {missing[:3]}')
    n_cls = len(cfg_ds.class_names)
    counts = {s: [0] * n_cls for s in ('train', 'val')}
    for (stem, _, _), dst_split in zip(items, new_split):
        src_split, f = src_files[stem]
        for sub, name in ((cfg_ds.images_dir, f), (cfg_ds.labels_dir, stem + '.txt')):
            src = os.path.join(src_root, src_split, sub, name)
            if not os.path.exists(src):
                logger.warning(f'Missing {src}')
                continue
            dst_dir = os.path.join(out_root, dst_split, sub)
            os.makedirs(dst_dir, exist_ok=True)
            if sub == cfg_ds.labels_dir and cfg_ds.get('label_mode', 'copy') == 'copy':
                shutil.copyfile(src, os.path.join(dst_dir, name))
            else:
                os.link(src, os.path.join(dst_dir, name))
        c = count_classes(os.path.join(src_root, src_split, cfg_ds.labels_dir, stem + '.txt'), n_cls)
        counts[dst_split] = [a + b for a, b in zip(counts[dst_split], c)]
    names = '\n'.join(f'  {i}: {n}' for i, n in enumerate(cfg_ds.class_names))
    for suffix, path in (('', pc_root), ('_laptop', out_root)):
        with open(os.path.join(out_root, f'{yaml_stem}{suffix}.yaml'), 'w') as f:
            f.write(f'# Group split of {os.path.basename(src_root)} (tools/make_group_split.py): near-duplicate images\n'
                    f'# are never split between train and val. Train 2-class with --no-overlap, max_det 1000.\n'
                    f'path: {path}\ntrain: train/{cfg_ds.images_dir}\nval: val/{cfg_ds.images_dir}\n\nnames:\n{names}\n')
    for s in ('train', 'val'):
        logger.info(f'{out_root}: {s} {new_split.count(s)} images, objects per class {dict(zip(cfg_ds.class_names, counts[s]))}')


def main(config):
    ds, dup = config.dataset, config.duplicates
    for out in ds.output_roots:
        if os.path.exists(out):
            raise SystemExit(f'Output exists, not overwriting: {out}')

    items = pool_images(ds.roots[0], ds)
    logger.info(f'{len(items)} images pooled from {ds.roots[0]}')
    thumbs, vecs = thumbnails(ds.roots[0], items, ds, dup.thumb_width)

    # Leakage of the old split, for comparison
    old_train = [i for i, it in enumerate(items) if it[1] == 'train']
    old_val = [i for i, it in enumerate(items) if it[1] == 'val']
    old_d = np.array([closest(i, old_train, thumbs, vecs, dup.candidates)[0] for i in old_val])

    group_of = build_groups(items, thumbs, vecs, dup)
    sizes = Counter(group_of)
    size_hist = Counter(sizes.values())
    logger.info(f'{len(sizes)} groups; largest {sorted(sizes.values())[-5:]}; '
                f'size histogram {dict(sorted(size_hist.items()))}')
    new_split = assign_split(group_of, config.split)

    new_train = [i for i, s in enumerate(new_split) if s == 'train']
    new_val = [i for i, s in enumerate(new_split) if s == 'val']
    new_close = [closest(i, new_train, thumbs, vecs, dup.candidates) for i in new_val]
    new_d = np.array([d for d, _ in new_close])
    for th in config.check.report_thresholds:
        logger.info(f'Val images with a train image at mean abs diff < {th}: '
                    f'old split {(old_d < th).sum()}/{len(old_d)}, new split {(new_d < th).sum()}/{len(new_d)}')

    for root, out, stem, pc in zip(ds.roots, ds.output_roots, ds.yaml_stems, ds.pc_roots):
        write_dataset(root, out, items, new_split, ds, stem, pc)

    report = os.path.join(ds.output_roots[0], 'split_report.csv')
    close_of = dict(zip(new_val, new_close))
    with open(report, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['image', 'old_split', 'new_split', 'group', 'group_size', 'closest_train_diff', 'closest_train_image'])
        for i, (stem, old, fname) in enumerate(items):
            d, j = close_of.get(i, ('', -1))
            w.writerow([fname, old, new_split[i], group_of[i], sizes[group_of[i]],
                        f'{d:.2f}' if d != '' else '', items[j][2] if j >= 0 else ''])
    OmegaConf.save(config, os.path.join(ds.output_roots[0], 'make_group_split_config.yaml'))
    logger.info(f'Report: {report}')
    return {'n_val': len(new_val), 'n_train': len(new_train)}


if __name__ == '__main__':
    config = OmegaConf.load('Config/make_group_split.yaml')
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join('bin', f'Run_{timestamp}_{config.get("model_name", "MakeGroupSplit")}')
    os.makedirs(run_dir, exist_ok=True)
    config.dataset.save_path = run_dir
    OmegaConf.save(config, os.path.join(run_dir, 'config_used.yaml'))
    prepare_logger(run_dir, 'make_group_split.log')
    main(config)
