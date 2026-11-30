"""Build a full-frame dataset that matches a revised AOI-cropped dataset.

For every split:
  * names in both datasets   -> full-frame image + AOI labels mapped back to full-frame coords
  * names only in AOI        -> reported (no full-frame source image)
  * names only in full-frame -> reported and left out (removed during the AOI revision)

The AOI crop position comes from the AOI manifest. When the manifest box does not fit the
cropped image (size changed or pixels differ), the crop is located with cv2.matchTemplate.

The AOI and full-frame source folders are only read. Settings: Config/match_full_to_aoi.yaml.
Run from the repo root: python tools/match_full_to_aoi_dataset.py
"""
from datetime import datetime
from collections import Counter
import csv
import os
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


def list_stems(folder):
    """Map file stem -> file name for every file in folder."""
    return {os.path.splitext(f)[0]: f for f in os.listdir(folder)}


def read_manifest(path):
    """Map (split, name) -> manifest row."""
    if not os.path.exists(path):
        logger.warning(f"AOI manifest not found: {path}. Every crop is located by template matching.")
        return {}
    with open(path, newline='') as f:
        return {(r['split'], r['name']): r for r in csv.DictReader(f)}


def locate_crop(img_aoi, img_full, manifest_row, cfg_match):
    """Return (x1, y1, score, method) of img_aoi inside img_full, or None."""
    if manifest_row is not None:
        x1, y1, x2, y2 = [int(manifest_row[c]) for c in ('aoi_x1', 'aoi_y1', 'aoi_x2', 'aoi_y2')]
        crop = img_full[y1:y2, x1:x2]
        if crop.shape == img_aoi.shape:
            diff = np.abs(crop.astype(np.int16) - img_aoi.astype(np.int16)).mean()
            if diff <= cfg_match.manifest_max_mean_diff:
                return x1, y1, 1.0, 'manifest'
    if img_aoi.shape[0] > img_full.shape[0] or img_aoi.shape[1] > img_full.shape[1]:
        return None
    res = cv2.matchTemplate(cv2.cvtColor(img_full, cv2.COLOR_BGR2GRAY),
                            cv2.cvtColor(img_aoi, cv2.COLOR_BGR2GRAY), cv2.TM_CCOEFF_NORMED)
    _, score, _, loc = cv2.minMaxLoc(res)
    return loc[0], loc[1], float(score), 'template'


def map_labels(label_path, x1, y1, aoi_wh, full_wh):
    """Convert YOLO polygon labels from AOI-crop normalized coords to full-frame normalized coords."""
    wa, ha = aoi_wh
    wb, hb = full_wh
    lines_out = []
    with open(label_path) as f:
        for line in f:
            parts = line.split()
            if not parts:
                continue
            xy = np.array(parts[1:], dtype=float).reshape(-1, 2)
            xy[:, 0] = (xy[:, 0] * wa + x1) / wb
            xy[:, 1] = (xy[:, 1] * ha + y1) / hb
            lines_out.append(parts[0] + ' ' + ' '.join(f'{v:.6f}' for v in xy.ravel()))
    return lines_out


def save_overlays(matched, cfg, out_dir):
    """Draw mapped polygons on a few full-frame images (class 0 green, others red)."""
    os.makedirs(out_dir, exist_ok=True)
    # Prefer template-matched images: they are the ones not covered by the manifest check
    picks = sorted(matched, key=lambda r: r[3] != 'template')[:cfg.output.n_overlays]
    for split, name, _, _, _, _, _, _ in picks:
        stem = os.path.splitext(name)[0]
        img = cv2.imread(os.path.join(cfg.dataset.output_root, split, 'images', name))
        h, w = img.shape[:2]
        with open(os.path.join(cfg.dataset.output_root, split, 'labels', stem + '.txt')) as f:
            for line in f:
                p = line.split()
                if not p:
                    continue
                pts = (np.array(p[1:], dtype=float).reshape(-1, 2) * [w, h]).astype(np.int32)
                cv2.polylines(img, [pts], True, (0, 255, 0) if p[0] == '0' else (0, 0, 255), 2)
        scale = cfg.output.overlay_width / w
        cv2.imwrite(os.path.join(out_dir, f'{split}_{stem}.jpg'), cv2.resize(img, (cfg.output.overlay_width, int(h * scale))))
    logger.info(f"Saved {len(picks)} overlays in {out_dir}")


def main(config):
    ds = config.dataset
    if os.path.exists(ds.output_root):
        raise FileExistsError(f"Output already exists, remove it or change dataset.output_root: {ds.output_root}")
    if config.output.image_mode not in ('hardlink', 'copy'):
        raise ValueError(f"output.image_mode must be 'hardlink' or 'copy', got {config.output.image_mode}")
    place_image = os.link if config.output.image_mode == 'hardlink' else shutil.copy2

    manifest = read_manifest(os.path.join(ds.aoi_root, ds.aoi_manifest))
    rows = []
    for split in ds.splits:
        aoi_img_dir = os.path.join(ds.aoi_root, split, ds.aoi_images_dir)
        aoi_lbl_dir = os.path.join(ds.aoi_root, split, ds.aoi_labels_dir)
        full_img_dir = os.path.join(ds.full_root, split, ds.full_images_dir)
        out_img_dir = os.path.join(ds.output_root, split, 'images')
        out_lbl_dir = os.path.join(ds.output_root, split, 'labels')
        os.makedirs(out_img_dir, exist_ok=True)
        os.makedirs(out_lbl_dir, exist_ok=True)

        aoi = list_stems(aoi_img_dir)
        full = list_stems(full_img_dir)
        for k in sorted(set(aoi) - set(full)):
            status = 'only_in_aoi'
            if config.output.include_aoi_only:
                # No full-frame source: add the AOI crop and its label unchanged
                place_image(os.path.join(aoi_img_dir, aoi[k]), os.path.join(out_img_dir, aoi[k]))
                place_image(os.path.join(aoi_lbl_dir, k + '.txt'), os.path.join(out_lbl_dir, k + '.txt'))
                status = 'added_aoi_as_is'
            rows.append([split, aoi[k], status, 'in_manifest' if (split, aoi[k]) in manifest else 'no_manifest', '', '', '', ''])
        for k in sorted(set(full) - set(aoi)):
            rows.append([split, full[k], 'only_in_full_removed', '', '', '', '', ''])

        common = sorted(set(aoi) & set(full))
        logger.info(f"[{split}] aoi={len(aoi)} full={len(full)} common={len(common)}")
        for i, k in enumerate(common):
            img_aoi = cv2.imread(os.path.join(aoi_img_dir, aoi[k]))
            img_full = cv2.imread(os.path.join(full_img_dir, full[k]))
            label_path = os.path.join(aoi_lbl_dir, k + '.txt')
            if img_aoi is None or img_full is None or not os.path.exists(label_path):
                rows.append([split, full[k], 'read_failed', '', '', '', '', ''])
                logger.error(f"[{split}] cannot read image or label for {k}")
                continue
            loc = locate_crop(img_aoi, img_full, manifest.get((split, aoi[k])), config.matching)
            if loc is None or loc[2] < config.matching.template_min_score:
                rows.append([split, full[k], 'match_failed', loc[3] if loc else '', *(loc[:3] if loc else ('', '', '')), ''])
                logger.warning(f"[{split}] crop not found in full frame: {k} ({loc})")
                continue
            x1, y1, score, method = loc
            ha, wa = img_aoi.shape[:2]
            hb, wb = img_full.shape[:2]
            labels = map_labels(label_path, x1, y1, (wa, ha), (wb, hb))
            with open(os.path.join(out_lbl_dir, k + '.txt'), 'w') as f:
                f.write('\n'.join(labels) + ('\n' if labels else ''))
            place_image(os.path.join(full_img_dir, full[k]), os.path.join(out_img_dir, full[k]))
            rows.append([split, full[k], 'matched', method, x1, y1, round(score, 4), len(labels)])
            if (i + 1) % 500 == 0:
                logger.info(f"[{split}] {i + 1}/{len(common)}")

    report_path = os.path.join(ds.output_root, 'match_report.csv')
    with open(report_path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['split', 'name', 'status', 'detail', 'x1', 'y1', 'score', 'n_polygons'])
        w.writerows(rows)
    shutil.copy2(report_path, os.path.join(ds.save_path, 'match_report.csv'))

    for (split, status, detail), n in sorted(Counter((r[0], r[2], r[3]) for r in rows).items()):
        logger.info(f"[{split}] {status:<22} {detail:<12} {n}")
    for r in rows:
        if r[2] in ('match_failed', 'read_failed'):
            logger.warning(f"{r[2]}: {r[0]}/{r[1]}")
    logger.info(f"Report: {report_path}")

    matched = [r for r in rows if r[2] == 'matched']
    if matched and config.output.n_overlays > 0:
        save_overlays(matched, config, os.path.join(ds.save_path, 'overlays'))
    return Counter(r[2] for r in rows)


if __name__ == '__main__':
    config = OmegaConf.load(os.path.join('Config', 'match_full_to_aoi.yaml'))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_run_name = f'Run_{timestamp}_{config.get("model_name", "MatchFullToAOI")}'
    run_dir = os.path.join('bin', new_run_name)
    os.makedirs(run_dir, exist_ok=True)
    config.dataset.save_path = run_dir
    OmegaConf.save(config, os.path.join(run_dir, 'config_used.yaml'))

    prepare_logger(run_dir, 'match.log')
    logger.info(f"Run folder: {run_dir}")
    logger.info(f"AOI (read only):  {config.dataset.aoi_root}")
    logger.info(f"Full (read only): {config.dataset.full_root}")
    logger.info(f"Output:           {config.dataset.output_root}")
    main(config)
