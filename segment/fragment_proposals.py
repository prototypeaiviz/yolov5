"""Propose labels for small product pieces (tablet fragments) that a trained model finds but the labels miss.

The proposals are written in the format the dataset viewer reads as an "eval run"
(Localization/dataset_viewer, section "Model eval"), so every proposal is reviewed by hand before it goes into
the dataset: load the run folder in the viewer, filter "eval: FP > 0", click a magenta proposal to add it (or
"Add FP preds as labels" for all of the image), then Save. Nothing here writes a label file.

A product prediction becomes a proposal when all of these hold:
    - it does not overlap a product label (overlap / prediction area <= max_label_overlap)
    - it is small: area <= max_area_ratio * median product label area of the same image
    - it lies inside a cavity label (inside fraction >= min_inside_cavity)
    - area >= min_area_px

All settings come from Config/main_config.yaml (section fragment_proposals, mask settings from pixel). Run from the
repo root:
    python segment/fragment_proposals.py

Outputs in bin/Run_<timestamp>_FragmentProposals/:
    config_used.yaml
    proposals.log
    per_image.csv       one row per image with at least one proposal (FP = number of proposals), viewer format
    pred_labels/<stem>.json   the proposals of one image (tp false), viewer format
    worst_all.csv       one row per image with proposals: Checked / Notes columns for the viewer review marks
    proposals.csv       one row per proposal: image, split, confidence, area, area ratio, inside cavity fraction
"""
from datetime import datetime
import csv
import json
import os
import sys
import time

os.environ.setdefault('YOLOv5_AUTOINSTALL', 'False')

import cv2
import numpy as np
import torch
from loguru import logger
from omegaconf import OmegaConf

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from models.common import DetectMultiBackend  # noqa: E402
from segment.eval_iou import intersection, list_images, load_gt, to_original  # noqa: E402
from segment.model_report import make_mask_decoder, mask_polygons, remove_cross_class_duplicates, sync, write_csv  # noqa: E402
from utils.augmentations import letterbox  # noqa: E402
from utils.dataloaders import img2label_paths  # noqa: E402
from utils.general import check_dataset, check_img_size, non_max_suppression  # noqa: E402
from utils.torch_utils import select_device  # noqa: E402


def prepare_logger(log_dir, log_filename):
    """Configure loguru logger with file output"""
    log_path = os.path.join(log_dir, log_filename)
    logger.remove()  # Remove default handler
    logger.add(log_path, format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}")
    logger.add(lambda msg: print(msg, end=""))  # Keep console output


def find_proposals(pred, pred_cls, pred_conf, gt, gt_cls, fc):
    """Indices and stats of the product predictions that are small, unlabeled and inside a cavity label."""
    boxes, crops = pred
    gt_boxes, gt_crops = gt
    prod = [i for i, c in enumerate(gt_cls) if c == fc.product_class]
    cav = [i for i, c in enumerate(gt_cls) if c == fc.cavity_class]
    if not prod or not cav:  # no reference size or no cavity: nothing can be judged
        return [], 'no product or cavity label'
    ref_area = float(np.median([gt_crops[i].sum() for i in prod]))
    out = []
    for k, (box, crop, c, conf) in enumerate(zip(boxes, crops, pred_cls, pred_conf)):
        if c != fc.product_class or not crop.size:
            continue
        area = float(crop.sum())
        if area < fc.min_area_px or area > fc.max_area_ratio * ref_area:
            continue
        label_overlap = max(intersection(box, crop, gt_boxes[i], gt_crops[i]) for i in prod) / area
        if label_overlap > fc.max_label_overlap:
            continue
        inside = max(intersection(box, crop, gt_boxes[i], gt_crops[i]) for i in cav) / area
        if inside < fc.min_inside_cavity:
            continue
        out.append({'index': k, 'conf': float(conf), 'area': area, 'area_ratio': area / ref_area,
                    'label_overlap': label_overlap, 'inside_cavity': inside})
    return out, ''


def main(config):
    fc = config.fragment_proposals
    device = select_device(config.model.device)
    if config.model.get('require_cuda', True) and device.type == 'cpu':
        raise SystemExit('Inspection must run on GPU, but no CUDA device is available. '
                         'Set model.require_cuda: false to run on CPU.')
    model = DetectMultiBackend(fc.weights, device=device, data=fc.data_yaml, fp16=False)
    stride = model.stride
    imgsz = check_img_size(int(fc.imgsz), s=stride)
    fixed_shape = tuple(int(x) for x in fc.fixed_shape) if fc.get('fixed_shape') else None
    model.warmup(imgsz=(1, 3, *(fixed_shape or (imgsz, imgsz))))
    session = getattr(model, 'session', None)
    if session is not None:
        providers = session.get_providers()
        logger.info(f'ONNX Runtime providers: {providers}')
        if config.model.get('require_cuda', True) and 'CUDAExecutionProvider' not in providers:
            raise SystemExit('ONNX Runtime runs on CPU, not GPU. Install onnxruntime-gpu or set model.require_cuda: false.')

    decode_masks = make_mask_decoder(config)
    dedup = config.pixel.get('cross_class_dedup', None) or {}
    data = check_dataset(fc.data_yaml)
    out_dir = config.dataset.test_output
    pred_dir = os.path.join(out_dir, 'pred_labels')
    os.makedirs(pred_dir, exist_ok=True)

    def infer(im0):
        h, w = im0.shape[:2]
        if fixed_shape:
            im, _, pad = letterbox(im0, fixed_shape, stride=stride, auto=False)
        else:
            im, _, pad = letterbox(im0, imgsz, stride=stride, auto=model.pt)
        im = torch.from_numpy(im.transpose(2, 0, 1)[::-1].copy()).to(device).float()[None] / 255
        pred, proto = model(im)[:2]
        det = non_max_suppression(pred, fc.conf_thres, fc.iou_nms, max_det=fc.max_det, nm=proto.shape[1])[0]
        det = remove_cross_class_duplicates(det, dedup.get('iou', 0.0), dedup.get('min_gap', 1.0), dedup.get('inside', 0.7))
        masks = decode_masks(proto[0], det[:, 6:].float(), det[:, :4].float(), im.shape[2:]) if len(det) else det[:0, 0:0]
        sync(device)
        return to_original(masks, pad, h, w), det[:, 5].int().cpu().numpy(), det[:, 4].float().cpu().numpy()

    per_image, review, rows = [], [], []
    skipped = 0
    for split in fc.splits:
        files = list_images(data[split])
        labels = img2label_paths([str(f) for f in files])
        logger.info(f'Split {split}: {len(files)} images')
        t0 = time.perf_counter()
        for i, (file, label) in enumerate(zip(files, labels), 1):
            im0 = cv2.imread(str(file))
            if im0 is None:
                logger.warning(f'Cannot read {file}')
                continue
            h, w = im0.shape[:2]
            pred, pred_cls, pred_conf = infer(im0)
            gt_cls, *gt = load_gt(label, h, w)
            props, reason = find_proposals(pred, pred_cls, pred_conf, gt, gt_cls, fc)
            skipped += bool(reason)
            if props:
                preds = []
                for p in props:
                    k = p['index']
                    polys = mask_polygons(pred[0][k], pred[1][k], float(fc.polygon_epsilon_px))
                    if not polys:
                        continue
                    pts = max(polys, key=lambda q: cv2.contourArea(q.astype(np.float32)))
                    preds.append({'cls': int(fc.product_class), 'conf': round(p['conf'], 4), 'tp': False,
                                  'pts': [[round(float(x) / w, 6), round(float(y) / h, 6)] for x, y in pts]})
                    rows.append({'Image file': os.path.basename(str(file)), 'Split': split,
                                 'Confidence': round(p['conf'], 4), 'Area px': int(p['area']),
                                 'Area / median product': round(p['area_ratio'], 3),
                                 'Label overlap': round(p['label_overlap'], 3),
                                 'Inside cavity': round(p['inside_cavity'], 3)})
                stem = os.path.splitext(os.path.basename(str(file)))[0]
                with open(os.path.join(pred_dir, f'{stem}.json'), 'w') as f:
                    json.dump({'image': str(file), 'width': w, 'height': h, 'tp': 0, 'fp': len(preds), 'fn': 0,
                               'predictions': preds, 'missed_labels': []}, f)
                per_image.append({'Image': str(file), 'Width': w, 'Height': h, 'Labels': len(gt_cls),
                                  'Predictions': len(preds), 'TP': 0, 'FP': len(preds), 'FN': 0,
                                  'Min confidence': min(p['conf'] for p in preds)})
                review.append({'Image file': os.path.basename(str(file)), 'Split': split, 'Proposals': len(preds),
                               'Checked': '', 'Notes': ''})
            if i % 100 == 0 or i == len(files):
                logger.info(f'{split} {i}/{len(files)}  {time.perf_counter() - t0:.0f} s  '
                            f'proposals so far {len(rows)} in {len(per_image)} images')

    per_image.sort(key=lambda r: -r['FP'])
    for rank, r in enumerate(per_image, 1):
        r['Worst rank'] = rank
    review.sort(key=lambda r: -r['Proposals'])
    write_csv(os.path.join(out_dir, 'per_image.csv'), per_image)
    write_csv(os.path.join(out_dir, 'worst_all.csv'), review)
    write_csv(os.path.join(out_dir, 'proposals.csv'), rows)
    for split in fc.splits:
        n = [r for r in review if r['Split'] == split]
        logger.info(f'{split}: {sum(r["Proposals"] for r in n)} proposals in {len(n)} images')
    logger.info(f'Images without product or cavity label (not checked): {skipped}')
    logger.info(f'Load this folder in the dataset viewer (Model eval): {os.path.abspath(out_dir)}')
    return len(rows)


if __name__ == '__main__':
    # Load configuration
    config = OmegaConf.load('Config/main_config.yaml')
    os.environ['CUDA_LAUNCH_BLOCKING'] = str(config.environment.cuda_launch_blocking)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_run_name = f'Run_{timestamp}_{config.fragment_proposals.get("run_name", "FragmentProposals")}'
    checkpoints_dir = os.path.join('bin', new_run_name)
    os.makedirs(checkpoints_dir, exist_ok=True)
    config.dataset.save_path = checkpoints_dir
    config.dataset.test_output = checkpoints_dir
    OmegaConf.save(config, os.path.join(checkpoints_dir, 'config_used.yaml'))
    prepare_logger(checkpoints_dir, 'proposals.log')
    main(config)
