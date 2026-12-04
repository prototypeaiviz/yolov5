"""One report per trained YOLOv5 segmentation checkpoint: accuracy metrics and timing.

All settings come from Config/main_config.yaml. Run from the repo root after training:
    python segment/model_report.py          # PyTorch (.pt), columns end in "Torch"
    python segment/model_report_onnx.py     # ONNX Runtime, columns end in "ONNX"

Outputs in bin/Run_<timestamp>_<model_name>/:
    config_used.yaml
    test/report.log
    test/report.json    every number, keyed by the report column names
    test/report.csv     same numbers as one CSV row
    test/summary.md     readable summary table of this run
    test/sheet.csv      the results-sheet columns in sheet order (accuracy, then Pre/Model/Post); sheet.tsv same,
                        tab-separated for pasting into a spreadsheet
    test/per_image.csv  per-image TP/FP/FN, IoU, precision, recall, sorted worst first
    test/worst_plots/   the plots.num_worst worst images (file name: rank, FP, FN, IoU)
    test/pred_labels/   predicted polygons of every image (plots.save_pred_polygons): <stem>.txt in YOLO-seg format
                        "cls x1 y1 ... xn yn conf" (normalized), and <stem>.json with the TP/FP flag of every
                        prediction and the boxes of the labels not found (FN), for the dataset viewer
    <report.summary_csv> one row appended per run (Torch and ONNX), for comparing models
    test/val/           segment/val.py plots (masks drawn at 160x160, coarse)
    test/pred_plots/    predictions drawn at full original resolution (plots.num_images images)

Metric sources:
    Box/Mask mAP*, per-class Mask mAP50-95   segment/val.py at map.conf_thres (standard mAP)
    IoU / Precision / Recall                  pixel-level, segment/eval_iou.py logic at pixel.conf_thres
    Instance precision / recall               greedy mask matching at pixel.match_iou, same confidence
Timing (batch 1, per image, CUDA synchronized):
    Pre    letterbox + HWC->CHW + to device + normalize (image decoding from disk excluded)
    Model  forward pass (for ONNX this includes the host/device copies done by DetectMultiBackend)
    Post   NMS + mask decoding on the device (masks at network input size, pixel.mask_mode decides how)
    Mapping masks to the original image size is evaluation-only work and is reported separately in "extra".
"""
from datetime import datetime
import csv
import json
import os
import sys
import time

# Never let YOLOv5 pip-install missing packages into the shared environment. Must be set before utils.general loads.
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
from segment import val as seg_val  # noqa: E402
from segment.eval_iou import instance_stats, intersection, list_images, load_gt, mean, pixel_stats, to_original  # noqa: E402
from utils.augmentations import letterbox  # noqa: E402
from utils.dataloaders import img2label_paths  # noqa: E402
from utils.general import check_dataset, check_img_size, non_max_suppression  # noqa: E402
from utils.metrics import box_iou  # noqa: E402
from utils.plots import colors  # noqa: E402
from utils.segment.general import process_mask, process_mask_upsample  # noqa: E402
from utils.torch_utils import select_device  # noqa: E402


def prepare_logger(log_dir, log_filename):
    """Configure loguru logger with file output"""
    log_path = os.path.join(log_dir, log_filename)
    logger.remove()  # Remove default handler
    logger.add(log_path, format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}")
    logger.add(lambda msg: print(msg, end=""))  # Keep console output


def prepare_run(config, suffix=''):
    """Create bin/Run_<timestamp>_<model_name><suffix>/test, save the config, start the logger."""
    if not config.get('model_name'):  # default: the training run folder that contains weights/best.pt
        config.model_name = os.path.basename(os.path.dirname(os.path.dirname(os.path.abspath(config.model.weights))))

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    new_run_name = f'Run_{timestamp}_{config.model_name}{suffix}'
    checkpoints_dir = os.path.join('bin', new_run_name)
    os.makedirs(os.path.join(checkpoints_dir, "test"), exist_ok=True)

    config.dataset.save_path = checkpoints_dir
    config.dataset.test_output = os.path.join(checkpoints_dir, "test")
    OmegaConf.save(config, os.path.join(checkpoints_dir, "config_used.yaml"))

    prepare_logger(config.dataset.test_output, 'report.log')
    logger.info(f'Output directory: {config.dataset.test_output}')


def sync(device):
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def fixed_shape_of(config):
    """model.fixed_shape from the config as (height, width), or None when it is empty."""
    shape = config.model.get('fixed_shape', None)
    return (int(shape[0]), int(shape[1])) if shape else None


def run_map(config, weights, half):
    """Standard mAP evaluation with segment/val.py. Returns box/mask metrics and per-class mask mAP50-95."""
    (mp_b, mr_b, map50_b, map_b, mp_m, mr_m, map50_m, map_m, *_), _, speeds, metrics = seg_val.run(
        data=config.dataset.data_yaml,
        weights=weights,
        batch_size=1,  # always batch 1 for validation testing
        imgsz=config.model.imgsz,
        fixed_shape=fixed_shape_of(config),
        conf_thres=config.map.conf_thres,
        iou_thres=config.map.iou_thres,
        max_det=config.map.max_det,
        task=config.dataset.split,
        device=config.model.device,
        workers=config.map.workers,
        half=half,
        project=config.dataset.test_output,
        name='val',
        exist_ok=True,
        return_metrics=True,
        upsample_masks=config.pixel.get('mask_mode', 'crop_then_upsample') == 'upsample_then_crop',
        mask_thres=float(config.pixel.get('mask_thres', 0.5)))
    return {
        'box_map50': float(map50_b),
        'box_map50_95': float(map_b),
        'box_map75': float(metrics.metric_box.map75),
        'mask_map50': float(map50_m),
        'mask_map50_95': float(map_m),
        'mask_map75': float(metrics.metric_mask.map75),
        'box_precision_best_f1': float(mp_b),
        'box_recall_best_f1': float(mr_b),
        'mask_precision_best_f1': float(mp_m),
        'mask_recall_best_f1': float(mr_m),
        'class_index': [int(c) for c in metrics.ap_class_index],
        'class_mask_map50_95': [float(v) for v in metrics.metric_mask.ap],
        'val_speed_ms': [float(v) for v in speeds]}


def find_duplicates(cls_ids, boxes, crops, same_cover, other_iou):
    """Indices of masks that sit on the same object as another mask of the list.

    Same class: the smaller mask lies mostly inside the other one (intersection / smaller area > same_cover), e.g. a
    second product drawn at cavity size around a product. Other class: the two masks are almost the same shape
    (mask IoU > other_iou), e.g. a pill predicted as product and again as cavity. A product inside its (bigger)
    cavity is normal and has a low mask IoU, so it is not marked.
    """
    n = len(cls_ids)
    area = np.array([int(c.sum()) for c in crops])
    dup = np.zeros(n, dtype=bool)
    if n < 2:
        return dup
    b = np.asarray(boxes, dtype=float)
    ix = np.clip(np.minimum(b[:, None, 2], b[None, :, 2]) - np.maximum(b[:, None, 0], b[None, :, 0]), 0, None)
    iy = np.clip(np.minimum(b[:, None, 3], b[None, :, 3]) - np.maximum(b[:, None, 1], b[None, :, 1]), 0, None)
    for i, j in zip(*np.nonzero(np.triu(ix * iy > 0, 1))):  # only pairs whose boxes touch
        if not area[i] or not area[j]:
            continue
        inter = intersection(boxes[i], crops[i], boxes[j], crops[j])
        if cls_ids[i] == cls_ids[j]:
            hit = inter / min(area[i], area[j]) > same_cover
        else:
            hit = inter / (area[i] + area[j] - inter) > other_iou
        if hit:
            dup[i] = dup[j] = True
    return dup


def plot_prediction(im0, pred, pred_cls, pred_conf, gt, gt_cls, names, cfg_plots, path, match_iou, title=''):
    """Plot labels and predictions at the original image resolution and save as JPEG.

    plots.side_by_side true: left panel = labels (GT) only, right panel = predictions only, same image.
    Both panels fill every mask in its class color (plots.class_colors). With plots.highlight_errors the matching
    of the instance metrics (pixel.match_iou) adds thick outlines:
      left  FN  label that no prediction of its class found         -> plots.fn_color
      right FP  prediction that matches no label of its class       -> plots.fp_color
      both  DUP mask on the same object as another mask (find_duplicates, plots.dup_*) -> plots.dup_color
    side_by_side false: one panel, predictions filled and labels as thin outlines.
    A legend bar above names every color and gives the counts. title (e.g. the image file name) is written in a
    white bar on top, so a plot can be matched to its image even after renaming.
    """
    alpha = float(cfg_plots.alpha)
    thick = max(1, round(max(im0.shape[:2]) / 1000))
    err_thick = thick * 3
    palette = [tuple(int(v) for v in c) for c in cfg_plots.get('class_colors', [])]
    side = bool(cfg_plots.get('side_by_side', False))

    def class_color(c):
        return palette[int(c)] if int(c) < len(palette) else tuple(int(v) for v in colors(int(c), bgr=True))

    def outline(canvas, box, crop, color, width):
        contours, _ = cv2.findContours(crop.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(canvas, contours, -1, color, width, offset=(int(box[0]), int(box[1])))

    def fill(canvas, box, crop, c):
        x0, y0, x1, y1 = box
        color = np.array(class_color(c), dtype=np.float32)
        region = canvas[y0:y1, x0:x1]
        region[crop] = (region[crop] * (1 - alpha) + color * alpha).astype(np.uint8)
        outline(canvas, box, crop, class_color(c), thick)

    errors = bool(cfg_plots.get('highlight_errors', False))
    pred_ok = np.ones(len(pred_cls), dtype=bool)
    gt_ok = np.ones(len(gt_cls), dtype=bool)
    if errors:
        *_, (pred_ok, gt_ok) = instance_stats(pred_cls, pred, gt_cls, gt, match_iou, return_flags=True)
    fp_color = tuple(int(v) for v in cfg_plots.get('fp_color', [255, 0, 255]))
    fn_color = tuple(int(v) for v in cfg_plots.get('fn_color', [0, 0, 255]))
    dup_color = tuple(int(v) for v in cfg_plots.get('dup_color', [0, 140, 255]))
    same_cover, other_iou = float(cfg_plots.get('dup_same_cover', 0.7)), float(cfg_plots.get('dup_other_iou', 0.8))
    pred_dup = find_duplicates(pred_cls, *pred, same_cover, other_iou) if errors else np.zeros(len(pred_cls), bool)
    gt_dup = find_duplicates(gt_cls, *gt, same_cover, other_iou) if errors else np.zeros(len(gt_cls), bool)

    pred_im = im0.copy()
    for box, crop, c, conf in zip(*pred, pred_cls, pred_conf):
        if crop.any():
            fill(pred_im, box, crop, c)
            if cfg_plots.show_conf:
                cv2.putText(pred_im, f'{names[int(c)]} {conf:.2f}', (int(box[0]), max(int(box[1]) - 3, 10)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4 * thick, class_color(c), thick, cv2.LINE_AA)
    gt_im = im0.copy() if side else pred_im
    for box, crop, c in zip(*gt, gt_cls):
        if crop.size and crop.any():
            if side:
                fill(gt_im, box, crop, c)
            elif cfg_plots.draw_gt:
                outline(gt_im, box, crop, class_color(c), thick)
    # error outlines last, so they stay visible on top of the fills
    for box, crop, ok, d in zip(*pred, pred_ok, pred_dup):
        if crop.any() and d:
            outline(pred_im, box, crop, dup_color, err_thick)
        if crop.any() and not ok:
            outline(pred_im, box, crop, fp_color, err_thick)
    for box, crop, ok, d in zip(*gt, gt_ok, gt_dup):
        if crop.size and crop.any() and d:
            outline(gt_im, box, crop, dup_color, err_thick)
        if crop.size and crop.any() and not ok:
            outline(gt_im, box, crop, fn_color, err_thick)

    def legend(width, items, title):
        scale, lh = 0.5 * thick, 22 * thick
        bar = np.zeros((lh * (len(items) + 1) + 8 * thick, width, 3), dtype=np.uint8)
        cv2.putText(bar, title, (6 * thick, 8 * thick + 13 * thick), cv2.FONT_HERSHEY_SIMPLEX, scale * 1.2,
                    (255, 255, 255), thick + 1, cv2.LINE_AA)
        for k, (color, text) in enumerate(items, 1):
            y = 8 * thick + lh * k
            cv2.rectangle(bar, (6 * thick, y), (26 * thick, y + 14 * thick), color, -1)
            cv2.putText(bar, text, (32 * thick, y + 13 * thick), cv2.FONT_HERSHEY_SIMPLEX, scale,
                        (255, 255, 255), thick, cv2.LINE_AA)
        return bar

    show_legend = cfg_plots.get('legend', True)
    w = im0.shape[1]
    n_cls = lambda ids, c: int((np.asarray(ids) == c).sum())  # noqa: E731
    if side:
        gt_items = [(class_color(i), f'{names[i]} label ({n_cls(gt_cls, i)})') for i in sorted(names)]
        pred_items = [(class_color(i), f'{names[i]} prediction ({n_cls(pred_cls, i)})') for i in sorted(names)]
        if errors:
            gt_items += [(fn_color, f'FN: label not found ({int((~gt_ok).sum())})'),
                         (dup_color, f'DUP: two labels on one object ({int(gt_dup.sum())})')]
            pred_items += [(fp_color, f'FP: prediction without label ({int((~pred_ok).sum())})'),
                           (dup_color, f'DUP: two predictions on one object ({int(pred_dup.sum())})')]
        if show_legend:
            lb, rb = legend(w, gt_items, 'LABELS (GT)'), legend(w, pred_items, 'PREDICTIONS')
            hb = max(len(lb), len(rb))
            pad = lambda b: np.vstack([b, np.zeros((hb - len(b), w, 3), np.uint8)])  # noqa: E731
            gt_im, pred_im = np.vstack([pad(lb), gt_im]), np.vstack([pad(rb), pred_im])
        gap = np.full((gt_im.shape[0], int(cfg_plots.get('gap', 20)), 3), 255, dtype=np.uint8)
        canvas = np.hstack([gt_im, gap, pred_im])
    else:
        canvas = pred_im
        if show_legend:
            items = [(class_color(i), f'{names[i]}: fill = prediction, thin line = label') for i in sorted(names)]
            if errors:
                items += [(fp_color, f'FP: prediction without label ({int((~pred_ok).sum())})'),
                          (fn_color, f'FN: missed label ({int((~gt_ok).sum())})'),
                          (dup_color, f'DUP: two predictions on one object ({int(pred_dup.sum())})')]
            canvas = np.vstack([legend(w, items, 'PREDICTIONS + LABELS'), canvas])
    if title:  # white bar with the text, wrapped to the canvas width
        scale, tk = 0.55 * thick, thick
        per_line = max(20, int(canvas.shape[1] / (cv2.getTextSize('M', cv2.FONT_HERSHEY_SIMPLEX, scale, tk)[0][0] * 0.95)))
        lines = [title[k:k + per_line] for k in range(0, len(title), per_line)]
        lh = 24 * thick
        bar = np.full((lh * len(lines) + 8 * thick, canvas.shape[1], 3), 255, dtype=np.uint8)
        for k, line in enumerate(lines):
            cv2.putText(bar, line, (8 * thick, lh * (k + 1)), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), tk, cv2.LINE_AA)
        canvas = np.vstack([bar, canvas])
    cv2.imwrite(path, canvas)


# List values in "extra" that are split into one CSV column per element
CSV_SPLIT = {
    'Instance TP/FP/FN': ['Instance TP', 'Instance FP', 'Instance FN'],
    'val.py Box P/R (best-F1 conf)': ['val.py Box P (best-F1 conf)', 'val.py Box R (best-F1 conf)'],
    'val.py Mask P/R (best-F1 conf)': ['val.py Mask P (best-F1 conf)', 'val.py Mask R (best-F1 conf)'],
    'val.py speed pre/inference/NMS (ms)': ['val.py speed pre (ms)', 'val.py speed inference (ms)',
                                            'val.py speed NMS (ms)'],
    'P95 pre/model/post/total (ms)': ['P95 pre (ms)', 'P95 model (ms)', 'P95 post (ms)', 'P95 total (ms)'],
    'Mask to original size avg/P95 (ms, eval only)': ['Mask to original size avg (ms, eval only)',
                                                      'Mask to original size P95 (ms, eval only)']}


def csv_row(config, result):
    """Flatten report, extra and settings into one CSV row (ordered dict of column -> value)."""
    row = {'Run': os.path.basename(config.dataset.save_path),
           'Model': config.model_name,
           'Backend': result['settings']['backend'],
           'Date': datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
    for section in ('report', 'extra', 'settings'):
        for k, v in result[section].items():
            if isinstance(v, (list, tuple)):
                names = CSV_SPLIT.get(k)
                if names and len(names) == len(v):
                    row.update(zip(names, v))
                else:
                    row[k] = ';'.join(str(x) for x in v)
            else:
                row[k] = v
    return {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}


def sheet_row(report, label):
    """The columns of the results sheet, in the sheet's order: accuracy on the val set, then inspection time."""
    cols = [f'Box mAP50 {label}', f'Box mAP50-95 {label}', f'Mask mAP50 {label}', f'Mask mAP50-95 {label}',
            f'Mask mAP75 {label}', f'IoU {label}', f'Precision {label}', f'Recall {label}']
    cols += [k for k in report if k.endswith(f' Mask mAP50-95 {label}') and k != f'Mask mAP50-95 {label}']  # classes
    cols += [f'{label} Pre (ms)', f'{label} Model (ms)', f'{label} Post (ms)']
    row = {}
    for k in cols:
        v = report[k]
        row[k] = round(v, 2 if k.endswith('(ms)') else 4) if isinstance(v, float) else v
    return row


def write_summary(path, config, result):
    """Human-readable summary of one run: report columns in sheet order, then extras and settings."""
    def fmt(v):
        if isinstance(v, float):
            return f'{v:.4f}'
        if isinstance(v, (list, tuple)):
            return ', '.join(fmt(x) for x in v)
        return str(v)

    st = result['settings']
    lines = [f"# {os.path.basename(config.dataset.save_path)}", '',
             f"- Model: {config.model_name}  ({st['backend']}, {'FP16' if st['half'] else 'FP32'}, {st['device']})",
             f"- Weights: {st['weights']}",
             f"- Data: {st['data']}  split {st['split']}, {st['images_timed']} images",
             f"- Confidence: mAP {st['map_conf_thres']}, IoU/Precision/Recall {st['pixel_conf_thres']}, "
             f"mask_mode {st['mask_mode']}, mask threshold {st.get('mask_thres', 0.5)}",
             '', '## Report', '', '| Column | Value |', '|---|---|']
    lines += [f'| {k} | {fmt(v)} |' for k, v in result['report'].items()]
    lines += ['', '## Extra', '', '| Item | Value |', '|---|---|']
    lines += [f'| {k} | {fmt(v)} |' for k, v in result['extra'].items()]
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')


def write_csv(path, rows, delimiter=','):
    """Write rows with the union of their columns, in first-seen order."""
    columns = []
    for r in rows:
        columns += [k for k in r if k not in columns]
    with open(path, 'w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=columns, restval='', delimiter=delimiter)
        writer.writeheader()
        writer.writerows(rows)


def write_xlsx(path, rows, sheet='list', widths=None):
    """Write rows to an Excel file (header frozen, filter on). Needs openpyxl; without it only a warning is logged."""
    try:
        from openpyxl import Workbook
        from openpyxl.utils import get_column_letter
    except ImportError:
        logger.warning(f'openpyxl not installed, {path} not written (the .csv next to it has the same content)')
        return
    columns = []
    for r in rows:
        columns += [k for k in r if k not in columns]
    wb = Workbook()
    ws = wb.active
    ws.title = sheet
    ws.append(columns)
    for r in rows:
        ws.append([r.get(c, '') for c in columns])
    for k, c in enumerate(columns, 1):
        ws.column_dimensions[get_column_letter(k)].width = (widths or {}).get(c, max(8, min(60, len(c) + 2)))
    ws.freeze_panes = 'B2'
    ws.auto_filter.ref = ws.dimensions
    wb.save(path)


WORST_WIDTHS = {'Rank': 6, 'Image file': 60, 'Search text': 40, 'Plot file': 40, 'Image path': 80, 'Checked': 9,
                'Notes': 30}


def append_summary(path, row):
    """Append one row to the summary CSV. Rewrites the file so new columns (other backend/classes) are added."""
    rows = []
    if os.path.exists(path):
        with open(path, newline='') as f:
            rows = list(csv.DictReader(f))
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    write_csv(path, rows + [row])


def remove_cross_class_duplicates(det, iou_thres, min_gap, inside=0.7):
    """Remove an extra prediction of the wrong class, but always keep one product and one cavity per place.

    NMS works per class, so the model can call one cavity "cavity" (0.93) and again "product" (0.46) on the same box.
    Prediction i is dropped only when all of these hold:
      1. a prediction j of the other class has (almost) the same box: box IoU > iou_thres
      2. j is much more confident: conf_j - conf_i > min_gap
      3. more than 2 predictions at this place: another prediction k of i's class sits on j's place (k lies inside
         j's box, or j lies inside k's box: intersection / smaller box > inside), so after dropping i there is still
         one product and one cavity there. Example: cavity 0.95 + product 0.9 on the pill + "cavity" 0.45 on the same
         pill -> the weak cavity on the pill is dropped, the real cavity around it stays.
    A pill that fills its cavity (exactly one product + one cavity) is therefore never touched.
    det: (n, 6 + nm) after NMS, sorted by confidence (highest first). Returns the kept rows.
    """
    n = len(det)
    if n < 3 or iou_thres <= 0:
        return det
    boxes, conf, cls = det[:, :4], det[:, 4], det[:, 5]
    iou = box_iou(boxes, boxes)
    other = cls[:, None] != cls[None, :]
    gap = conf[None, :] - conf[:, None]  # [i, j] = conf_j - conf_i
    twin = (iou > iou_thres) & other & (gap > min_gap)  # [i, j]: j is a much stronger twin of i
    if not twin.any():
        return det
    # cover[k, j] = part of box k that lies inside box j
    lt = torch.max(boxes[:, None, :2], boxes[None, :, :2])
    rb = torch.min(boxes[:, None, 2:], boxes[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(2)
    area = (boxes[:, 2:] - boxes[:, :2]).prod(1)
    cover = inter / area[:, None].clamp(min=1e-9)
    drop = torch.zeros(n, dtype=torch.bool, device=det.device)
    for i, j in torch.nonzero(twin).tolist():
        if drop[i] or drop[j]:
            continue
        k = (cls == cls[i]) & ((cover[:, j] > inside) | (cover[j, :] > inside)) & ~drop
        k[i] = False
        if k.any():  # another prediction of i's class stays at this place
            drop[i] = True
    return det[~drop]


def mask_polygons(box, crop, epsilon_px):
    """Outer contours of one cropped boolean mask, in original image pixels: list of (k, 2) int arrays."""
    contours, _ = cv2.findContours(crop.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in contours:
        if epsilon_px > 0:
            c = cv2.approxPolyDP(c, epsilon_px, True)
        if len(c) >= 3:
            out.append(c.reshape(-1, 2) + np.array(box[:2], dtype=np.int32))
    return out


def save_pred_polygons(out_dir, image_path, h, w, pred, pred_cls, pred_conf, pred_ok, gt, gt_cls, gt_found,
                       epsilon_px, metrics):
    """Write the predictions of one image for the dataset viewer.

    <stem>.txt  YOLO-seg lines "cls x1 y1 ... xn yn conf", normalized to the image size (largest piece of each mask).
    <stem>.json width, height, the metrics of the image, every prediction (cls, conf, tp flag, normalized points)
                and the class + normalized box of every label not found by any prediction (FN).
    """
    stem = os.path.splitext(os.path.basename(str(image_path)))[0]
    lines, preds = [], []
    for box, crop, c, conf, ok in zip(*pred, pred_cls, pred_conf, pred_ok):
        if not crop.size or not crop.any():
            continue
        polys = mask_polygons(box, crop, epsilon_px)
        if not polys:
            continue
        pts = max(polys, key=lambda p: cv2.contourArea(p.astype(np.float32)))
        norm = [[round(float(x) / w, 6), round(float(y) / h, 6)] for x, y in pts]
        lines.append(' '.join([str(int(c))] + [f'{v:.6f}' for xy in norm for v in xy] + [f'{float(conf):.4f}']))
        preds.append({'cls': int(c), 'conf': round(float(conf), 4), 'tp': bool(ok), 'pts': norm})
    missed = [{'cls': int(c), 'box': [round(box[0] / w, 6), round(box[1] / h, 6), round(box[2] / w, 6),
                                      round(box[3] / h, 6)]}
              for box, c, found in zip(gt[0], gt_cls, gt_found) if not found]
    with open(os.path.join(out_dir, f'{stem}.txt'), 'w') as f:
        f.write('\n'.join(lines) + ('\n' if lines else ''))
    with open(os.path.join(out_dir, f'{stem}.json'), 'w') as f:
        json.dump({'image': str(image_path), 'width': w, 'height': h, **metrics,
                   'predictions': preds, 'missed_labels': missed}, f)


def make_mask_decoder(config):
    """Mask decoding function from pixel.mask_mode and pixel.mask_thres: (protos, coefficients, boxes, shape) -> masks
    at network input size."""
    mask_mode = config.pixel.get('mask_mode', 'crop_then_upsample')
    mask_thres = float(config.pixel.get('mask_thres', 0.5))
    if mask_mode == 'upsample_then_crop':  # upsample masks to input size, then cut at the box: smoother edges
        def decode_masks(protos, masks_in, bboxes, shape):
            return process_mask_upsample(protos, masks_in, bboxes, shape, thres=mask_thres)
    elif mask_mode == 'crop_then_upsample':  # cut at the box on the 160x160 grid, then upsample (YOLOv5 predict.py)
        def decode_masks(protos, masks_in, bboxes, shape):
            return process_mask(protos, masks_in, bboxes, shape, upsample=True, thres=mask_thres)
    else:
        raise SystemExit(f'Unknown pixel.mask_mode "{mask_mode}", use upsample_then_crop or crop_then_upsample')
    logger.info(f'Mask post-processing: {mask_mode}, mask threshold {mask_thres}')
    return decode_masks


def run_pixel_and_timing(config, weights, half):
    """Pixel/instance metrics at a fixed confidence, and per-image Pre/Model/Post timing at batch 1."""
    device = select_device(config.model.device)
    half = bool(half) and device.type != 'cpu'
    model = DetectMultiBackend(weights, device=device, data=config.dataset.data_yaml, fp16=half)
    stride, names = model.stride, model.names
    imgsz = check_img_size(config.model.imgsz, s=stride)
    fixed_shape = fixed_shape_of(config)  # (height, width) or None
    model.warmup(imgsz=(1, 3, *(fixed_shape or (imgsz, imgsz))))
    session = getattr(model, 'session', None)
    providers = session.get_providers() if session is not None else []

    data = check_dataset(config.dataset.data_yaml)
    files = list_images(data[config.dataset.split])
    if not files:
        raise SystemExit(f'No images found for split {config.dataset.split}')
    labels = img2label_paths([str(f) for f in files])
    classes = list(range(len(names)))
    pc = config.pixel

    decode_masks = make_mask_decoder(config)
    dedup = pc.get('cross_class_dedup', None) or {}

    def infer(im0):
        """Run one image. Return (boxes, cropped masks) at original size, classes, confidences and stage times in ms:
        pre, model, post (NMS + mask decoding), mask-to-original (evaluation only, not part of the total)."""
        h, w = im0.shape[:2]
        sync(device)
        t0 = time.perf_counter()
        if fixed_shape:  # always the full fixed rectangle, like a fixed-size engine
            im, _, pad = letterbox(im0, fixed_shape, stride=stride, auto=False)
        else:
            im, _, pad = letterbox(im0, imgsz, stride=stride, auto=model.pt)
        im = torch.from_numpy(im.transpose(2, 0, 1)[::-1].copy()).to(device)
        im = (im.half() if half else im.float())[None] / 255
        sync(device)
        t1 = time.perf_counter()
        pred, proto = model(im)[:2]
        sync(device)
        t2 = time.perf_counter()
        det = non_max_suppression(pred, pc.conf_thres, pc.iou_nms, max_det=pc.max_det, nm=proto.shape[1])[0]
        det = remove_cross_class_duplicates(det, dedup.get('iou', 0.0), dedup.get('min_gap', 1.0), dedup.get('inside', 0.7))
        masks = decode_masks(proto[0], det[:, 6:].float(), det[:, :4].float(), im.shape[2:]) if len(det) else det[:0, 0:0]
        sync(device)
        t3 = time.perf_counter()
        pred_inst = to_original(masks, pad, h, w)
        pred_cls = det[:, 5].int().cpu().numpy()
        pred_conf = det[:, 4].float().cpu().numpy()
        t4 = time.perf_counter()
        return pred_inst, pred_cls, pred_conf, ((t1 - t0) * 1E3, (t2 - t1) * 1E3, (t3 - t2) * 1E3, (t4 - t3) * 1E3)

    # Warmup on real images, not recorded
    n_warm = min(int(config.timing.warmup_images), len(files))
    for file in files[:n_warm]:
        im0 = cv2.imread(str(file))
        if im0 is not None:
            infer(im0)
    logger.info(f'Timing warmup done on {n_warm} images')

    cfg_plots = config.plots
    n_plots = int(cfg_plots.num_images)
    plot_dir = os.path.join(config.dataset.test_output, 'pred_plots')
    if n_plots:
        os.makedirs(plot_dir, exist_ok=True)

    # predicted polygons of every image, for the dataset viewer (plots.save_pred_polygons)
    save_polys = bool(cfg_plots.get('save_pred_polygons', False))
    poly_eps = float(cfg_plots.get('pred_polygon_epsilon_px', 1.0))
    pred_label_dir = os.path.join(config.dataset.test_output, 'pred_labels')
    if save_polys:
        os.makedirs(pred_label_dir, exist_ok=True)

    px_iou, px_precision, px_recall, matched, times, per_image = [], [], [], [], [], []
    tp = fp = fn = 0
    logger.info(f'Pixel metrics and timing on {len(files)} images')
    t_loop = time.perf_counter()
    for i, (file, label) in enumerate(zip(files, labels), 1):
        t_img = time.perf_counter()
        im0 = cv2.imread(str(file))
        if im0 is None:
            logger.warning(f'Cannot read {file}')
            continue
        pred_inst, pred_cls, pred_conf, t = infer(im0)
        times.append(t)

        h, w = im0.shape[:2]
        gt_cls, *gt_inst = load_gt(label, h, w)
        if i <= n_plots:
            plot_prediction(im0, pred_inst, pred_cls, pred_conf, gt_inst, gt_cls, names, cfg_plots,
                            os.path.join(plot_dir, f'{i:04d}_{os.path.splitext(os.path.basename(str(file)))[0]}.jpg'),
                            pc.match_iou, title=os.path.basename(str(file)))
        ious, fp_i, fn_i, (pred_ok, gt_found) = instance_stats(pred_cls, pred_inst, gt_cls, gt_inst, pc.match_iou,
                                                               return_flags=True)
        if save_polys:
            save_pred_polygons(pred_label_dir, file, h, w, pred_inst, pred_cls, pred_conf, pred_ok, gt_inst, gt_cls,
                               gt_found, poly_eps, {'tp': len(ious), 'fp': fp_i, 'fn': fn_i})
        matched += ious
        tp += len(ious)
        fp += fp_i
        fn += fn_i
        a, b, c = pixel_stats(pred_cls, pred_inst, gt_cls, gt_inst, classes, h, w)
        px_iou += a
        px_precision += b
        px_recall += c
        per_image.append({
            'Index': i,
            'Image': str(file),
            'Width': w,
            'Height': h,
            'Labels': len(gt_cls),
            'Predictions': len(pred_cls),
            'TP': len(ious),
            'FP': fp_i,
            'FN': fn_i,
            'Pixel IoU': round(mean(a), 6),
            'Pixel precision': round(mean(b), 6),
            'Pixel recall': round(mean(c), 6),
            'Mean IoU (matched)': round(mean(ious), 6),
            'Min confidence': round(float(pred_conf.min()), 4) if len(pred_conf) else '',
            'Total ms': round(sum(t[:3]), 3)})

        dt = time.perf_counter() - t_img
        if dt > 10:
            logger.warning(f'Slow image {i}: {dt:.1f} s, {w}x{h}, {len(pred_cls)} predictions, '
                           f'{len(gt_cls)} labels: {file}')
        if i % 10 == 0 or i == len(files):
            elapsed = time.perf_counter() - t_loop
            logger.info(f'{i}/{len(files)}  {elapsed:.0f} s elapsed, {elapsed / i:.2f} s/image')

    # Per-image table, worst first: most errors (FP + FN), then lowest pixel IoU
    def badness(r):
        iou = r['Pixel IoU']
        return -(r['FP'] + r['FN']), iou if iou == iou else -1.0  # NaN IoU (empty image) sorts first among ties
    ranked = sorted(per_image, key=badness)
    for rank, r in enumerate(ranked, 1):
        r['Worst rank'] = rank
    write_csv(os.path.join(config.dataset.test_output, 'per_image.csv'), ranked)
    logger.info(f"Saved per-image results: {os.path.join(config.dataset.test_output, 'per_image.csv')}")

    # Plots of the worst images (inference again, not timed)
    n_worst = int(cfg_plots.get('num_worst', 0))
    if n_worst:
        worst_dir = os.path.join(config.dataset.test_output, 'worst_plots')
        os.makedirs(worst_dir, exist_ok=True)
        # plots.worst_file_name: "image" = plot saved under the exact image file name (easy to search / copy),
        # "ranked" = <rank>_FP<n>_FN<n>_IoU<x>_<image name>. The rank and counts are always in worst_list.csv and on
        # the plot itself.
        by_image = cfg_plots.get('worst_file_name', 'image') == 'image'
        listing = []
        for r in ranked[:n_worst]:
            im0 = cv2.imread(r['Image'])
            pred_inst, pred_cls, pred_conf, _ = infer(im0)
            gt_cls_w, *gt_inst = load_gt(labels[r['Index'] - 1], *im0.shape[:2])
            image_name = os.path.basename(r['Image'])
            stem = os.path.splitext(image_name)[0]
            name = f'{stem}.jpg' if by_image else f"{r['Worst rank']:03d}_FP{r['FP']}_FN{r['FN']}_IoU{r['Pixel IoU']:.3f}_{stem}.jpg"
            title = f"#{r['Worst rank']}  FP {r['FP']}  FN {r['FN']}  IoU {r['Pixel IoU']:.3f}   {image_name}"
            plot_prediction(im0, pred_inst, pred_cls, pred_conf, gt_inst, gt_cls_w, names, cfg_plots,
                            os.path.join(worst_dir, name), pc.match_iou, title=title)
            parts = stem.split('__')
            listing.append({'Rank': r['Worst rank'], 'Image file': image_name,
                            'Search text': '__'.join(parts[-2:]) if len(parts) > 1 else stem,
                            'Labels': r['Labels'], 'Predictions': r['Predictions'], 'FP': r['FP'], 'FN': r['FN'],
                            'Pixel IoU': r['Pixel IoU'], 'Checked': '', 'Notes': '', 'Plot file': name,
                            'Image path': r['Image']})
        write_csv(os.path.join(worst_dir, 'worst_list.csv'), listing)
        write_xlsx(os.path.join(worst_dir, 'worst_list.xlsx'), listing, 'worst', WORST_WIDTHS)
        logger.info(f'Saved {len(listing)} worst-image plots and worst_list.csv / .xlsx to {worst_dir}')
    if save_polys:
        logger.info(f'Saved predicted polygons of {len(per_image)} images to {pred_label_dir}')

    times = np.array(times)  # (n, 4) pre, model, post, mask-to-original
    total = times[:, :3].sum(1)  # deployment total: pre + model + post
    return names, {
        'images': len(times),
        'pixel_iou': mean(px_iou),
        'pixel_precision': mean(px_precision),
        'pixel_recall': mean(px_recall),
        'instance_precision': tp / (tp + fp) if tp + fp else float('nan'),
        'instance_recall': tp / (tp + fn) if tp + fn else float('nan'),
        'instance_mean_iou_matched': mean(matched),
        'tp': tp,
        'fp': fp,
        'fn': fn,
        'pre_ms': float(times[:, 0].mean()),
        'model_ms': float(times[:, 1].mean()),
        'post_ms': float(times[:, 2].mean()),
        'total_avg_ms': float(total.mean()),
        'pre_p95_ms': float(np.percentile(times[:, 0], 95)),
        'model_p95_ms': float(np.percentile(times[:, 1], 95)),
        'post_p95_ms': float(np.percentile(times[:, 2], 95)),
        'total_p95_ms': float(np.percentile(total, 95)),
        'to_original_ms': float(times[:, 3].mean()),
        'to_original_p95_ms': float(np.percentile(times[:, 3], 95)),
        'device': torch.cuda.get_device_name(device) if device.type == 'cuda' else 'cpu',
        'providers': providers,
        'half': half}


def main(config, weights=None, label='Torch', half=None, extra=None):
    """Run every metric and timing for one model. `label` is the column suffix (Torch, ONNX)."""
    weights = weights or config.model.weights
    half = config.model.half if half is None else half
    if config.model.get('require_cuda', True) and (str(config.model.device).lower() == 'cpu' or
                                                   not torch.cuda.is_available()):
        raise SystemExit(f'Inspection must run on GPU, but model.device is "{config.model.device}" and CUDA '
                         f'available is {torch.cuda.is_available()}. Set model.require_cuda: false to run on CPU.')
    logger.info(f'Weights: {weights}  backend: {label}  half: {half}')
    t_start = time.perf_counter()

    m = run_map(config, weights, half)
    names, p = run_pixel_and_timing(config, weights, half)

    report = {
        f'{label} Pre (ms)': p['pre_ms'],
        f'{label} Model (ms)': p['model_ms'],
        f'{label} Post (ms)': p['post_ms'],
        f'{label} Total Avg (ms)': p['pre_ms'] + p['model_ms'] + p['post_ms'],  # Pre + Model + Post
        f'Box mAP50 {label}': m['box_map50'],
        f'Box mAP50-95 {label}': m['box_map50_95'],
        f'Mask mAP50 {label}': m['mask_map50'],
        f'Mask mAP75 {label}': m['mask_map75'],
        f'Mask mAP50-95 {label}': m['mask_map50_95'],
        f'IoU {label}': p['pixel_iou'],
        f'Precision {label}': p['pixel_precision'],
        f'Recall {label}': p['pixel_recall']}
    present = dict(zip(m['class_index'], m['class_mask_map50_95']))
    for i, name in names.items():
        report[f'{str(name).capitalize()} Mask mAP50-95 {label}'] = present.get(int(i), 'N/A')

    result = {
        'report': report,
        'extra': {
            **(extra or {}),
            'Instance precision': p['instance_precision'],
            'Instance recall': p['instance_recall'],
            'Instance mean IoU (matched)': p['instance_mean_iou_matched'],
            'Instance TP/FP/FN': [p['tp'], p['fp'], p['fn']],
            f'Box mAP75 {label}': m['box_map75'],
            'val.py Box P/R (best-F1 conf)': [m['box_precision_best_f1'], m['box_recall_best_f1']],
            'val.py Mask P/R (best-F1 conf)': [m['mask_precision_best_f1'], m['mask_recall_best_f1']],
            'val.py speed pre/inference/NMS (ms)': m['val_speed_ms'],
            'P95 pre/model/post/total (ms)': [p['pre_p95_ms'], p['model_p95_ms'], p['post_p95_ms'], p['total_p95_ms']],
            'Mask to original size avg/P95 (ms, eval only)': [p['to_original_ms'], p['to_original_p95_ms']],
            'Report wall time (s)': time.perf_counter() - t_start},
        'settings': {
            'backend': label,
            'weights': weights,
            'data': config.dataset.data_yaml,
            'split': config.dataset.split,
            'images_timed': p['images'],
            'device': p['device'],
            'onnxruntime_providers': p['providers'],
            'half': p['half'],
            'imgsz': config.model.imgsz,
            'fixed_shape': 'x'.join(str(x) for x in fixed_shape_of(config) or ()),  # height x width, '' = not used
            'map_conf_thres': config.map.conf_thres,
            'pixel_conf_thres': config.pixel.conf_thres,
            'mask_mode': config.pixel.get('mask_mode', 'crop_then_upsample'),
            'mask_thres': float(config.pixel.get('mask_thres', 0.5)),
            'match_iou': config.pixel.match_iou}}

    logger.info('Report')
    for k, v in report.items():
        logger.info(f'  {k:<32} {v:.4f}' if isinstance(v, float) else f'  {k:<32} {v}')
    logger.info('Extra')
    for k, v in result['extra'].items():
        logger.info(f'  {k:<44} {v}')

    json_path = os.path.join(config.dataset.test_output, 'report.json')
    with open(json_path, 'w') as f:
        json.dump(result, f, indent=2)
    logger.info(f'Saved {json_path}')

    summary_md = os.path.join(config.dataset.test_output, 'summary.md')
    write_summary(summary_md, config, result)
    logger.info(f'Saved {summary_md}')

    result['sheet'] = sheet_row(result['report'], result['settings']['backend'])
    for name, delim in (('sheet.csv', ','), ('sheet.tsv', '\t')):  # .tsv pastes straight into spreadsheet cells
        write_csv(os.path.join(config.dataset.test_output, name), [result['sheet']], delimiter=delim)
    logger.info(f"Saved sheet.csv / sheet.tsv in {config.dataset.test_output}")

    row = csv_row(config, result)
    csv_path = os.path.join(config.dataset.test_output, 'report.csv')
    write_csv(csv_path, [row])
    logger.info(f'Saved {csv_path}')
    summary = config.get('report', {}).get('summary_csv', '')
    if summary:
        append_summary(summary, row)
        logger.info(f'Appended to {summary}')
    return result


if __name__ == '__main__':
    # Load configuration
    config = OmegaConf.load('Config/main_config.yaml')
    os.environ['CUDA_LAUNCH_BLOCKING'] = str(config.environment.cuda_launch_blocking)

    prepare_run(config, suffix='_torch')
    main(config)
